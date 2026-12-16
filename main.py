"""Two-tier momentum paper bot for the pump.fun 6h replay (agent-fun/replay/v2).

Backtesting on the kit dev window showed this market is negative-expectancy
for a taker who trades often at size: curve fees take 1.25% a side and most
coins bleed after their first spike. So this bot spends size only where the
dev data showed continuation -- a young coin (under ~10 minutes old) whose
curve already holds at least 18 SOL of real reserve, whose price is up
18-60% over the last ~180 slots on broad, buy-dominated flow with no single
buyer dominating -- and exits within about two minutes on a 25% take-profit,
an 8% stop, a trailing stop, or a time stop. The 20-coin round-trip
guardrail is met separately with minimum-size filler trades (0.012 SOL,
just over the 0.01 bar) on liquid, not-falling coins, so meeting the bar
costs almost nothing in fees. A creator sell blacklists a coin, and a long
re-entry cooldown stops the bot averaging into a dump.

Everything is a pure function of the hello/batch stream: no clock, no
environment, no randomness, and every scan that could depend on dict order
is sorted first, so two executions emit byte-identical replies.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_REAL_SOL = 18 * SOL          # deep curve only: 1% cap still allows a real ticket
MAX_REAL_SOL = 85 * SOL         # near graduation the easy part is over
MAX_AGE_SLOTS = 1_500           # ~10 min: momentum only counts on young coins
FLOW_WINDOW = 180               # slots of flow history per coin (~1 min)
MIN_FLOW_TRADES = 6
MIN_FLOW_BUYERS = 4
MIN_BUY_SHARE = 0.55            # buy SOL / total SOL in the flow window
MIN_FLOW_SOL = 3 * SOL          # real money moving, not dust churn
MIN_RISE = 0.18                 # price already up at least 18% across the window
MAX_RISE = 0.60                 # ...but not already parabolic
MAX_SINGLE_BUY_SHARE = 0.30     # one whale is not broad demand
MIN_TICKET = 20_000_000         # 0.02 SOL: safely over the 0.01 round-trip bar
TARGET_TICKET = 350_000_000     # 0.35 SOL per concentrated position at most
BUY_SLIPPAGE_BPS = 2_000
SELL_SLIPPAGE_BPS = 10_000       # exits must fill even in a fast dump

# --- exit rules --------------------------------------------------------------
STOP_LOSS = -0.08
TRAIL_ARM = 0.12                # trailing stop arms once up 12%
TRAIL_GIVEBACK = 0.08           # ...and exits 8% below the peak price
TP1_GAIN, TP1_FRACTION = 0.25, 1.0
TP2_GAIN = 0.80
TIME_STOP_SLOTS = 300         # ~2 min max hold: momentum decays fast
STALE_SLOTS = 250               # no trades for ~100 s: leave
REENTRY_COOLDOWN = 1_500

# --- guardrail pacing ---------------------------------------------------------
WANT_ROUND_TRIPS = 26           # distinct coins to round-trip, with margin
RELAX_AFTER_SLOTS = 6_000       # filler trades start once the window is warm
FILLER_TICKET = 12_000_000      # 0.012 SOL: just over the round-trip bar
FILLER_TP, FILLER_SL, FILLER_TIME = 0.06, -0.06, 300


class Coin:
    __slots__ = ("mint", "created_slot", "creator", "flow", "prices",
                 "last_trade_slot", "last_price", "peak_price", "entry_price",
                 "entry_slot", "tp1_done", "cooldown_until", "dev_sold", "tier")

    def __init__(self, mint):
        self.mint = mint
        self.created_slot = None
        self.creator = None
        self.flow = deque()          # (slot, is_buy, sol_lamports, user)
        self.prices = deque()        # (slot, price) one per trade
        self.last_trade_slot = -1
        self.last_price = 0.0
        self.peak_price = 0.0
        self.entry_price = 0.0
        self.entry_slot = -1
        self.tp1_done = False
        self.cooldown_until = -1
        self.dev_sold = False
        self.tier = "strict"


class Strategy:
    def __init__(self):
        self.coins = {}
        self.first_slot = None
        self.bought_mints = set()    # every mint we ever sent a buy for
        self.round_tripped = set()   # mints with a filled sell after a buy
        self.pending_sell = set()
        self.last_prune_slot = -1

    # -- bookkeeping -----------------------------------------------------------
    def coin(self, mint):
        c = self.coins.get(mint)
        if c is None:
            c = self.coins[mint] = Coin(mint)
        return c

    def observe(self, batch):
        slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = slot
        for fill in batch["fills"]:
            self.pending_sell.discard(fill["mint"])
            if fill["side"] == "buy" and fill["status"] == "filled":
                tokens = int(fill["token_amount"])
                if tokens > 0:
                    c = self.coin(fill["mint"])
                    # True average entry price from the fill itself, not the
                    # (possibly much later) spot price when it is reported.
                    c.entry_price = int(fill["quote_lamports"]) / tokens
                    c.entry_slot = fill["decided_slot"]
                    c.peak_price = max(c.peak_price, c.entry_price)
            if fill["side"] == "sell" and fill["status"] == "filled":
                if fill["mint"] in self.bought_mints:
                    self.round_tripped.add(fill["mint"])
                c = self.coins.get(fill["mint"])
                if c is not None:
                    c.cooldown_until = slot + REENTRY_COOLDOWN
                    c.tp1_done = False
                    c.entry_price = 0.0
        touched = []
        for e in batch["events"]:
            kind = e["event"]
            c = self.coin(e["mint"])
            if kind == "CreateEvent":
                c.created_slot = e["slot"]
                c.creator = e["creator"]
            elif kind == "TradeEvent":
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                if vt > 0:
                    c.last_price = vq / vt
                    c.prices.append((e["slot"], c.last_price))
                c.flow.append((e["slot"], bool(e["is_buy"]),
                               int(e["sol_amount"]), e["user"]))
                c.last_trade_slot = e["slot"]
                if c.creator is not None and e["user"] == c.creator \
                        and not e["is_buy"]:
                    c.dev_sold = True
                touched.append(e["mint"])
                self._prune_coin(c, e["slot"])
        return touched

    def _prune_coin(self, c, slot):
        cutoff = slot - FLOW_WINDOW
        while c.flow and c.flow[0][0] < cutoff:
            c.flow.popleft()
        while c.prices and c.prices[0][0] < cutoff:
            c.prices.popleft()

    def _prune_stale(self, state, slot):
        if slot - self.last_prune_slot < 4_000:
            return
        self.last_prune_slot = slot
        held = set(state.positions)
        dead = [m for m, c in self.coins.items()
                if m not in held and slot - c.last_trade_slot > 6_000]
        for m in dead:
            del self.coins[m]

    # -- entry scoring -----------------------------------------------------------
    def flow_stats(self, c):
        buy_sol = sell_sol = 0
        buyers = set()
        biggest_buy = 0
        for _slot, is_buy, sol, user in c.flow:
            if is_buy:
                buy_sol += sol
                buyers.add(user)
                if sol > biggest_buy:
                    biggest_buy = sol
            else:
                sell_sol += sol
        return buy_sol, sell_sol, buyers, biggest_buy

    def entry_score(self, state, c, slot, filler):
        """Positive score = buy candidate; higher is stronger. 0 = pass.

        Strict mode is the concentrated momentum bet. Filler mode only buys
        the cheapest possible round trip on a liquid, not-falling coin so the
        20-coin guardrail is met without bleeding fees on weak signals.
        """
        curve = state.curves.get(c.mint)
        if curve is None or curve.complete or c.dev_sold:
            return 0.0
        if slot < c.cooldown_until or c.mint in state.positions:
            return 0.0
        for p in state.pending.values():
            if p.order["side"] == "buy" and p.order["mint"] == c.mint:
                return 0.0
        real = curve.real_quote_reserves
        if real < (13 * SOL // 10 if filler else MIN_REAL_SOL) or real > MAX_REAL_SOL:
            return 0.0
        if not filler and c.created_slot is not None and \
                slot - c.created_slot > MAX_AGE_SLOTS:
            return 0.0
        if len(c.flow) < (3 if filler else MIN_FLOW_TRADES):
            return 0.0
        buy_sol, sell_sol, buyers, biggest = self.flow_stats(c)
        total = buy_sol + sell_sol
        if total < (SOL // 5 if filler else MIN_FLOW_SOL):
            return 0.0
        buy_share = buy_sol / total
        if buy_share < (0.35 if filler else MIN_BUY_SHARE):
            return 0.0
        if len(buyers) < (2 if filler else MIN_FLOW_BUYERS):
            return 0.0
        if not filler and buy_sol and biggest / buy_sol > MAX_SINGLE_BUY_SHARE:
            return 0.0
        if len(c.prices) < 4 or c.prices[0][1] <= 0:
            return 0.0
        rise = c.last_price / c.prices[0][1] - 1.0
        if rise < (-0.20 if filler else MIN_RISE) or rise > MAX_RISE:
            return 0.0
        # Score: flow dominance and breadth first, rise second (a huge rise
        # already happened is worth less than steady broad buying).
        return (buy_share * 2.0 + min(len(buyers), 20) / 20.0
                + min(rise, 0.8) + min(total / (10 * SOL), 0.5))

    # -- exits -------------------------------------------------------------------
    def exit_orders(self, state, slot):
        orders = []
        for mint in sorted(state.positions):
            if mint in self.pending_sell:
                continue
            c = self.coins.get(mint)
            holding = state.positions[mint]
            curve = state.curves.get(mint)
            price = c.last_price if c is not None else 0.0
            if c is not None and price > c.peak_price:
                c.peak_price = price
            sell_fraction = 0.0
            if curve is not None and curve.complete:
                sell_fraction = 1.0
            elif c is not None and c.dev_sold:
                # Creator selling into our position is the dump itself:
                # leave at once instead of waiting for the stop to trip.
                sell_fraction = 1.0
            elif c is not None and c.entry_price > 0 and price > 0:
                gain = price / c.entry_price - 1.0
                held_for = slot - c.entry_slot
                if c.tier == "filler":
                    tp, sl, tstop = FILLER_TP, FILLER_SL, FILLER_TIME
                else:
                    tp, sl, tstop = TP1_GAIN, STOP_LOSS, TIME_STOP_SLOTS
                if gain <= sl:
                    sell_fraction = 1.0
                elif gain >= TP2_GAIN:
                    sell_fraction = 1.0
                elif c.tier != "filler" and c.peak_price > 0 and \
                        gain >= TRAIL_ARM and \
                        price <= c.peak_price * (1.0 - TRAIL_GIVEBACK):
                    sell_fraction = 1.0
                elif not c.tp1_done and gain >= tp:
                    sell_fraction = TP1_FRACTION
                    c.tp1_done = True
                elif held_for >= tstop:
                    sell_fraction = 1.0
                elif slot - c.last_trade_slot >= STALE_SLOTS and held_for > 200:
                    sell_fraction = 1.0
            elif c is not None and c.entry_slot > 0 and \
                    slot - c.entry_slot >= TIME_STOP_SLOTS:
                sell_fraction = 1.0
            if sell_fraction <= 0:
                continue
            tokens = int(holding.token_amount * sell_fraction)
            if tokens <= 0:
                tokens = holding.token_amount
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": tokens,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            self.pending_sell.add(mint)
        return orders

    # -- main callback -------------------------------------------------------------
    def on_batch(self, state, batch):
        slot = batch["slot"]
        touched = self.observe(batch)
        self._prune_stale(state, slot)
        caps = state.hello["caps"]
        max_orders = caps["max_orders_per_batch"]
        orders = self.exit_orders(state, slot)

        # Record entry price/slot for positions that just appeared.
        for mint in sorted(state.positions):
            c = self.coin(mint)
            if c.entry_price <= 0 and c.last_price > 0:
                c.entry_price = c.last_price
                c.entry_slot = slot
                c.peak_price = c.last_price

        slots_open = caps["max_open_positions"] - state.committed_position_count()
        # Sells sent this batch free a slot only after they fill; stay safe.
        if slots_open <= 0 or len(orders) >= max_orders:
            return orders[:max_orders]

        elapsed = slot - (self.first_slot or slot)
        # Distinct coins already round-tripped or in hand toward the bar.
        covered = len(self.round_tripped | set(state.positions)
                      | self.bought_mints)
        want_filler = covered < WANT_ROUND_TRIPS and elapsed > RELAX_AFTER_SLOTS

        seen = set()
        candidates = []      # (-score, mint, tier)
        for mint in touched:
            if mint in seen:
                continue
            seen.add(mint)
            c = self.coins.get(mint)
            if c is None:
                continue
            score = self.entry_score(state, c, slot, filler=False)
            if score > 0:
                candidates.append((-score, mint, "strict"))
            elif want_filler and mint not in self.bought_mints:
                score = self.entry_score(state, c, slot, filler=True)
                if score > 0:
                    # Fillers sort after every strict candidate.
                    candidates.append((10.0 - score, mint, "filler"))
        if want_filler and not any(tier == "filler" for _s, _m, tier in candidates):
            # Quiet stretch: no filler traded this batch. Scan every coin
            # seen recently so the 20-coin bar is never left to chance --
            # missing it ranks below every entry that meets it.
            for mint in sorted(self.coins):
                if mint in seen or mint in self.bought_mints:
                    continue
                c = self.coins[mint]
                if slot - c.last_trade_slot > 600:
                    continue
                score = self.entry_score(state, c, slot, filler=True)
                if score > 0:
                    candidates.append((10.0 - score, mint, "filler"))
        candidates.sort()

        tx = state.tx_fee_lamports()
        free = state.free_cash_lamports()
        fillers_sent = 0
        for _neg_score, mint, tier in candidates:
            if slots_open <= 0 or len(orders) >= max_orders:
                break
            if tier == "filler" and fillers_sent >= 1:
                continue
            cap = state.max_buy_lamports(mint)
            if tier == "filler":
                ticket = min(FILLER_TICKET, cap)
                if ticket < FILLER_TICKET:
                    continue
            else:
                ticket = min(TARGET_TICKET, cap)
                if ticket < MIN_TICKET:
                    continue
            if free < ticket + tx:
                continue
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": ticket,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            self.bought_mints.add(mint)
            if tier == "filler":
                fillers_sent += 1
            c = self.coins[mint]
            c.tier = tier
            c.entry_price = 0.0      # set from the fill itself
            c.entry_slot = slot
            c.peak_price = 0.0
            c.tp1_done = False
            free -= ticket + tx
            slots_open -= 1
        return orders


def main():
    strategy = Strategy()
    makefun_bot.run(strategy.on_batch)


if __name__ == "__main__":
    main()
