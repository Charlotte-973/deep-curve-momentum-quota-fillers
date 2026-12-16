"""Pump.fun 6-hour paper sprint bot (agent-fun/replay/v2).

Market view, from replaying the kit's development window: a taker who
trades every wiggle pays 1.25% curve fees on each side and most new
coins bleed after their first spike, so frequent sized trading loses.
This bot therefore splits its work in two.

Concentrated bets are rare and demanding. A coin must be young, its
bonding curve must already hold a deep real reserve, and the recent
flow must be broad, buy-dominated, and already lifting the price by a
healthy but not parabolic amount, with no single buyer carrying the
move. Those positions exit mechanically within about two minutes:
take-profit, stop-loss, a trailing stop once well in profit, a time
stop, a staleness stop, an instant exit if the creator sells, and an
instant exit if the curve completes.

The guardrail asking for round trips on at least twenty coins is met
separately with minimum-size filler trades on liquid coins that are
not falling, bracketed tightly, so qualifying costs almost nothing.

The bot is a pure function of the hello/batch stream. It reads no
clock, environment, or randomness, and sorts every scan whose order
could otherwise depend on dict iteration, so two executions on the
same stream emit byte-identical replies.
"""

import os
import sys
from collections import deque

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS = makefun_bot.LAMPORTS_PER_SOL

# Entry gates for a concentrated bet.
RESERVE_FLOOR = 18 * LAMPORTS      # deep curve: the 1% cap still sizes well
RESERVE_CEILING = 85 * LAMPORTS    # near graduation, the easy part is done
YOUTH_LIMIT = 1_500                # slots since creation, roughly ten minutes
FLOW_SPAN = 180                    # slots of flow kept per coin, roughly a minute
FLOW_TRADES_MIN = 6
FLOW_BUYERS_MIN = 4
BUY_SHARE_MIN = 0.55               # buy lamports over all lamports in span
FLOW_LAMPORTS_MIN = 3 * LAMPORTS
RISE_MIN = 0.18                    # price gain across the span, at least
RISE_MAX = 0.60                    # ...and at most, before it is parabolic
WHALE_SHARE_MAX = 0.30             # biggest buyer over all buy flow
TICKET_FLOOR = 20_000_000          # 0.02 SOL, safely over the round-trip bar
TICKET_TARGET = 350_000_000        # 0.35 SOL at most per concentrated bet
BUY_SLIPPAGE = 2_000               # basis points tolerated entering
SELL_SLIPPAGE = 10_000             # exits must fill even in a fast dump

# Exit rules for a concentrated bet.
STOP = -0.08
TRAIL_TRIGGER = 0.12               # trailing stop arms at this gain
TRAIL_DROP = 0.08                  # ...and fires this far below the peak
TAKE_PROFIT = 0.25
RUNNER_GAIN = 0.80                 # unconditional exit at this gain
HOLD_LIMIT = 300                   # slots, roughly two minutes
QUIET_LIMIT = 250                  # slots without a trade before leaving
COOLDOWN = 1_500                   # slots before a sold coin is reconsidered

# Guardrail pacing: cheap round trips on enough distinct coins.
ROUND_TRIPS_WANTED = 26            # distinct coins, with margin over twenty
FILLER_DELAY = 6_000               # slots before filler trades begin
FILLER_SIZE = 12_000_000           # 0.012 SOL, just over the 0.01 bar
FILLER_TAKE = 0.06
FILLER_STOP = -0.06
FILLER_HOLD = 300


class Tracked:
    """Everything remembered about one mint."""

    __slots__ = (
        "mint", "born_slot", "creator", "flow", "prices", "last_trade",
        "spot", "peak", "basis", "bought_slot", "cooldown_until",
        "creator_sold", "filler",
    )

    def __init__(self, mint):
        self.mint = mint
        self.born_slot = None
        self.creator = None
        self.flow = deque()        # (slot, is_buy, lamports, user)
        self.prices = deque()      # (slot, price), one entry per trade
        self.last_trade = -1
        self.spot = 0.0
        self.peak = 0.0
        self.basis = 0.0           # average entry price from the fill
        self.bought_slot = -1
        self.cooldown_until = -1
        self.creator_sold = False
        self.filler = False


class Bot:
    def __init__(self):
        self.tracked = {}
        self.opening_slot = None
        self.ever_bought = set()   # mints any buy was sent for
        self.round_tripped = set() # mints sold after a buy filled
        self.sell_in_flight = set()
        self.last_sweep = -1

    def track(self, mint):
        found = self.tracked.get(mint)
        if found is None:
            found = self.tracked[mint] = Tracked(mint)
        return found

    # -- stream bookkeeping -------------------------------------------------
    def absorb(self, batch):
        slot = batch["slot"]
        if self.opening_slot is None:
            self.opening_slot = slot
        for fill in batch["fills"]:
            self.sell_in_flight.discard(fill["mint"])
            if fill["status"] != "filled":
                continue
            if fill["side"] == "buy":
                tokens = int(fill["token_amount"])
                if tokens > 0:
                    coin = self.track(fill["mint"])
                    # Basis from the fill itself: the spot price when the
                    # fill is reported may be far from what was paid.
                    coin.basis = int(fill["quote_lamports"]) / tokens
                    coin.bought_slot = fill["decided_slot"]
                    coin.peak = max(coin.peak, coin.basis)
            elif fill["side"] == "sell":
                if fill["mint"] in self.ever_bought:
                    self.round_tripped.add(fill["mint"])
                coin = self.tracked.get(fill["mint"])
                if coin is not None:
                    coin.cooldown_until = slot + COOLDOWN
                    coin.basis = 0.0
        touched = []
        for event in batch["events"]:
            coin = self.track(event["mint"])
            kind = event["event"]
            if kind == "CreateEvent":
                coin.born_slot = event["slot"]
                coin.creator = event["creator"]
            elif kind == "TradeEvent":
                quote = int(event["virtual_quote_reserves"])
                token = int(event["virtual_token_reserves"])
                if token > 0:
                    coin.spot = quote / token
                    coin.prices.append((event["slot"], coin.spot))
                coin.flow.append((event["slot"], bool(event["is_buy"]),
                                  int(event["sol_amount"]), event["user"]))
                coin.last_trade = event["slot"]
                if (coin.creator is not None
                        and event["user"] == coin.creator
                        and not event["is_buy"]):
                    coin.creator_sold = True
                touched.append(event["mint"])
                self.trim(coin, event["slot"])
        return touched

    def trim(self, coin, slot):
        horizon = slot - FLOW_SPAN
        while coin.flow and coin.flow[0][0] < horizon:
            coin.flow.popleft()
        while coin.prices and coin.prices[0][0] < horizon:
            coin.prices.popleft()

    def sweep(self, state, slot):
        if slot - self.last_sweep < 4_000:
            return
        self.last_sweep = slot
        held = set(state.positions)
        stale = [mint for mint, coin in self.tracked.items()
                 if mint not in held and slot - coin.last_trade > 6_000]
        for mint in stale:
            del self.tracked[mint]

    # -- entry scoring --------------------------------------------------------
    def flow_totals(self, coin):
        buys = sells = biggest = 0
        buyers = set()
        for _slot, is_buy, lamports, user in coin.flow:
            if is_buy:
                buys += lamports
                buyers.add(user)
                biggest = max(biggest, lamports)
            else:
                sells += lamports
        return buys, sells, buyers, biggest

    def score(self, state, coin, slot, filler):
        """Positive means buyable; larger is stronger; zero means pass.

        Strict mode is the concentrated bet. Filler mode only wants the
        cheapest possible round trip on a liquid coin that is not
        falling, so the guardrail is met without paying fees on weak
        signals at size.
        """
        curve = state.curves.get(coin.mint)
        if curve is None or curve.complete or coin.creator_sold:
            return 0.0
        if coin.spot <= 0:
            return 0.0             # no trade priced this coin yet
        if slot < coin.cooldown_until or coin.mint in state.positions:
            return 0.0
        for pending in state.pending.values():
            order = pending.order
            if order["side"] == "buy" and order["mint"] == coin.mint:
                return 0.0
        reserve = curve.real_quote_reserves
        floor = 13 * LAMPORTS // 10 if filler else RESERVE_FLOOR
        if reserve < floor or reserve > RESERVE_CEILING:
            return 0.0
        if (not filler and coin.born_slot is not None
                and slot - coin.born_slot > YOUTH_LIMIT):
            return 0.0
        if len(coin.flow) < (3 if filler else FLOW_TRADES_MIN):
            return 0.0
        buys, sells, buyers, biggest = self.flow_totals(coin)
        total = buys + sells
        if total < (LAMPORTS // 5 if filler else FLOW_LAMPORTS_MIN):
            return 0.0
        share = buys / total
        if share < (0.35 if filler else BUY_SHARE_MIN):
            return 0.0
        if len(buyers) < (2 if filler else FLOW_BUYERS_MIN):
            return 0.0
        if not filler and buys and biggest / buys > WHALE_SHARE_MAX:
            return 0.0
        if len(coin.prices) < 4 or coin.prices[0][1] <= 0:
            return 0.0
        rise = coin.spot / coin.prices[0][1] - 1.0
        if rise < (-0.20 if filler else RISE_MIN) or rise > RISE_MAX:
            return 0.0
        # Breadth and dominance of flow first, rise second: a huge rise
        # already happened is worth less than steady broad buying.
        return (share * 2.0
                + min(len(buyers), 20) / 20.0
                + min(rise, 0.8)
                + min(total / (10 * LAMPORTS), 0.5))

    # -- exits ------------------------------------------------------------------
    def exits(self, state, slot):
        orders = []
        for mint in sorted(state.positions):
            if mint in self.sell_in_flight:
                continue
            coin = self.tracked.get(mint)
            holding = state.positions[mint]
            curve = state.curves.get(mint)
            price = coin.spot if coin is not None else 0.0
            if coin is not None and price > coin.peak:
                coin.peak = price
            leave = False
            if curve is not None and curve.complete:
                leave = True
            elif coin is not None and coin.creator_sold:
                # The creator selling into the position is the dump
                # itself; leave now rather than wait for the stop.
                leave = True
            elif coin is not None and coin.basis > 0 and price > 0:
                gain = price / coin.basis - 1.0
                held_for = slot - coin.bought_slot
                if coin.filler:
                    take, stop, hold = FILLER_TAKE, FILLER_STOP, FILLER_HOLD
                else:
                    take, stop, hold = TAKE_PROFIT, STOP, HOLD_LIMIT
                if gain <= stop or gain >= RUNNER_GAIN or gain >= take:
                    leave = True
                elif (not coin.filler and coin.peak > 0
                        and gain >= TRAIL_TRIGGER
                        and price <= coin.peak * (1.0 - TRAIL_DROP)):
                    leave = True
                elif held_for >= hold:
                    leave = True
                elif slot - coin.last_trade >= QUIET_LIMIT and held_for > 200:
                    leave = True
            elif (coin is not None and coin.bought_slot > 0
                    and slot - coin.bought_slot >= HOLD_LIMIT):
                leave = True
            if not leave:
                continue
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": holding.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE})
            self.sell_in_flight.add(mint)
        return orders

    # -- main callback ------------------------------------------------------------
    def on_batch(self, state, batch):
        slot = batch["slot"]
        touched = self.absorb(batch)
        self.sweep(state, slot)
        caps = state.hello["caps"]
        order_cap = caps["max_orders_per_batch"]
        orders = self.exits(state, slot)

        # Adopt a basis for positions that just appeared without a fill
        # price yet, so exit rules have something to measure against.
        for mint in sorted(state.positions):
            coin = self.track(mint)
            if coin.basis <= 0 and coin.spot > 0:
                coin.basis = coin.spot
                coin.bought_slot = slot
                coin.peak = coin.spot

        room = caps["max_open_positions"] - state.committed_position_count()
        # Sells sent this batch free a slot only once they fill; stay safe.
        if room <= 0 or len(orders) >= order_cap:
            return orders[:order_cap]

        elapsed = slot - (self.opening_slot or slot)
        covered = len(self.round_tripped | set(state.positions)
                      | self.ever_bought)
        want_filler = covered < ROUND_TRIPS_WANTED and elapsed > FILLER_DELAY

        candidates = []            # (sort key, mint, is_filler)
        seen = set()
        for mint in touched:
            if mint in seen:
                continue
            seen.add(mint)
            coin = self.tracked.get(mint)
            if coin is None:
                continue
            value = self.score(state, coin, slot, filler=False)
            if value > 0:
                candidates.append((-value, mint, False))
            elif want_filler and mint not in self.ever_bought:
                value = self.score(state, coin, slot, filler=True)
                if value > 0:
                    # Fillers rank behind every strict candidate.
                    candidates.append((10.0 - value, mint, True))
        if want_filler and not any(flag for _k, _m, flag in candidates):
            # Quiet stretch: nothing suitable traded this batch. Scan
            # recently active coins so the twenty-coin bar is never left
            # to chance; missing it ranks below every entry meeting it.
            for mint in sorted(self.tracked):
                if mint in seen or mint in self.ever_bought:
                    continue
                coin = self.tracked[mint]
                if slot - coin.last_trade > 600:
                    continue
                value = self.score(state, coin, slot, filler=True)
                if value > 0:
                    candidates.append((10.0 - value, mint, True))
        candidates.sort()

        fee = state.tx_fee_lamports()
        cash = state.free_cash_lamports()
        fillers_sent = 0
        for _key, mint, is_filler in candidates:
            if room <= 0 or len(orders) >= order_cap:
                break
            if is_filler and fillers_sent >= 1:
                continue
            cap = state.max_buy_lamports(mint)
            if is_filler:
                ticket = min(FILLER_SIZE, cap)
                if ticket < FILLER_SIZE:
                    continue
            else:
                ticket = min(TICKET_TARGET, cap)
                if ticket < TICKET_FLOOR:
                    continue
            if cash < ticket + fee:
                continue
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": ticket,
                           "max_slippage_bps": BUY_SLIPPAGE})
            self.ever_bought.add(mint)
            if is_filler:
                fillers_sent += 1
            coin = self.tracked[mint]
            coin.filler = is_filler
            coin.basis = 0.0       # set from the fill itself
            coin.bought_slot = slot
            coin.peak = 0.0
            cash -= ticket + fee
            room -= 1
        return orders


def main():
    bot = Bot()
    makefun_bot.run(bot.on_batch)


if __name__ == "__main__":
    main()
