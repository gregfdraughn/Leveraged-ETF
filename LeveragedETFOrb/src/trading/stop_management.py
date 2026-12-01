import datetime as dt

from src.config import get_alpaca_client, get_alpaca_trading_client
from src.notifications import notifier
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

# Runs every 15 minutes from 9:45am to 3:30pm CT (via cron-job.org → workflow_dispatch).
# Ratchets the trailing stop upward as the position moves in our favor.
# This high-cadence discipline is what separated the 1st and 2nd place finishers in
# Trading Arena 2026 from the rest -- 20+ stop updates in a single session for the winner.

STRATEGY_NAME = "orb"


def notify(message: str) -> None:
    try:
        notifier.send_notification(message)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def run() -> None:
    stops = rm.get_trailing_stops()
    if not stops:
        print("No open trailing-stop positions -- nothing to do.")
        return

    if rm.is_halted():
        print("Halted -- stop management skipped.")
        return

    trading_client = get_alpaca_trading_client()
    data_client = get_alpaca_client()

    if not rm.check_market_open(trading_client):
        print("Market is closed -- nothing to do.")
        return

    for symbol, state in list(stops.items()):
        entry_price = state["entry_price"]
        current_stop = state["current_stop"]
        highest_price = state["highest_price"]

        quote = executor.get_latest_quote(data_client, symbol)
        current_price = float(quote.bid_price)  # type: ignore[reportAttributeAccessIssue]  # use bid for stop evaluation (conservative)

        unrealized_pct = (current_price - entry_price) / entry_price

        # Tighten the trailing stop once profit exceeds the aggressive threshold --
        # the winner in Trading Arena 2026 moved stops to 1% once the position was running
        stop_distance = (
            tqqq_orb.AGGRESSIVE_STOP_PCT
            if unrealized_pct >= tqqq_orb.PROFIT_AGGRESSIVE_THRESHOLD
            else tqqq_orb.TRAILING_STOP_PCT
        )

        # Ratchet: the stop only ever moves up (or stays put). Never step it backward.
        new_highest = max(highest_price, current_price)
        candidate_stop = new_highest * (1 - stop_distance)
        new_stop = max(current_stop, candidate_stop)

        if new_stop != current_stop or new_highest != highest_price:
            rm.update_trailing_stop(symbol, new_stop, new_highest)
            print(
                f"{symbol}: price=${current_price:.2f}, highest=${new_highest:.2f}, "
                f"stop ratcheted ${current_stop:.2f} → ${new_stop:.2f} "
                f"({stop_distance:.0%} trail, P&L {unrealized_pct:+.2%})"
            )

        # --- Stop triggered ---
        if current_price < new_stop:
            print(f"{symbol}: price ${current_price:.2f} < stop ${new_stop:.2f} -- closing position.")
            rm.flatten_position(trading_client, symbol)
            rm.clear_trailing_stop(symbol)

            # get_current_shares after close to verify -- log with qty from state as a fallback
            qty = state.get("qty", 0)
            executor.log_trade(
                None, symbol, STRATEGY_NAME, 0,
                note=f"stop_triggered_at_{current_price:.2f}_stop_{new_stop:.2f}"
            )
            notify(
                f"ORB bot: STOP TRIGGERED {symbol} @ ${current_price:.2f} "
                f"(stop was ${new_stop:.2f}, entry ${entry_price:.2f}, P&L {unrealized_pct:+.2%})"
            )
        else:
            if new_stop != current_stop:
                # Only notify on actual ratchet moves to avoid 15-min notification spam
                notify(
                    f"ORB bot: {symbol} stop ratcheted to ${new_stop:.2f} "
                    f"(price ${current_price:.2f}, P&L {unrealized_pct:+.2%})"
                )


if __name__ == "__main__":
    run()
