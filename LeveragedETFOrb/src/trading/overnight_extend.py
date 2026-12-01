import datetime as dt

from src.config import get_alpaca_client, get_alpaca_trading_client
from src.notifications import notifier
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

# Runs at 2:45pm CT (triggered by cron-job.org → workflow_dispatch).
# Checks whether any open intraday position is sufficiently profitable to carry overnight.
# If so: widens the trailing stop to OVERNIGHT_STOP_PCT (5%) and flags it so that
# force_flat.py at 3:30pm CT skips it.
#
# This captures the primary alpha pattern from the Trading Arena 2026 top two finishers:
# both held winning positions overnight into the next session rather than force-flattening.

STRATEGY_NAME = "orb"


def notify(message: str) -> None:
    try:
        notifier.send_notification(message)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def run() -> None:
    stops = rm.get_trailing_stops()
    if not stops:
        print("No open positions -- nothing to evaluate for overnight extension.")
        return

    if rm.is_halted():
        print("Halted -- skipping overnight extension check.")
        return

    trading_client = get_alpaca_trading_client()
    data_client    = get_alpaca_client()

    if not rm.check_market_open(trading_client):
        print("Market closed -- nothing to do.")
        return

    extended = []
    for symbol, state in list(stops.items()):
        if state.get("extend_overnight"):
            print(f"{symbol}: already flagged for overnight extension.")
            continue

        entry_price   = state["entry_price"]
        highest_price = state["highest_price"]
        quote         = executor.get_latest_quote(data_client, symbol)
        current_price = float(quote.ask_price)  # type: ignore[reportAttributeAccessIssue]
        unrealized_pct = (current_price - entry_price) / entry_price

        if unrealized_pct < tqqq_orb.EXTEND_PROFIT_MIN:
            print(
                f"{symbol}: unrealized P&L {unrealized_pct:+.2%} < {tqqq_orb.EXTEND_PROFIT_MIN:.1%} "
                f"threshold -- will force-flat normally."
            )
            continue

        # Widen stop to overnight distance (from highest, never step backward)
        overnight_stop = max(state["current_stop"], highest_price * (1 - tqqq_orb.OVERNIGHT_STOP_PCT))
        rm.mark_extend_overnight(symbol, overnight_stop)
        extended.append(f"{symbol} (+{unrealized_pct:.1%}, stop widened to ${overnight_stop:.2f})")
        print(
            f"{symbol}: extending overnight -- P&L {unrealized_pct:+.2%}, "
            f"stop ${state['current_stop']:.2f} → ${overnight_stop:.2f} ({tqqq_orb.OVERNIGHT_STOP_PCT:.0%} trail)"
        )

    if extended:
        notify(f"ORB bot: overnight extension: {', '.join(extended)}")
    else:
        notify("ORB bot: 2:45pm check -- no positions qualify for overnight extension.")


if __name__ == "__main__":
    run()
