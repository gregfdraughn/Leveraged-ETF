from src.config import get_alpaca_trading_client
from src.notifications import notifier
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

# Runs once at 3:30pm CT (triggered by cron-job.org → workflow_dispatch).
# Closes all open positions and clears the trailing-stop state.
#
# Force-flat timing is an execution discipline insight from Trading Arena 2026:
# the 1st-place finisher held their conviction trade until 15:41 PM and the 2nd until 15:26 PM,
# but all three explicitly wound down before close. 3:30 CT gives 30 minutes of buffer before
# the 4:00pm ET close -- important with 3x leveraged ETFs that can gap hard at close.

STRATEGY_NAME = "orb"
ALL_SYMBOLS = tqqq_orb.ALL_ETF_SYMBOLS


def notify(message: str) -> None:
    try:
        notifier.send_notification(message)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def run() -> None:
    trading_client = get_alpaca_trading_client()
    stops = rm.get_trailing_stops()

    closed = []
    extended = []
    for symbol in ALL_SYMBOLS:
        shares = executor.get_current_shares(trading_client, symbol)
        if shares <= 0:
            continue
        if stops.get(symbol, {}).get("extend_overnight"):
            extended.append(f"{shares} {symbol}")
            print(f"Force-flat: keeping {shares} {symbol} -- flagged for overnight extension.")
            continue
        rm.flatten_position(trading_client, symbol)
        closed.append(f"{shares} {symbol}")
        executor.log_trade(None, symbol, STRATEGY_NAME, 0, note="force_flat")
        print(f"Force-flat: closed {shares} shares of {symbol}")

    # Clear stops only for symbols we actually closed; leave extended ones intact
    for symbol in ALL_SYMBOLS:
        if not stops.get(symbol, {}).get("extend_overnight"):
            rm.clear_trailing_stop(symbol)

    if closed:
        notify(f"ORB bot: force-flat at 3:30pm CT -- closed {', '.join(closed)}"
               + (f" | holding overnight: {', '.join(extended)}" if extended else ""))
    elif extended:
        notify(f"ORB bot: force-flat -- all positions held overnight: {', '.join(extended)}")
    else:
        print("Force-flat: no open positions to close.")

    # Reset daily loss state so tomorrow starts fresh (same auto-clear the original system uses)
    # (The state file clears itself by date comparison, but removing it explicitly avoids
    # any edge case where the file was written today and needs to stay clean overnight.)


if __name__ == "__main__":
    run()
