import datetime as dt
import json
from pathlib import Path

from src.config import get_alpaca_trading_client
from src.notifications import notifier
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

STATE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "risk" / "eod_summary_state.json"
STRATEGY_NAME = "orb"


def notify(message: str) -> None:
    try:
        notifier.send_notification(message)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def _already_sent_today() -> bool:
    if not STATE_PATH.exists():
        return False
    return json.loads(STATE_PATH.read_text()).get("last_sent_date") == dt.date.today().isoformat()


def _mark_sent_today() -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps({"last_sent_date": dt.date.today().isoformat()}))


def run() -> None:
    if _already_sent_today():
        print("EOD summary already sent today -- skipping.")
        return

    trading_client = get_alpaca_trading_client()

    account = trading_client.get_account()
    equity = float(account.equity)  # type: ignore[reportAttributeAccessIssue]
    last_equity = float(account.last_equity)  # type: ignore[reportAttributeAccessIssue]
    daily_pnl_pct = (equity - last_equity) / last_equity if last_equity > 0 else 0.0
    daily_pnl_dollars = equity - last_equity

    _, drawdown_pct = rm.check_max_drawdown(trading_client, max_drawdown_pct=1.0)

    # Check whether any leveraged ETF position is still open (force_flat should have cleared)
    open_positions = [
        f"{executor.get_current_shares(trading_client, s)} {s}"
        for s in tqqq_orb.ALL_ETF_SYMBOLS
        if executor.get_current_shares(trading_client, s) > 0
    ]
    position_note = f" | WARNING: still open: {', '.join(open_positions)}" if open_positions else " | flat"

    strategy_start = executor.find_strategy_start_date()
    total_pnl_pct = total_pnl_dollars = None
    if strategy_start:
        dates, equity_history = rm.get_real_equity_history(trading_client)
        start_equity = next((e for d, e in zip(dates, equity_history) if d >= strategy_start), None)
        if start_equity:
            total_pnl_dollars = equity - start_equity
            total_pnl_pct = equity / start_equity - 1

    message = (
        f"ORB EOD: equity=${equity:,.2f} ({daily_pnl_pct:+.2%}, ${daily_pnl_dollars:+,.2f} today), "
        f"drawdown={drawdown_pct:.2%} from peak{position_note}"
    )
    if total_pnl_pct is not None:
        message += f", total since {strategy_start}: {total_pnl_pct:+.2%} (${total_pnl_dollars:+,.2f})"

    print(message)
    notify(message)
    _mark_sent_today()


if __name__ == "__main__":
    run()
