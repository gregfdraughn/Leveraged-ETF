import datetime as dt

from src.config import get_alpaca_client, get_alpaca_trading_client
from src.data.market_data import get_bars
from src.data.economic_calendar import get_events_today
from src.notifications import notifier
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

# Runs hourly starting at 10:30am CT (triggered by cron-job.org → workflow_dispatch).
# Scans all five sector underlyings for the highest-RVOL ORB signal and enters
# the matching leveraged ETF wrapper if one fires.
# stop_management.py handles 15-min ratcheting; force_flat.py closes everything at 3:30pm CT.

MAX_DRAWDOWN_PCT = 0.15
STRATEGY_NAME    = "orb"


def notify(message: str) -> None:
    try:
        notifier.send_notification(message)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def _already_have_position(trading_client) -> str | None:
    """Return the symbol of any open leveraged ETF position, or None if flat."""
    for symbol in tqqq_orb.ALL_ETF_SYMBOLS:
        if executor.get_current_shares(trading_client, symbol) > 0:
            return symbol
    return None


def run() -> None:
    trading_client = get_alpaca_trading_client()
    data_client    = get_alpaca_client()

    if rm.is_halted():
        print("Halted (max drawdown previously breached) -- skipping entry scan.")
        notify("ORB bot: still halted from a prior max-drawdown breach. Needs manual review/clear_halt().")
        return

    if not rm.check_market_open(trading_client):
        print("Market is closed -- nothing to do.")
        return

    dd_breached, drawdown_pct = rm.check_max_drawdown(trading_client, MAX_DRAWDOWN_PCT)
    if dd_breached:
        print(f"Max drawdown breached ({drawdown_pct:.2%}) -- flattening all positions and halting.")
        rm.flatten_all_positions(trading_client, tqqq_orb.ALL_ETF_SYMBOLS)
        rm.clear_all_trailing_stops()
        rm.set_halted(f"Max drawdown {drawdown_pct:.2%} breached limit {MAX_DRAWDOWN_PCT:.2%}")
        executor.log_trade(None, "ALL", STRATEGY_NAME, None, note=f"max_drawdown_breach_{drawdown_pct:.2%}")
        notify(f"ORB bot: MAX DRAWDOWN BREACH ({drawdown_pct:.2%}) -- all positions flattened, bot halted.")
        return

    open_symbol = _already_have_position(trading_client)
    if open_symbol:
        print(f"Already holding {open_symbol} -- skipping entry scan.")
        return

    # Fetch intraday bars for all five sector underlyings
    lookback_start = dt.date.today() - dt.timedelta(days=tqqq_orb.RVOL_LOOKBACK_DAYS + 5)
    end            = dt.date.today() + dt.timedelta(days=1)
    bars_by_underlying: dict[str, object] = {}
    for underlying in tqqq_orb.ETF_UNIVERSE:
        bars_by_underlying[underlying] = get_bars(underlying, lookback_start, end, interval="1m")

    signal = tqqq_orb.scan_universe(bars_by_underlying)
    underlying = signal.get("underlying", tqqq_orb.UNDERLYING)
    rvol_str   = f"{signal['rvol']:.2f}" if signal.get("rvol") else "N/A"
    print(
        f"Signal: direction={signal['direction']}, sector={underlying}, rvol={rvol_str}, "
        f"or_high={signal.get('or_high')}, or_low={signal.get('or_low')}, "
        f"latest={signal.get('latest_price')}"
    )
    rm.append_scan_metrics(dt.datetime.now(dt.timezone.utc).isoformat(), signal)

    if signal["direction"] is None:
        executor.log_trade(None, underlying, STRATEGY_NAME, 0, note="no_signal")
        notify(f"ORB bot: no signal across all 5 sectors (best RVOL={rvol_str}, threshold {tqqq_orb.RVOL_THRESHOLD}x)")
        return

    symbol = signal["bull_symbol"] if signal["direction"] == "bull" else signal["bear_symbol"]

    account    = trading_client.get_account()
    equity     = float(account.equity)  # type: ignore[reportAttributeAccessIssue]
    alloc_pct  = tqqq_orb.TARGET_ALLOCATION_PCT

    macro_events = get_events_today()
    if macro_events:
        if alloc_pct > tqqq_orb.MACRO_POSITION_CAP_PCT:
            alloc_pct = tqqq_orb.MACRO_POSITION_CAP_PCT
        print(f"Macro event today ({', '.join(macro_events)}) -- capping allocation at {alloc_pct:.0%}")

    quote        = executor.get_latest_quote(data_client, symbol)
    target_shares = int(equity * alloc_pct / quote.ask_price)  # type: ignore[reportAttributeAccessIssue]

    if target_shares < 1:
        print(f"Target shares < 1 ({symbol} ask=${quote.ask_price:.2f}) -- not enough equity to trade.")  # type: ignore[reportAttributeAccessIssue]
        return

    order = executor.submit_rebalance_order(
        trading_client, data_client, symbol, STRATEGY_NAME, 1, target_shares, 0
    )

    if order is None:
        print(f"Order already submitted today for {symbol} -- skipping.")
        return

    order        = executor.reconcile_fill(trading_client, order.id)
    filled_price = float(order.filled_avg_price or quote.ask_price)  # type: ignore[reportAttributeAccessIssue]

    initial_stop = filled_price * (1 - tqqq_orb.TRAILING_STOP_PCT)
    rm.set_trailing_stop(
        symbol=symbol,
        entry_price=filled_price,
        current_stop=initial_stop,
        highest_price=filled_price,
        qty=int(float(order.filled_qty or target_shares)),  # type: ignore[reportAttributeAccessIssue]
        entry_time=dt.datetime.now(dt.timezone.utc).isoformat(),
    )

    executor.log_trade(order, symbol, STRATEGY_NAME, 1)
    side = order.side.value.upper()  # type: ignore[reportAttributeAccessIssue]
    notify(
        f"ORB bot: {side} {order.qty} {symbol} @ ~${filled_price:.2f} | "  # type: ignore[reportAttributeAccessIssue]
        f"signal={signal['direction']} sector={underlying} RVOL={rvol_str}x | "
        f"stop=${initial_stop:.2f} ({tqqq_orb.TRAILING_STOP_PCT:.0%} trail)"
        + (f" | macro: {', '.join(macro_events)}" if macro_events else "")
    )
    print(f"Entered {symbol}: {order.qty} shares @ ${filled_price:.2f}, stop=${initial_stop:.2f}")  # type: ignore[reportAttributeAccessIssue]


if __name__ == "__main__":
    run()
