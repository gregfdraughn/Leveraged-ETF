import json
import datetime as dt
from pathlib import Path

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetPortfolioHistoryRequest

NO_POSITION_ERROR_CODE = 40410000  # GET and DELETE /positions/{symbol} both use this

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "risk"
HALT_STATE_PATH = _DATA_DIR / "halt_state.json"
DAILY_LOSS_STATE_PATH = _DATA_DIR / "daily_loss_state.json"
TRAILING_STOPS_PATH = _DATA_DIR / "trailing_stops.json"
SCAN_METRICS_PATH = _DATA_DIR / "daily_scan_metrics.json"


# ---------------------------------------------------------------------------
# Market / account checks
# ---------------------------------------------------------------------------

def check_market_open(trading_client: TradingClient) -> bool:
    return trading_client.get_clock().is_open  # type: ignore[reportAttributeAccessIssue]


def check_max_drawdown(trading_client: TradingClient, max_drawdown_pct: float) -> tuple[bool, float]:
    history = trading_client.get_portfolio_history(
        GetPortfolioHistoryRequest(period="1A", timeframe="1D")
    )
    equity = [e for e in history.equity if e is not None]  # type: ignore[reportAttributeAccessIssue]
    if not equity:
        return False, 0.0

    current = float(trading_client.get_account().equity)  # type: ignore[reportAttributeAccessIssue]
    peak = max(max(equity), current)
    drawdown_pct = (peak - current) / peak if peak > 0 else 0.0
    return drawdown_pct >= max_drawdown_pct, drawdown_pct


def get_real_equity_history(trading_client: TradingClient) -> tuple[list, list]:
    """Strip Alpaca's pre-funding 0.0 padding and shift timestamps back one day."""
    history = trading_client.get_portfolio_history(
        GetPortfolioHistoryRequest(period="1A", timeframe="1D")
    )
    real_points = [
        (dt.datetime.fromtimestamp(t, dt.timezone.utc).date() - dt.timedelta(days=1), e)
        for t, e in zip(history.timestamp, history.equity)  # type: ignore[reportAttributeAccessIssue]
        if e
    ]
    dates = [d for d, _ in real_points]
    equity = [e for _, e in real_points]
    return dates, equity


def get_position_move_today(trading_client: TradingClient, symbol: str) -> float:
    try:
        position = trading_client.get_open_position(symbol)
    except APIError as e:
        if e.code == NO_POSITION_ERROR_CODE:
            return 0.0
        raise
    return float(position.unrealized_intraday_plpc)  # type: ignore[reportAttributeAccessIssue]


# ---------------------------------------------------------------------------
# Halt state (max drawdown -- persists until manually cleared)
# ---------------------------------------------------------------------------

def is_halted() -> bool:
    if not HALT_STATE_PATH.exists():
        return False
    return json.loads(HALT_STATE_PATH.read_text()).get("halted", False)


def set_halted(reason: str) -> None:
    HALT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HALT_STATE_PATH.write_text(json.dumps({
        "halted": True,
        "reason": reason,
        "halted_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }, indent=2))


def clear_halt() -> None:
    if HALT_STATE_PATH.exists():
        HALT_STATE_PATH.unlink()


# ---------------------------------------------------------------------------
# Daily loss state (self-clears the next trading day)
# ---------------------------------------------------------------------------

def get_daily_loss_level() -> str | None:
    if not DAILY_LOSS_STATE_PATH.exists():
        return None
    state = json.loads(DAILY_LOSS_STATE_PATH.read_text())
    return state.get("level") if state.get("handled_date") == dt.date.today().isoformat() else None


def set_daily_loss_level(level: str) -> None:
    DAILY_LOSS_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DAILY_LOSS_STATE_PATH.write_text(json.dumps({"handled_date": dt.date.today().isoformat(), "level": level}))


# ---------------------------------------------------------------------------
# Trailing stop state (per-symbol, lives within a single trading day)
# ---------------------------------------------------------------------------

def get_trailing_stops() -> dict:
    """Returns the full trailing stop state dict, keyed by symbol."""
    if not TRAILING_STOPS_PATH.exists():
        return {}
    return json.loads(TRAILING_STOPS_PATH.read_text())


def set_trailing_stop(symbol: str, entry_price: float, current_stop: float,
                       highest_price: float, qty: int, entry_time: str) -> None:
    stops = get_trailing_stops()
    stops[symbol] = {
        "entry_price": entry_price,
        "current_stop": current_stop,
        "highest_price": highest_price,
        "qty": qty,
        "entry_time": entry_time,
    }
    TRAILING_STOPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAILING_STOPS_PATH.write_text(json.dumps(stops, indent=2))


def update_trailing_stop(symbol: str, current_stop: float, highest_price: float) -> None:
    stops = get_trailing_stops()
    if symbol not in stops:
        return
    stops[symbol]["current_stop"] = current_stop
    stops[symbol]["highest_price"] = highest_price
    TRAILING_STOPS_PATH.write_text(json.dumps(stops, indent=2))


def clear_trailing_stop(symbol: str) -> None:
    stops = get_trailing_stops()
    stops.pop(symbol, None)
    TRAILING_STOPS_PATH.write_text(json.dumps(stops, indent=2))


def clear_all_trailing_stops() -> None:
    TRAILING_STOPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAILING_STOPS_PATH.write_text(json.dumps({}))


def mark_extend_overnight(symbol: str, overnight_stop: float) -> None:
    """Flag a position to skip force-flat and carry overnight, with a widened stop."""
    stops = get_trailing_stops()
    if symbol not in stops:
        return
    stops[symbol]["extend_overnight"] = True
    stops[symbol]["current_stop"] = overnight_stop
    TRAILING_STOPS_PATH.write_text(json.dumps(stops, indent=2))


def is_extended_overnight(symbol: str) -> bool:
    stops = get_trailing_stops()
    return stops.get(symbol, {}).get("extend_overnight", False)


# ---------------------------------------------------------------------------
# Position management
# ---------------------------------------------------------------------------

def flatten_position(trading_client: TradingClient, symbol: str) -> None:
    try:
        trading_client.close_position(symbol)
    except APIError as e:
        if e.code != NO_POSITION_ERROR_CODE:
            raise


def flatten_all_positions(trading_client: TradingClient, symbols: list[str]) -> None:
    for symbol in symbols:
        flatten_position(trading_client, symbol)


# ---------------------------------------------------------------------------
# Daily scan metrics (per-scan RVOL breakdown -- resets each calendar day)
# ---------------------------------------------------------------------------

def append_scan_metrics(scan_time: str, signal: dict) -> None:
    today = dt.date.today().isoformat()
    data = json.loads(SCAN_METRICS_PATH.read_text()) if SCAN_METRICS_PATH.exists() else {}
    if data.get("scan_date") != today:
        data = {"scan_date": today, "scans": []}
    data["scans"].append({
        "scan_time": scan_time,
        "sectors": {
            u: {"rvol": s.get("rvol"), "direction": s.get("direction")}
            for u, s in signal.get("all_sectors", {}).items()
        },
        "best_sector": signal.get("underlying"),
        "direction": signal.get("direction"),
    })
    SCAN_METRICS_PATH.write_text(json.dumps(data, indent=2))


def get_scan_metrics() -> dict:
    if not SCAN_METRICS_PATH.exists():
        return {}
    return json.loads(SCAN_METRICS_PATH.read_text())
