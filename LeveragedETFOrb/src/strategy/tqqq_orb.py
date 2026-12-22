import datetime as dt
import json
from pathlib import Path

import pandas as pd

# Signal logic for the multi-sector leveraged ETF Opening Range Breakout strategy.
# Modeled on the 1st and 2nd-place finishers in Trading Arena 2026:
#   1st: highest-RVOL sector ORB break + VWAP on the underlying → enter the leveraged wrapper
#   2nd: carry TQQQ/SQQQ overnight into NFP/FOMC/CPI based on QQQ 20-day SMA direction

# Four sector pairs -- long the bull or bear wrapper, never short the market directly.
ETF_UNIVERSE: dict[str, dict[str, str]] = {
    "QQQ":  {"bull": "TQQQ", "bear": "SQQQ"},  # Nasdaq 100
    "XLK":  {"bull": "TECL", "bear": "TECS"},  # Technology
    "XLF":  {"bull": "FAS",  "bear": "FAZ"},   # Financials
    "SOXX": {"bull": "SOXL", "bear": "SOXS"},  # Semiconductors
}

# Backward-compatible aliases (QQQ pair, used by smoke test and backtest)
BULL_SYMBOL = ETF_UNIVERSE["QQQ"]["bull"]
BEAR_SYMBOL = ETF_UNIVERSE["QQQ"]["bear"]
UNDERLYING  = "QQQ"

ALL_ETF_SYMBOLS = [sym for pair in ETF_UNIVERSE.values() for sym in (pair["bull"], pair["bear"])]

ORB_WINDOW_MIN     = 30  # first 30 min of session (9:30–10:00 CT) -- not tunable
RVOL_LOOKBACK_DAYS = 20  # denominator window for RVOL -- not tunable
MACRO_TREND_WINDOW = 20  # SMA period for overnight direction -- not tunable

# Tunable strategy parameters — loaded from params.json so the advisor can update them.
_PARAMS = json.loads((Path(__file__).parent / "params.json").read_text())
RVOL_THRESHOLD              = float(_PARAMS["rvol_threshold"])
TRAILING_STOP_PCT           = float(_PARAMS["trailing_stop_pct"])
AGGRESSIVE_STOP_PCT         = float(_PARAMS["aggressive_stop_pct"])
PROFIT_AGGRESSIVE_THRESHOLD = float(_PARAMS["profit_aggressive_threshold"])
OVERNIGHT_STOP_PCT          = float(_PARAMS["overnight_stop_pct"])
EXTEND_PROFIT_MIN           = float(_PARAMS["extend_profit_min"])
TARGET_ALLOCATION_PCT       = float(_PARAMS["target_allocation_pct"])
MACRO_POSITION_CAP_PCT      = float(_PARAMS["macro_position_cap_pct"])


def _session_open_cutoff(df: pd.DataFrame) -> pd.Timestamp:
    return df["timestamp"].iloc[0] + pd.Timedelta(minutes=ORB_WINDOW_MIN)


def compute_signal(df_1m: pd.DataFrame) -> dict:
    """
    Compute today's ORB + RVOL + VWAP signal for a single underlying.

    df_1m: intraday bars (any timeframe ≤ 30 min) for the underlying, sorted
           oldest-to-newest; must span today + at least RVOL_LOOKBACK_DAYS history.
    Returns dict with keys: direction ("bull"|"bear"|None), rvol, or_high, or_low,
                             vwap, latest_price.
    """
    if df_1m.empty or len(df_1m) < ORB_WINDOW_MIN + 1:
        return {"direction": None, "rvol": None, "or_high": None, "or_low": None,
                "vwap": None, "latest_price": None}

    df = df_1m.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    today_date = df["timestamp"].iloc[-1].date()
    today_mask = df["timestamp"].dt.date == today_date
    df_today = df[today_mask].reset_index(drop=True)
    df_hist  = df[~today_mask]

    if len(df_today) < ORB_WINDOW_MIN + 1:
        return {"direction": None, "rvol": None, "or_high": None, "or_low": None,
                "vwap": None, "latest_price": None}

    orb_cutoff = _session_open_cutoff(df_today)
    orb_bars   = df_today[df_today["timestamp"] < orb_cutoff]
    or_high    = float(orb_bars["high"].max())
    or_low     = float(orb_bars["low"].min())
    today_orb_volume = float(orb_bars["volume"].sum())

    rvol = None
    if not df_hist.empty:
        hist_dates = sorted(df_hist["timestamp"].dt.date.unique())[-RVOL_LOOKBACK_DAYS:]
        orb_vols = []
        for d in hist_dates:
            d_bars = df_hist[df_hist["timestamp"].dt.date == d].reset_index(drop=True)
            if d_bars.empty:
                continue
            cutoff = d_bars["timestamp"].iloc[0] + pd.Timedelta(minutes=ORB_WINDOW_MIN)
            orb_vols.append(float(d_bars[d_bars["timestamp"] < cutoff]["volume"].sum()))
        if orb_vols:
            avg = sum(orb_vols) / len(orb_vols)
            rvol = today_orb_volume / avg if avg > 0 else None

    df_today = df_today.assign(
        cum_vol=df_today["volume"].cumsum(),
        cum_pv=(df_today["close"] * df_today["volume"]).cumsum(),
    )
    df_today = df_today.assign(vwap=df_today["cum_pv"] / df_today["cum_vol"].replace(0, float("nan")))

    latest       = df_today.iloc[-1]
    vwap         = float(latest["vwap"])
    latest_price = float(latest["close"])

    direction = None
    if rvol is not None and rvol >= RVOL_THRESHOLD:
        if latest_price > or_high and latest_price > vwap:
            direction = "bull"
        elif latest_price < or_low and latest_price < vwap:
            direction = "bear"

    return {"direction": direction, "rvol": rvol, "or_high": or_high,
            "or_low": or_low, "vwap": vwap, "latest_price": latest_price}


def scan_universe(bars_by_underlying: dict[str, pd.DataFrame]) -> dict:
    """
    Scan all five sector underlyings and return the signal with the highest RVOL.

    bars_by_underlying: maps underlying ticker → DataFrame of intraday bars
                        (today + RVOL_LOOKBACK_DAYS history).
    Returns the best signal dict plus:
      underlying   str -- e.g. "SOXX"
      bull_symbol  str -- e.g. "SOXL"
      bear_symbol  str -- e.g. "SOXS"
      all_sectors  dict -- per-sector {rvol, direction} for every scanned underlying
    or {"direction": None, "all_sectors": {}} if no sector has a valid signal.
    """
    all_sectors: dict = {}
    best: dict | None = None
    for underlying, df in bars_by_underlying.items():
        if underlying not in ETF_UNIVERSE:
            continue
        sig = compute_signal(df)
        all_sectors[underlying] = sig
        if sig["direction"] is None:
            continue
        if best is None or (sig["rvol"] or 0) > (best["rvol"] or 0):
            pair = ETF_UNIVERSE[underlying]
            best = {**sig, "underlying": underlying,
                    "bull_symbol": pair["bull"], "bear_symbol": pair["bear"]}
    result = best or {"direction": None}
    result["all_sectors"] = all_sectors
    return result


def overnight_direction(df_1d: pd.DataFrame) -> str | None:
    """
    Determine overnight positioning direction from daily bars (any underlying).
    Returns "bull" if latest close > MACRO_TREND_WINDOW-day SMA, "bear" if below,
    None if there is insufficient data.
    """
    if len(df_1d) < MACRO_TREND_WINDOW + 1:
        return None
    closes = df_1d["close"].values
    sma    = float(closes[-MACRO_TREND_WINDOW - 1 : -1].mean())
    latest = float(closes[-1])
    if latest > sma:
        return "bull"
    if latest < sma:
        return "bear"
    return None


def symbol_for_direction(direction: str) -> str:
    """Return the QQQ-pair ETF for a given direction (backward-compat helper)."""
    return BULL_SYMBOL if direction == "bull" else BEAR_SYMBOL


if __name__ == "__main__":
    from src.data.market_data import get_bars
    start = dt.date.today() - dt.timedelta(days=RVOL_LOOKBACK_DAYS + 5)
    df = get_bars(UNDERLYING, start, dt.date.today() + dt.timedelta(days=1), interval="1m")
    sig = compute_signal(df)
    print(sig)
