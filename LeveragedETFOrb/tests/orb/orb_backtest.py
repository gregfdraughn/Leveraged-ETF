"""
In-sample backtest of the multi-sector leveraged ETF ORB strategy with overnight extension.

Tracks three separate P&L streams:
  1. Intraday ORB  — scan 4 sector underlyings for highest RVOL; enter leveraged ETF; 2% trailing stop; force-flat at session end.
  2. Overnight extend  — when the intraday position is profitable >= EXTEND_PROFIT_MIN at the 2:30pm bar, carry it overnight instead of force-flattening; 5% overnight stop.
  3. Macro overnight  — on days before NFP/FOMC/CPI, enter TQQQ or SQQQ based on QQQ 20-day SMA direction; exit next session's first bar; 5% stop.

Run:
    python -m tests.orb.orb_backtest
"""
import datetime as dt
import math
import statistics

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.data.market_data import get_bars
from src.data.economic_calendar import _ALL_EVENTS
import src.strategy.tqqq_orb as _orb_module
from src.strategy.tqqq_orb import (
    ETF_UNIVERSE, BULL_SYMBOL, BEAR_SYMBOL, UNDERLYING,
    ORB_WINDOW_MIN, RVOL_LOOKBACK_DAYS, MACRO_TREND_WINDOW,
)

BACKTEST_START  = dt.date(2024, 1, 1)
BACKTEST_END    = dt.date.today()
BARS_PER_YEAR   = 252
ORB_BARS        = ORB_WINDOW_MIN // 15   # 2 × 15-min bars = 30-min opening range
SLIPPAGE        = 0.001                  # 0.1% each side
RVOL_THRESHOLDS = [2.0, 3.0, 4.0, 5.0]

ALL_UNDERLYINGS = list(ETF_UNIVERSE.keys())
MACRO_DATES     = set(_ALL_EVENTS.keys())

# Bar index approximately corresponding to 2:30pm CT (session open + 5h = 20 × 15-min bars)
EXTEND_CHECK_BAR = 20


def _default_params() -> dict:
    return {
        "rvol_threshold":              _orb_module.RVOL_THRESHOLD,
        "trailing_stop_pct":           _orb_module.TRAILING_STOP_PCT,
        "aggressive_stop_pct":         _orb_module.AGGRESSIVE_STOP_PCT,
        "profit_aggressive_threshold": _orb_module.PROFIT_AGGRESSIVE_THRESHOLD,
        "overnight_stop_pct":          _orb_module.OVERNIGHT_STOP_PCT,
        "extend_profit_min":           _orb_module.EXTEND_PROFIT_MIN,
    }


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load(symbol: str, interval: str = "15m") -> pd.DataFrame:
    df = get_bars(symbol, BACKTEST_START, BACKTEST_END + dt.timedelta(days=1), interval=interval)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = df["timestamp"].dt.date
    return df.sort_values("timestamp").reset_index(drop=True)


def _session(df: pd.DataFrame, date: dt.date) -> pd.DataFrame:
    return df[df["date"] == date].reset_index(drop=True)


# ---------------------------------------------------------------------------
# RVOL pre-computation
# ---------------------------------------------------------------------------

def _build_rvol_series(df: pd.DataFrame) -> dict[dt.date, float]:
    dates = sorted(df["date"].unique())
    orb_vols: dict[dt.date, float] = {}
    for d in dates:
        bars = _session(df, d)
        if len(bars) >= ORB_BARS:
            orb_vols[d] = float(bars.iloc[:ORB_BARS]["volume"].sum())

    dates_with_vol = sorted(orb_vols)
    vols = pd.Series([orb_vols[d] for d in dates_with_vol], index=dates_with_vol)
    rolling_avg = vols.shift(1).rolling(window=RVOL_LOOKBACK_DAYS, min_periods=5).mean()

    rvol: dict[dt.date, float] = {}
    for d, avg in rolling_avg.items():
        if avg and avg > 0 and d in orb_vols:
            rvol[d] = orb_vols[d] / avg
    return rvol


# ---------------------------------------------------------------------------
# Signal (single underlying, single day)
# ---------------------------------------------------------------------------

def _signal(bars_today: pd.DataFrame) -> dict:
    if len(bars_today) <= ORB_BARS:
        return {"direction": None}
    orb     = bars_today.iloc[:ORB_BARS]
    or_high = float(orb["high"].max())
    or_low  = float(orb["low"].min())
    cum_pv  = (bars_today["close"] * bars_today["volume"]).cumsum()
    cum_vol = bars_today["volume"].cumsum()
    vwap    = float(cum_pv.iloc[ORB_BARS] / cum_vol.iloc[ORB_BARS])
    price   = float(bars_today.iloc[ORB_BARS]["close"])
    if price > or_high and price > vwap:
        return {"direction": "bull", "or_high": or_high, "or_low": or_low}
    if price < or_low and price < vwap:
        return {"direction": "bear", "or_high": or_high, "or_low": or_low}
    return {"direction": None}


# ---------------------------------------------------------------------------
# Trade simulation
# ---------------------------------------------------------------------------

def _simulate(df_etf_today: pd.DataFrame, params: dict) -> dict | None:
    """Standard intraday simulate with trailing stop, force-flat at session end."""
    if len(df_etf_today) <= ORB_BARS:
        return None
    trailing_stop_pct           = params["trailing_stop_pct"]
    aggressive_stop_pct         = params["aggressive_stop_pct"]
    profit_aggressive_threshold = params["profit_aggressive_threshold"]

    entry_idx   = min(ORB_BARS, len(df_etf_today) - 1)
    entry_price = float(df_etf_today.iloc[entry_idx]["close"])
    stop        = entry_price * (1 - trailing_stop_pct)
    highest     = entry_price
    exit_price  = None
    exit_reason = "force_flat"
    profit_at_extend_bar: float | None = None

    for i, (_, bar) in enumerate(df_etf_today.iloc[entry_idx + 1:].iterrows()):
        bar_abs = entry_idx + 1 + i
        p       = float(bar["close"])
        pnl_pct = (p - entry_price) / entry_price
        dist    = aggressive_stop_pct if pnl_pct >= profit_aggressive_threshold else trailing_stop_pct
        highest = max(highest, p)
        stop    = max(stop, highest * (1 - dist))
        if p < stop:
            exit_price  = p
            exit_reason = "stop_triggered"
            break
        if bar_abs == EXTEND_CHECK_BAR and profit_at_extend_bar is None:
            profit_at_extend_bar = pnl_pct

    if exit_price is None:
        exit_price = float(df_etf_today.iloc[-1]["close"])

    gross = (exit_price - entry_price) / entry_price
    return {
        "net": gross - SLIPPAGE * 2,
        "exit_reason": exit_reason,
        "entry_price": entry_price,
        "last_price": float(df_etf_today.iloc[-1]["close"]),
        "stopped": exit_reason == "stop_triggered",
        "profit_at_extend_bar": profit_at_extend_bar,
        "highest_price": highest,
    }


def _simulate_overnight_ext(result: dict, df_etf_next: pd.DataFrame, params: dict) -> float:
    """Hold today's close to tomorrow's first bar, capped by overnight_stop_pct."""
    if df_etf_next.empty:
        return 0.0
    entry_price = result["last_price"]
    next_open   = float(df_etf_next.iloc[0]["close"])
    raw_return  = (next_open - entry_price) / entry_price
    return max(raw_return, -params["overnight_stop_pct"]) - SLIPPAGE * 2


# ---------------------------------------------------------------------------
# Single threshold pass (all sectors)
# ---------------------------------------------------------------------------

def _run(rvol_threshold: float, trading_dates,
         rvol_by_underlying: dict[str, dict[dt.date, float]],
         df_15m_by_underlying: dict[str, pd.DataFrame],
         df_15m_by_etf: dict[str, pd.DataFrame],
         params: dict) -> tuple[list, list, list]:
    """
    Returns (intraday_daily_returns, extension_daily_returns, trade_log).
    intraday_daily_returns: return for each day from the ORB trade (force-flat version)
    extension_daily_returns: ADDITIONAL overnight return for days where extension qualifies
    """
    extend_profit_min = params["extend_profit_min"]
    intraday_returns  = []
    extension_returns = []
    trade_log         = []

    for i, date in enumerate(trading_dates):
        best_underlying = None
        best_rvol       = 0.0
        for u in ALL_UNDERLYINGS:
            rv = rvol_by_underlying[u].get(date)
            if rv is not None and rv >= rvol_threshold and rv > best_rvol:
                best_rvol       = rv
                best_underlying = u

        if best_underlying is None:
            intraday_returns.append(0.0)
            extension_returns.append(0.0)
            continue

        bars_today = _session(df_15m_by_underlying[best_underlying], date)
        sig        = _signal(bars_today)
        if sig["direction"] is None:
            intraday_returns.append(0.0)
            extension_returns.append(0.0)
            continue

        pair      = ETF_UNIVERSE[best_underlying]
        etf_sym   = pair["bull"] if sig["direction"] == "bull" else pair["bear"]
        etf_today = _session(df_15m_by_etf[etf_sym], date)
        result    = _simulate(etf_today, params)
        if result is None:
            intraday_returns.append(0.0)
            extension_returns.append(0.0)
            continue

        intraday_returns.append(result["net"])

        ext_return = 0.0
        p_ext = result.get("profit_at_extend_bar")
        if (p_ext is not None
                and p_ext >= extend_profit_min
                and not result["stopped"]
                and i + 1 < len(trading_dates)):
            next_date = trading_dates[i + 1]
            etf_next  = _session(df_15m_by_etf[etf_sym], next_date)
            ext_return = _simulate_overnight_ext(result, etf_next, params)

        extension_returns.append(ext_return)
        trade_log.append({
            "date": date, "underlying": best_underlying, "etf": etf_sym,
            "direction": sig["direction"], "rvol": best_rvol,
            "net": result["net"], "exit_reason": result["exit_reason"],
            "extended": p_ext is not None and p_ext >= extend_profit_min and not result["stopped"],
            "ext_return": ext_return,
        })

    return intraday_returns, extension_returns, trade_log


# ---------------------------------------------------------------------------
# Overnight macro overlay
# ---------------------------------------------------------------------------

def _build_sma_series(df_1d: pd.DataFrame) -> dict[dt.date, str | None]:
    df     = df_1d.sort_values("date").reset_index(drop=True)
    closes = df["close"].values
    dates  = df["date"].values
    sma    = pd.Series(closes).rolling(window=MACRO_TREND_WINDOW).mean().shift(1).values
    result: dict[dt.date, str | None] = {}
    for i, d in enumerate(dates):
        if np.isnan(sma[i]):
            result[d] = None
        elif closes[i] > sma[i]:
            result[d] = "bull"
        elif closes[i] < sma[i]:
            result[d] = "bear"
        else:
            result[d] = None
    return result


def _run_overnight(trading_dates,
                   df_15m_bull: pd.DataFrame, df_15m_bear: pd.DataFrame,
                   sma_direction: dict[dt.date, str | None],
                   params: dict) -> tuple[list, list]:
    overnight_stop_pct = params["overnight_stop_pct"]
    daily_returns = [0.0] * len(trading_dates)
    trade_log     = []
    for i, date in enumerate(trading_dates):
        if i + 1 >= len(trading_dates):
            continue
        next_date = trading_dates[i + 1]
        if next_date not in MACRO_DATES:
            continue
        direction = sma_direction.get(date)
        if direction is None:
            continue
        df_etf    = df_15m_bull if direction == "bull" else df_15m_bear
        etf_sym   = BULL_SYMBOL if direction == "bull" else BEAR_SYMBOL
        today_etf = _session(df_etf, date)
        next_etf  = _session(df_etf, next_date)
        if today_etf.empty or next_etf.empty:
            continue
        entry_price = float(today_etf.iloc[-1]["close"])
        exit_price  = float(next_etf.iloc[0]["close"])
        raw_return  = (exit_price - entry_price) / entry_price
        net_return  = max(raw_return, -overnight_stop_pct) - SLIPPAGE * 2
        daily_returns[i] += net_return
        trade_log.append({
            "date": date, "next_date": next_date, "etf": etf_sym,
            "direction": direction, "net": net_return, "type": "overnight_macro",
        })
    return daily_returns, trade_log


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metrics(daily_returns, trade_log, n_days) -> dict:
    n = len(trade_log)
    if n == 0:
        return {"n": 0, "pct_days": 0, "win_rate": 0, "pf": 0, "sharpe": None, "cum": 0}
    winners = [t for t in trade_log if t["net"] > 0]
    losers  = [t for t in trade_log if t["net"] <= 0]
    gp = sum(t["net"] for t in winners)
    gl = abs(sum(t["net"] for t in losers))
    pf = gp / gl if gl > 0 else float("inf")
    nz = [r for r in daily_returns if r != 0.0]
    sharpe = None
    if len(nz) >= 2:
        std = statistics.stdev(nz)
        if std:
            sharpe = statistics.mean(nz) / std * math.sqrt(BARS_PER_YEAR)
    cum = 1.0
    for r in daily_returns:
        cum *= (1 + r)
    return {"n": n, "pct_days": n / n_days,
            "win_rate": len(winners) / n, "pf": pf, "sharpe": sharpe, "cum": cum - 1}


# ---------------------------------------------------------------------------
# Statistical significance
# ---------------------------------------------------------------------------

def _stat_tests(daily_returns: list, trade_log: list, label: str, n_bootstrap: int = 10_000) -> None:
    """
    Three tests on a return series:
      1. One-sample t-test: H0 = mean trade return is zero (one-sided, > 0)
      2. Bootstrap Sharpe 95% CI (resample daily returns with replacement)
      3. Permutation test on cumulative return (shuffle daily returns, compare to observed)
    """
    trade_returns = [t["net"] for t in trade_log]
    active_daily  = [r for r in daily_returns if r != 0.0]

    print(f"\n{'='*60}")
    print(f"STATISTICAL TESTS — {label}")
    print(f"{'='*60}")
    print(f"  Trade-level sample:  n={len(trade_returns)}")
    print(f"  Active trading days: n={len(active_daily)}")

    # 1. t-test on individual trade returns
    if len(trade_returns) >= 5:
        t_stat, p_two = scipy_stats.ttest_1samp(trade_returns, popmean=0.0)
        p_one = p_two / 2 if t_stat > 0 else 1.0 - p_two / 2
        mean_r = statistics.mean(trade_returns)
        se     = scipy_stats.sem(trade_returns)
        ci_lo  = mean_r - 1.96 * se
        ci_hi  = mean_r + 1.96 * se
        sig    = "***" if p_one < 0.01 else ("**" if p_one < 0.05 else ("*" if p_one < 0.10 else ""))
        print(f"\n  [1] One-sample t-test (H0: mean trade return = 0, H1: > 0)")
        print(f"      mean return:  {mean_r:+.4%}")
        print(f"      95% CI:       [{ci_lo:+.4%}, {ci_hi:+.4%}]")
        print(f"      t-statistic:  {t_stat:.3f}")
        print(f"      p-value:      {p_one:.4f}  {sig}")
    else:
        print("\n  [1] t-test: insufficient trades.")

    # 2. Bootstrap Sharpe 95% CI
    if len(active_daily) >= 10:
        rng = np.random.default_rng(42)
        arr = np.array(active_daily)
        boot_sharpes = []
        for _ in range(n_bootstrap):
            sample = rng.choice(arr, size=len(arr), replace=True)
            std = sample.std(ddof=1)
            if std > 0:
                boot_sharpes.append(sample.mean() / std * math.sqrt(BARS_PER_YEAR))
        boot_sharpes = np.array(boot_sharpes)
        ci_lo_sh, ci_hi_sh = np.percentile(boot_sharpes, [2.5, 97.5])
        observed_sharpe = arr.mean() / arr.std(ddof=1) * math.sqrt(BARS_PER_YEAR)
        p_sharpe = float((boot_sharpes <= 0).mean())
        print(f"\n  [2] Bootstrap Sharpe ratio ({n_bootstrap:,} resamples)")
        print(f"      observed Sharpe:  {observed_sharpe:.3f}")
        print(f"      95% CI:           [{ci_lo_sh:.3f}, {ci_hi_sh:.3f}]")
        print(f"      P(Sharpe <= 0):   {p_sharpe:.4f}")
    else:
        print("\n  [2] Bootstrap Sharpe: insufficient active days.")

    # 3. Permutation test on cumulative return
    if len(daily_returns) >= 20:
        rng2 = np.random.default_rng(99)
        arr_all = np.array(daily_returns)
        observed_cum = float(np.prod(1 + arr_all)) - 1
        perm_cums = []
        for _ in range(n_bootstrap):
            shuffled = rng2.permutation(arr_all)
            perm_cums.append(float(np.prod(1 + shuffled)) - 1)
        perm_cums = np.array(perm_cums)
        p_perm = float((perm_cums >= observed_cum).mean())
        print(f"\n  [3] Permutation test on cumulative return ({n_bootstrap:,} shuffles)")
        print(f"      observed cumulative return: {observed_cum:+.2%}")
        print(f"      p-value (H0: returns random): {p_perm:.4f}  {'***' if p_perm < 0.01 else ('**' if p_perm < 0.05 else ('*' if p_perm < 0.10 else ''))}")
    else:
        print("\n  [3] Permutation test: insufficient data.")

    print(f"\n  Significance: *** p<0.01  ** p<0.05  * p<0.10")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _t_stat_from_trades(trade_returns: list) -> tuple[float, float]:
    """Returns (t_stat, p_value_one_sided) for trade returns vs 0."""
    if len(trade_returns) < 5:
        return float("nan"), float("nan")
    t_stat, p_two = scipy_stats.ttest_1samp(trade_returns, popmean=0.0)
    p_one = p_two / 2 if t_stat > 0 else 1.0 - p_two / 2
    return float(t_stat), float(p_one)


def run_backtest(
    params_override: dict | None = None,
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
) -> dict:
    """
    Run the backtest and return a metrics dict.

    params_override: if provided, use these values instead of params.json defaults.
                     Runs only the specified rvol_threshold (no sweep).
    start_date / end_date: filter trading days (for walk-forward splits).
    Returns dict with keys: t_stat, p_value, mean_return, std_return, n_trades,
                             sharpe, cum_return, win_rate, trade_log.
    """
    params = {**_default_params(), **(params_override or {})}
    override_mode = params_override is not None
    thresholds = [params["rvol_threshold"]] if override_mode else RVOL_THRESHOLDS

    effective_start = start_date or BACKTEST_START
    effective_end   = end_date or BACKTEST_END

    if not override_mode:
        print(f"Fetching 15-min bars for 4 underlyings + 8 ETFs  {BACKTEST_START} → {BACKTEST_END} ...")

    df_15m_by_underlying: dict[str, pd.DataFrame] = {}
    df_15m_by_etf:        dict[str, pd.DataFrame] = {}
    for underlying, pair in ETF_UNIVERSE.items():
        if not override_mode:
            print(f"  Loading {underlying} ...", flush=True)
        df_15m_by_underlying[underlying] = _load(underlying)
        for sym in (pair["bull"], pair["bear"]):
            if sym not in df_15m_by_etf:
                if not override_mode:
                    print(f"  Loading {sym} ...", flush=True)
                df_15m_by_etf[sym] = _load(sym)

    if not override_mode:
        print(f"  Loading QQQ 1d bars for overnight SMA ...", flush=True)
    df_1d_qqq = _load(UNDERLYING, interval="1d")

    all_trading_dates = sorted(df_15m_by_underlying[UNDERLYING]["date"].unique())
    trading_dates = [d for d in all_trading_dates
                     if effective_start <= d <= effective_end]
    n_days = len(trading_dates)

    if not override_mode:
        print(f"\n{n_days} trading days. Pre-computing RVOL for all underlyings ...")

    rvol_by_underlying: dict[str, dict[dt.date, float]] = {}
    for u in ALL_UNDERLYINGS:
        rvol_by_underlying[u] = _build_rvol_series(df_15m_by_underlying[u])

    sma_direction = _build_sma_series(df_1d_qqq)
    if not override_mode:
        print("Running sweep ...\n")

    bm_return = None
    if not override_mode:
        try:
            df_bm = get_bars(BULL_SYMBOL, BACKTEST_START, BACKTEST_END + dt.timedelta(days=1), interval="1d")
            bm_return = float(df_bm["close"].iloc[-1]) / float(df_bm["close"].iloc[0]) - 1
        except Exception:
            pass

    hdr = f"{'RVOL':>5}  {'Trades':>7}  {'% days':>6}  {'WinRate':>8}  {'PF':>5}  {'Sharpe':>7}  {'Cumul':>8}"

    # --- Intraday-only sweep ---
    if not override_mode:
        print("INTRADAY ONLY (force-flat at session end)")
        print(hdr)
        print("-" * len(hdr))

    best_thresh, best_sharpe = None, -99.0
    all_results: dict = {}
    for thresh in thresholds:
        intra_ret, ext_ret, trades = _run(thresh, trading_dates, rvol_by_underlying,
                                           df_15m_by_underlying, df_15m_by_etf, params)
        m = _metrics(intra_ret, trades, n_days)
        all_results[thresh] = (m, trades, intra_ret, ext_ret)
        sh = m["sharpe"] if m["sharpe"] is not None else -99.0
        if not override_mode:
            sharpe_s = f"{m['sharpe']:>7.2f}" if m["sharpe"] is not None else "    N/A"
            print(f"{thresh:>5.1f}x  {m['n']:>7}  {m['pct_days']:>6.0%}  "
                  f"{m['win_rate']:>8.1%}  {m['pf']:>5.2f}  {sharpe_s}  {m['cum']:>+8.2%}")
        if sh > best_sharpe:
            best_sharpe, best_thresh = sh, thresh

    # --- Intraday + overnight extension sweep ---
    extend_profit_min = params["extend_profit_min"]
    if not override_mode:
        print(f"\nINTRADAY + OVERNIGHT EXTENSION (extend when profitable >= {extend_profit_min:.1%} at 2:30pm)")
        print(hdr)
        print("-" * len(hdr))

    best_ext_thresh, best_ext_sharpe = None, -99.0
    all_ext_results: dict = {}
    for thresh in thresholds:
        intra_ret = all_results[thresh][2]
        ext_ret   = all_results[thresh][3]
        trades    = all_results[thresh][1]
        combined  = [a + b for a, b in zip(intra_ret, ext_ret)]
        n_ext     = sum(1 for t in trades if t.get("extended"))
        m = _metrics(combined, trades, n_days)
        all_ext_results[thresh] = (m, trades, combined)
        sh = m["sharpe"] if m["sharpe"] is not None else -99.0
        if not override_mode:
            sharpe_s = f"{m['sharpe']:>7.2f}" if m["sharpe"] is not None else "    N/A"
            print(f"{thresh:>5.1f}x  {m['n']:>7}  {m['pct_days']:>6.0%}  "
                  f"{m['win_rate']:>8.1%}  {m['pf']:>5.2f}  {sharpe_s}  {m['cum']:>+8.2%}  "
                  f"({n_ext} extended overnight)")
        if sh > best_ext_sharpe:
            best_ext_sharpe, best_ext_thresh = sh, thresh

    # --- Macro overnight overlay ---
    overnight_ret, overnight_trades = _run_overnight(
        trading_dates,
        df_15m_by_etf[BULL_SYMBOL],
        df_15m_by_etf[BEAR_SYMBOL],
        sma_direction,
        params,
    )
    om = _metrics(overnight_ret, overnight_trades, n_days)
    if not override_mode:
        sharpe_s = f"{om['sharpe']:>7.2f}" if om["sharpe"] is not None else "    N/A"
        print(f"\nMACRO OVERNIGHT only (before NFP/FOMC/CPI)")
        print(hdr)
        print("-" * len(hdr))
        print(f"{'N/A':>5}   {om['n']:>7}  {om['pct_days']:>6.0%}  "
              f"{om['win_rate']:>8.1%}  {om['pf']:>5.2f}  {sharpe_s}  {om['cum']:>+8.2%}")

    # --- Best combined ---
    if best_ext_thresh is not None and not override_mode:
        _, _, combined_intra_ext = all_ext_results[best_ext_thresh]
        combined_all = [a + b for a, b in zip(combined_intra_ext, overnight_ret)]
        all_trades   = all_results[best_ext_thresh][1] + overnight_trades
        cm = _metrics(combined_all, all_trades, n_days)
        sharpe_s = f"{cm['sharpe']:>7.2f}" if cm["sharpe"] is not None else "    N/A"
        print(f"\nBEST COMBINED ({best_ext_thresh}x intraday + extension + macro overnight)")
        print(hdr)
        print("-" * len(hdr))
        print(f"{best_ext_thresh:>5.1f}x  {cm['n']:>7}  {cm['pct_days']:>6.0%}  "
              f"{cm['win_rate']:>8.1%}  {cm['pf']:>5.2f}  {sharpe_s}  {cm['cum']:>+8.2%}")

    if not override_mode:
        if bm_return is not None:
            print(f"\n{BULL_SYMBOL} buy-and-hold: {bm_return:+.2%}")

        if best_thresh is not None and all_results[best_thresh][1]:
            trades = all_results[best_thresh][1]
            print(f"\nBest intraday threshold: RVOL >= {best_thresh}x  (by Sharpe)")
            print("Top 5 intraday trades:")
            for t in sorted(trades, key=lambda x: x["net"], reverse=True)[:5]:
                print(f"  {t['date']}  {t['direction']:4}  {t['underlying']:4} → {t['etf']:4}  "
                      f"RVOL={t['rvol']:.1f}x  net={t['net']:+.2%}  "
                      f"{'EXTENDED' if t.get('extended') else t['exit_reason']}")

        if overnight_trades:
            print("\nTop 5 macro overnight trades:")
            for t in sorted(overnight_trades, key=lambda x: x["net"], reverse=True)[:5]:
                print(f"  {t['date']}→{t['next_date']}  {t['direction']:4}  {t['etf']:4}  net={t['net']:+.2%}")

        # Statistical significance tests on the best configurations
        if best_thresh is not None:
            intra_ret = all_results[best_thresh][2]
            trades    = all_results[best_thresh][1]
            _stat_tests(intra_ret, trades, f"INTRADAY ONLY, RVOL >= {best_thresh}x")

        if best_ext_thresh is not None:
            _, _, combined_ext = all_ext_results[best_ext_thresh]
            trades_ext = all_results[best_ext_thresh][1]
            _stat_tests(combined_ext, trades_ext,
                        f"INTRADAY + OVERNIGHT EXTENSION, RVOL >= {best_ext_thresh}x")

    # --- Return metrics dict ---
    result_thresh = best_thresh or thresholds[0]
    result_trades = all_results[result_thresh][1]
    result_ret    = all_results[result_thresh][2]
    trade_returns = [t["net"] for t in result_trades]
    t_stat, p_value = _t_stat_from_trades(trade_returns)
    mean_r = statistics.mean(trade_returns) if trade_returns else 0.0
    std_r  = statistics.stdev(trade_returns) if len(trade_returns) >= 2 else 0.0
    m      = _metrics(result_ret, result_trades, n_days)
    return {
        "t_stat":      t_stat,
        "p_value":     p_value,
        "mean_return": mean_r,
        "std_return":  std_r,
        "n_trades":    len(result_trades),
        "sharpe":      m["sharpe"],
        "cum_return":  m["cum"],
        "win_rate":    m["win_rate"],
        "trade_log":   result_trades,
        "rvol_threshold": result_thresh,
        "n_days":      n_days,
    }


if __name__ == "__main__":
    run_backtest()
