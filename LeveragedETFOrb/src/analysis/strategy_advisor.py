"""
Biweekly strategy advisor — runs on GitHub Actions on the 1st and 15th of each month.

Primary metric: t-statistic on trade returns vs 0 (one-sided, H1: mean > 0).
p < 0.01 (t > 2.33) is the significance target. Until that threshold is reached,
every decision is evaluated by Δt-statistic, not Sharpe.

Phases:
  1. Significance report — current t, p, gap, fastest path
  2. Signal quality analysis — RVOL bucket, sector, time-of-day breakdowns
  3. Exit quality analysis — stop-out patterns, left-tail trades
  4. Walk-forward validation — in-sample / OOS Δt gate
  5. Reversion guard — auto-revert if live t worsened after last change
  6. Report + persist — markdown report, changelog.json, ntfy notification
"""
import datetime as dt
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from src.notifications import notifier
from tests.orb.orb_backtest import run_backtest, BACKTEST_START

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT    = Path(__file__).resolve().parent.parent.parent
_PARAMS_PATH  = _REPO_ROOT / "src" / "strategy" / "params.json"
_EVOL_DIR     = _REPO_ROOT / "data" / "strategy_evolution"
_CHANGELOG    = _EVOL_DIR / "changelog.json"

# ---------------------------------------------------------------------------
# Anti-overfitting constants
# ---------------------------------------------------------------------------
MIN_ANNUAL_TRADES        = 50    # reject any change dropping below this
MAX_CONSECUTIVE_SAME_PARAM = 2   # block 3rd consecutive change to same param
OOS_DAYS                 = 20    # out-of-sample window in trading days
T_SIGNIFICANCE_TARGET    = 2.33  # one-sided t for p < 0.01
REVERSION_T_WORSENING    = 0.3   # auto-revert if live t drops by this much

# Parameters the advisor is allowed to tune, with their allowed sweep ranges
TUNABLE_PARAMS: dict[str, list] = {
    "rvol_threshold":    [2.0, 2.25, 2.5, 2.75, 3.0],
    "trailing_stop_pct": [0.015, 0.02, 0.025, 0.03],
    "extend_profit_min": [0.01, 0.015, 0.02, 0.025],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_params() -> dict:
    return json.loads(_PARAMS_PATH.read_text())


def _save_params(p: dict) -> None:
    _PARAMS_PATH.write_text(json.dumps(p, indent=2))


def _load_changelog() -> list:
    if not _CHANGELOG.exists():
        return []
    return json.loads(_CHANGELOG.read_text())


def _save_changelog(log: list) -> None:
    _EVOL_DIR.mkdir(parents=True, exist_ok=True)
    _CHANGELOG.write_text(json.dumps(log, indent=2))


def _notify(msg: str) -> None:
    try:
        notifier.send_notification(msg)
    except Exception as e:
        print(f"Notification failed (non-fatal): {e}")


def _projected_t(mean: float, std: float, n: int) -> float:
    if std <= 0 or n <= 0:
        return float("nan")
    return mean / (std / math.sqrt(n))


def _projected_p(t: float) -> float:
    if math.isnan(t):
        return float("nan")
    return float(scipy_stats.t.sf(t, df=max(1, int(t**2))))  # approx large-n


# ---------------------------------------------------------------------------
# Phase 1 — Significance report
# ---------------------------------------------------------------------------

def phase1_significance(result: dict) -> dict:
    t  = result["t_stat"]
    p  = result["p_value"]
    n  = result["n_trades"]
    mu = result["mean_return"]
    sd = result["std_return"]

    gap = T_SIGNIFICANCE_TARGET - t
    n_needed = int((T_SIGNIFICANCE_TARGET * sd / mu) ** 2) + 1 if mu > 0 else float("inf")

    # Fastest path: raise mean to 0.75% and reduce std to 2.5%
    target_mean = max(mu, 0.0075)
    target_std  = min(sd, 0.025)
    t_projected = _projected_t(target_mean, target_std, n)

    print(f"\n{'='*60}")
    print("SIGNIFICANCE STATUS")
    print(f"{'='*60}")
    print(f"  t-statistic: {t:.3f}    p-value: {p:.4f}    target: p<0.01 (t>{T_SIGNIFICANCE_TARGET})")
    print(f"  Current distribution: mean={mu:+.3%}, std={sd:.3%}, n={n} trades")
    if gap > 0:
        print(f"  Gap to p<0.01: need t to increase by {gap:.2f} ({gap/t:.0%})")
        print(f"\n  Fastest path:")
        t_mean_only = _projected_t(0.0075, sd, n)
        t_std_only  = _projected_t(mu, 0.025, n)
        print(f"    Mean {mu:+.3%}→+0.75% (eliminate bottom-quartile trades by RVOL bucket) → t={t_mean_only:.2f}")
        print(f"    Std  {sd:.3%}→2.50%  (reduce stop-out variance) → t={t_std_only:.2f}")
        print(f"    Both combined → t={t_projected:.2f}")
        if isinstance(n_needed, int):
            weeks_live = max(1, (dt.date.today() - BACKTEST_START).days // 7)
            trade_rate = n / weeks_live
            weeks_needed = (n_needed - n) / trade_rate if trade_rate > 0 else float("inf")
            print(f"\n  Passive path: need {n_needed - n} more trades (~{weeks_needed/4:.0f} months at current pace)")
    else:
        print(f"  ✓ Statistical significance achieved (p<0.01)")

    return {
        "t": t, "p": p, "n": n, "mean": mu, "std": sd, "gap": gap,
        "significant": gap <= 0,
    }


# ---------------------------------------------------------------------------
# Phase 2 — Signal quality analysis
# ---------------------------------------------------------------------------

def phase2_signal_quality(trade_log: list) -> dict:
    if not trade_log:
        return {}

    print(f"\n{'='*60}")
    print("SIGNAL QUALITY ANALYSIS")
    print(f"{'='*60}")

    # A. RVOL bucket analysis
    buckets: dict[str, list] = {"2.0-2.5": [], "2.5-3.0": [], "3.0-4.0": [], "4.0+": []}
    for t in trade_log:
        rv = t.get("rvol", 0)
        if rv < 2.5:
            buckets["2.0-2.5"].append(t["net"])
        elif rv < 3.0:
            buckets["2.5-3.0"].append(t["net"])
        elif rv < 4.0:
            buckets["3.0-4.0"].append(t["net"])
        else:
            buckets["4.0+"].append(t["net"])

    print("\n  A. RVOL Buckets")
    print(f"  {'Bucket':>10}  {'n':>5}  {'WinRate':>8}  {'Mean':>9}  {'t-stat':>7}")
    bucket_findings = {}
    for bname, rets in buckets.items():
        if not rets:
            continue
        wins = sum(1 for r in rets if r > 0)
        mean = statistics.mean(rets)
        t_stat = float(scipy_stats.ttest_1samp(rets, 0.0).statistic) if len(rets) >= 3 else float("nan")
        win_rate = wins / len(rets)
        flag = " ← drag" if mean < 0 and not math.isnan(t_stat) and t_stat < 0 else ""
        print(f"  {bname:>10}  {len(rets):>5}  {win_rate:>8.1%}  {mean:>+9.3%}  {t_stat:>7.2f}{flag}")
        bucket_findings[bname] = {"n": len(rets), "mean": mean, "t_stat": t_stat, "win_rate": win_rate}

    # B. Sector attribution
    sectors: dict[str, list] = {}
    for t in trade_log:
        u = t.get("underlying", "?")
        sectors.setdefault(u, []).append(t["net"])

    print("\n  B. Sector Attribution")
    print(f"  {'Sector':>6}  {'n':>5}  {'WinRate':>8}  {'Mean':>9}  {'t-stat':>7}")
    sector_findings = {}
    for sec, rets in sorted(sectors.items()):
        wins = sum(1 for r in rets if r > 0)
        mean = statistics.mean(rets)
        t_stat = float(scipy_stats.ttest_1samp(rets, 0.0).statistic) if len(rets) >= 3 else float("nan")
        flag = " ← flag" if mean < 0 and len(rets) >= 10 else ""
        print(f"  {sec:>6}  {len(rets):>5}  {wins/len(rets):>8.1%}  {mean:>+9.3%}  {t_stat:>7.2f}{flag}")
        sector_findings[sec] = {"n": len(rets), "mean": mean, "t_stat": t_stat}

    return {"buckets": bucket_findings, "sectors": sector_findings}


# ---------------------------------------------------------------------------
# Phase 3 — Exit quality analysis
# ---------------------------------------------------------------------------

def phase3_exit_quality(trade_log: list) -> dict:
    if not trade_log:
        return {}

    print(f"\n{'='*60}")
    print("EXIT QUALITY ANALYSIS")
    print(f"{'='*60}")

    stopped = [t for t in trade_log if t.get("exit_reason") == "stop_triggered"]
    winners = [t for t in trade_log if t["net"] > 0]
    all_rets = [t["net"] for t in trade_log]
    n10_cutoff = sorted(all_rets)[max(0, int(len(all_rets) * 0.10) - 1)]
    left_tail = [t for t in trade_log if t["net"] <= n10_cutoff]

    stop_rate = len(stopped) / len(trade_log) if trade_log else 0
    print(f"\n  Stop-outs: {len(stopped)}/{len(trade_log)} ({stop_rate:.0%}) of trades stopped intraday")

    print(f"\n  Left-tail trades (bottom 10%, net ≤ {n10_cutoff:+.2%}):")
    if left_tail:
        for t in sorted(left_tail, key=lambda x: x["net"])[:5]:
            print(f"    {t['date']}  {t.get('underlying','?')} RVOL={t.get('rvol',0):.1f}x  "
                  f"net={t['net']:+.2%}  exit={t.get('exit_reason','?')}")

    extended = [t for t in trade_log if t.get("extended")]
    if extended:
        ext_rets = [t["net"] + t.get("ext_return", 0) for t in extended]
        print(f"\n  Extended overnight: {len(extended)} trades, mean total={statistics.mean(ext_rets):+.3%}")

    return {
        "stop_rate": stop_rate,
        "n_stopped": len(stopped),
        "n_left_tail": len(left_tail),
        "left_tail_mean": statistics.mean([t["net"] for t in left_tail]) if left_tail else 0.0,
    }


# ---------------------------------------------------------------------------
# Phase 4 — Walk-forward validation
# ---------------------------------------------------------------------------

def phase4_walk_forward(params: dict, baseline_full: dict) -> dict | None:
    """
    For each tunable parameter not at consecutive-change limit:
      1. Identify candidate values that might improve signal quality
      2. Run in-sample and OOS backtests
      3. Accept the best candidate if Δt > 0 in both windows
    Returns the best accepted candidate dict, or None.
    """
    changelog = _load_changelog()

    # Count consecutive changes to each param
    consecutive: dict[str, int] = {}
    for entry in reversed(changelog):
        param = entry.get("param")
        if param not in consecutive:
            consecutive[param] = 1
        elif consecutive[param] > 0:
            consecutive[param] += 1
        else:
            break

    # OOS split: last OOS_DAYS trading days
    today = dt.date.today()
    oos_start = today - dt.timedelta(days=OOS_DAYS * 1.5)  # ~calendar days

    print(f"\n{'='*60}")
    print(f"WALK-FORWARD VALIDATION  (OOS: {oos_start} → {today})")
    print(f"{'='*60}")

    baseline_in  = run_backtest(params_override={k: v for k, v in params.items()
                                                 if k in TUNABLE_PARAMS},
                                end_date=oos_start)
    baseline_oos = run_backtest(params_override={k: v for k, v in params.items()
                                                 if k in TUNABLE_PARAMS},
                                start_date=oos_start)

    print(f"\n  Baseline — in-sample: t={baseline_in['t_stat']:.3f}, p={baseline_in['p_value']:.4f}, "
          f"n={baseline_in['n_trades']}")
    print(f"  Baseline — OOS:       t={baseline_oos['t_stat']:.3f}, p={baseline_oos['p_value']:.4f}, "
          f"n={baseline_oos['n_trades']}")

    best_candidate = None
    best_delta_t   = 0.05  # minimum threshold to accept

    for param, values in TUNABLE_PARAMS.items():
        if consecutive.get(param, 0) >= MAX_CONSECUTIVE_SAME_PARAM:
            print(f"\n  Skipping {param}: {MAX_CONSECUTIVE_SAME_PARAM} consecutive changes already applied")
            continue

        current_val = params.get(param)

        for candidate_val in values:
            if candidate_val == current_val:
                continue

            override = {**{k: params.get(k) for k in TUNABLE_PARAMS}, param: candidate_val}

            cand_in  = run_backtest(params_override=override, end_date=oos_start)
            cand_oos = run_backtest(params_override=override, start_date=oos_start)

            delta_t_in  = cand_in["t_stat"]  - baseline_in["t_stat"]
            delta_t_oos = cand_oos["t_stat"] - baseline_oos["t_stat"]

            # Minimum annual trades floor
            days_in_period = (oos_start - BACKTEST_START).days
            years = days_in_period / 365
            ann_trades = cand_in["n_trades"] / years if years > 0 else 0

            accepted = (
                delta_t_in  > best_delta_t
                and delta_t_oos > 0
                and cand_in["p_value"] < baseline_in["p_value"]
                and ann_trades >= MIN_ANNUAL_TRADES
            )

            status = "✓ ACCEPTED" if accepted else "✗"
            print(f"\n  {param}={current_val}→{candidate_val}: "
                  f"Δt_in={delta_t_in:+.3f} Δt_oos={delta_t_oos:+.3f} "
                  f"ann_trades={ann_trades:.0f}  {status}")

            if accepted:
                best_delta_t = delta_t_in
                best_candidate = {
                    "param": param,
                    "old_val": current_val,
                    "new_val": candidate_val,
                    "delta_t_in": delta_t_in,
                    "delta_t_oos": delta_t_oos,
                    "t_in_before": baseline_in["t_stat"],
                    "t_in_after": cand_in["t_stat"],
                    "p_in_after": cand_in["p_value"],
                    "ann_trades": ann_trades,
                }

    return best_candidate


# ---------------------------------------------------------------------------
# Phase 5 — Reversion guard
# ---------------------------------------------------------------------------

def phase5_reversion_guard(params: dict, baseline_full: dict) -> bool:
    """
    Check if the last param change improved live t-statistic.
    If t worsened by > REVERSION_T_WORSENING, auto-revert and return True.
    """
    changelog = _load_changelog()
    if not changelog:
        return False

    last = changelog[-1]
    change_date = dt.date.fromisoformat(last["date"])
    days_since  = (dt.date.today() - change_date).days

    if days_since < 14:
        print(f"\n  Reversion guard: last change was {days_since} days ago — too soon to evaluate.")
        return False

    # Compare full-period t with the t we projected at the time of the change
    t_then     = last.get("t_before", float("nan"))
    t_now      = baseline_full["t_stat"]
    worsening  = t_then - t_now  # positive = t went down (bad)

    print(f"\n{'='*60}")
    print("REVERSION GUARD")
    print(f"{'='*60}")
    print(f"  Last change: {last['param']} {last['old']}→{last['new']} on {last['date']}")
    print(f"  t at change: {t_then:.3f}    t now: {t_now:.3f}    worsening: {worsening:+.3f}")

    if worsening > REVERSION_T_WORSENING:
        # Revert
        old_val = last["old"]
        params[last["param"]] = old_val
        params["_version"] = params.get("_version", 1) + 1
        params["_last_modified"] = dt.date.today().isoformat()
        params["_last_modified_by"] = "advisor-revert"
        _save_params(params)

        revert_entry = {
            "version": params["_version"],
            "date": dt.date.today().isoformat(),
            "param": last["param"],
            "old": last["new"],
            "new": old_val,
            "reason": f"auto-revert: t worsened by {worsening:.3f} > threshold {REVERSION_T_WORSENING}",
            "t_before": t_now,
        }
        changelog.append(revert_entry)
        _save_changelog(changelog)

        print(f"  ⚠ REVERTED {last['param']} {last['new']}→{old_val} (t worsened by {worsening:.3f})")
        return True

    print(f"  OK — no reversion needed.")
    return False


# ---------------------------------------------------------------------------
# Phase 6 — Report + persist
# ---------------------------------------------------------------------------

def phase6_report(sig: dict, quality: dict, exit_q: dict, candidate: dict | None,
                  params: dict, applied: bool) -> None:
    today_str = dt.date.today().isoformat()
    _EVOL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = _EVOL_DIR / f"{today_str}-report.md"

    lines = [f"# Strategy Advisor Report — {today_str}", ""]

    # Significance
    lines += [
        "## Significance Status",
        f"t={sig['t']:.3f}, p={sig['p']:.4f} → TARGET: p<0.01 (t>{T_SIGNIFICANCE_TARGET}) — "
        f"GAP: {sig['gap']:.3f}" if sig['gap'] > 0 else
        f"t={sig['t']:.3f}, p={sig['p']:.4f} → ✓ SIGNIFICANT",
        f"n={sig['n']} trades, mean={sig['mean']:+.3%}, std={sig['std']:.3%}",
        "",
    ]

    # RVOL buckets
    if quality.get("buckets"):
        lines += ["## RVOL Bucket Analysis", ""]
        lines += [f"| Bucket | n | Win Rate | Mean | t-stat |", "|---|---|---|---|---|"]
        for bname, b in quality["buckets"].items():
            t_s = f"{b['t_stat']:.2f}" if not math.isnan(b['t_stat']) else "N/A"
            lines.append(f"| {bname} | {b['n']} | {b['win_rate']:.1%} | {b['mean']:+.3%} | {t_s} |")
        lines.append("")

    # Exit quality
    if exit_q:
        lines += [
            "## Exit Quality",
            f"Stop-outs: {exit_q['n_stopped']} ({exit_q['stop_rate']:.0%} of trades)",
            f"Left-tail trades (bottom 10%): {exit_q['n_left_tail']}, "
            f"mean={exit_q['left_tail_mean']:+.3%}",
            "",
        ]

    # Walk-forward result
    if candidate and applied:
        lines += [
            "## Walk-Forward Result — Change Applied",
            f"Parameter: `{candidate['param']}` {candidate['old_val']} → {candidate['new_val']}",
            f"In-sample Δt = {candidate['delta_t_in']:+.3f} "
            f"({candidate['t_in_before']:.3f} → {candidate['t_in_after']:.3f})",
            f"OOS Δt = {candidate['delta_t_oos']:+.3f}",
            f"Projected p after change = {candidate['p_in_after']:.4f}",
            "",
        ]
    elif candidate:
        lines += [
            "## Walk-Forward Result — No Change Applied",
            f"Best candidate: `{candidate['param']}` {candidate['old_val']} → {candidate['new_val']} "
            f"(Δt_in={candidate['delta_t_in']:+.3f}) — not applied (reversion guard triggered)",
            "",
        ]
    else:
        lines += ["## Walk-Forward Result", "No candidate passed OOS Δt gate this cycle.", ""]

    # Strategy nature
    version = params.get("_version", 1)
    lines += [
        "## Strategy Nature",
        f"params.json version: {version}",
        f"rvol_threshold: {params.get('rvol_threshold')}",
        f"trailing_stop_pct: {params.get('trailing_stop_pct')}",
        f"extend_profit_min: {params.get('extend_profit_min')}",
        "",
    ]

    report_path.write_text("\n".join(lines))
    print(f"\nReport written to {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    params = _load_params()

    print("Loading full backtest ...")
    baseline = run_backtest()

    sig     = phase1_significance(baseline)
    quality = phase2_signal_quality(baseline["trade_log"])
    exit_q  = phase3_exit_quality(baseline["trade_log"])

    reverted = phase5_reversion_guard(params, baseline)

    # Reload params after potential reversion
    params = _load_params()

    candidate = None
    applied   = False

    if not sig["significant"] and not reverted:
        candidate = phase4_walk_forward(params, baseline)

        if candidate:
            # Apply the change
            params[candidate["param"]] = candidate["new_val"]
            params["_version"] = params.get("_version", 1) + 1
            params["_last_modified"] = dt.date.today().isoformat()
            params["_last_modified_by"] = "advisor"
            _save_params(params)

            changelog = _load_changelog()
            changelog.append({
                "version":   params["_version"],
                "date":      dt.date.today().isoformat(),
                "param":     candidate["param"],
                "old":       candidate["old_val"],
                "new":       candidate["new_val"],
                "reason":    f"RVOL/exit analysis: Δt_in={candidate['delta_t_in']:+.3f}, "
                             f"Δt_oos={candidate['delta_t_oos']:+.3f}",
                "t_before":  baseline["t_stat"],
                "t_projected": candidate["t_in_after"],
                "p_before":  baseline["p_value"],
            })
            _save_changelog(changelog)
            applied = True

            msg = (
                f"Advisor v{params['_version']}: "
                f"{candidate['param']} {candidate['old_val']}→{candidate['new_val']} | "
                f"t: {baseline['t_stat']:.2f}→{candidate['t_in_after']:.2f} | "
                f"p: {baseline['p_value']:.3f}→{candidate['p_in_after']:.3f} | "
                f"need t>{T_SIGNIFICANCE_TARGET} for p<0.01"
            )
        else:
            msg = (
                f"Advisor v{params.get('_version',1)}: no change this cycle | "
                f"t={baseline['t_stat']:.2f} p={baseline['p_value']:.3f} | "
                f"target t>{T_SIGNIFICANCE_TARGET}"
            )
    elif sig["significant"]:
        msg = (
            f"Advisor: significance achieved! "
            f"t={baseline['t_stat']:.2f} p={baseline['p_value']:.4f} — no changes needed"
        )
    else:
        msg = (
            f"Advisor: reverted last change | "
            f"t={baseline['t_stat']:.2f} p={baseline['p_value']:.3f}"
        )

    phase6_report(sig, quality, exit_q, candidate, params, applied)
    print(f"\n{msg}")
    _notify(msg)


if __name__ == "__main__":
    run()
