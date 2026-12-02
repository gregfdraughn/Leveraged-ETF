import csv
import datetime as dt
import html
import math
import statistics
from pathlib import Path
from zoneinfo import ZoneInfo

from src.bar_config import BAR_CONFIG
from src.config import get_alpaca_trading_client
from src.data.market_data import get_bars
from src.risk import risk_manager as rm
from src.strategy import tqqq_orb
from src.trading import executor

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "public"
TRADE_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "orders" / "trade_log.csv"

STRATEGY_COLOR = "#0a3d62"   # dark navy -- distinct from TQQQ's brand
BENCHMARK_COLOR = "#e55039"  # warm red for buy-and-hold benchmark

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="900">
<title>TQQQ/SQQQ ORB Bot</title>
<style>
  :root {{
    --ink: #0f2e24; --paper: #f2f7fa; --panel: #fff; --rule: #cddbe3; --muted: #4b5e66;
    --accent: #0a3d62; --soft: #dcecf9; --neg: #b3261e;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color-scheme: light;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--paper); color: var(--ink); padding: 24px 20px; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 4px; }}
  .updated {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 24px; }}
  .halted-banner {{
    background: #fde8e6; border: 1px solid var(--neg); color: var(--neg);
    padding: 12px 16px; border-radius: 4px; margin-bottom: 24px; font-weight: 600;
  }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-bottom: 28px; }}
  .stat {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 4px; padding: 14px 18px; }}
  .stat .label {{ color: var(--muted); font-size: .75rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; }}
  .stat .value {{ font-size: 1.7rem; margin-top: 4px; font-weight: 500; }}
  .positive {{ color: #006747; }}
  .negative {{ color: var(--neg); }}
  .card {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 4px; padding: 18px; margin-bottom: 24px; }}
  .card h2 {{ font-size: 1.1rem; margin: 0 0 12px; }}
  .legend {{ display: flex; gap: 20px; font-size: 0.82rem; margin-top: 8px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ display: inline-block; width: 14px; height: 3px; border-radius: 2px; }}
  .axis-label {{ fill: var(--muted); font-size: 11px; font-family: inherit; }}
  .grid-line {{ stroke: var(--rule); stroke-width: 1; }}
  .table-wrap {{ max-height: 380px; overflow: auto; border: 1px solid var(--rule); border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
  th {{ position: sticky; top: 0; background: var(--soft); font-size: .72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .side-buy {{ color: #006747; font-weight: 600; }}
  .side-sell {{ color: var(--neg); font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  .status-ok {{ color: #006747; font-weight: 600; }}
  .status-bad {{ color: var(--neg); font-weight: 600; }}
</style>
</head>
<body>
  <h1>TQQQ / SQQQ ORB Bot</h1>
  <p class="updated">Last updated: {updated_at} UTC &mdash; refreshes every 15 min</p>
  {halted_banner}
  <div class="stats">
    <div class="stat"><div class="label">Equity</div><div class="value">${equity:,.2f}</div></div>
    <div class="stat"><div class="label">Today&rsquo;s P&amp;L</div><div class="value {pnl_class}">{daily_pnl_pct:+.2%}</div></div>
    <div class="stat"><div class="label">Total P&amp;L</div><div class="value {total_pnl_class}">{total_pnl_display}</div></div>
    <div class="stat"><div class="label">Drawdown</div><div class="value">{drawdown_pct:.2%}</div></div>
    <div class="stat"><div class="label">Sharpe</div><div class="value">{sharpe_display}</div></div>
    <div class="stat"><div class="label">Position</div><div class="value">{position_display}</div></div>
  </div>
  <div class="card">
    <h2>Equity vs. TQQQ Buy &amp; Hold</h2>
    {equity_svg}
  </div>
  {scan_metrics_card}
  <div class="card">
    <h2>Recent Activity ({trade_count} entries)</h2>
    <div class="table-wrap">
    <table>
      <thead><tr><th>Date &amp; Time (UTC)</th><th>Symbol</th><th>Side</th><th class="num">Qty</th><th class="num">Price</th><th>Status</th></tr></thead>
      <tbody>{trade_rows}</tbody>
    </table>
    </div>
  </div>
  <footer style="color:var(--muted);font-size:0.8rem;margin-top:16px;">
    Paper trading via Alpaca. Not investment advice.
  </footer>
</body>
</html>
"""


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + step * i for i in range(count)]


def build_chart_svg(dates, equity_values, benchmark_values=None, width=760, height=220) -> str:
    if len(equity_values) < 2:
        return "<p class='muted'>Not enough history yet.</p>"
    ml, mr, mt, mb = 65, 15, 15, 30
    pw, ph = width - ml - mr, height - mt - mb
    n = len(equity_values)
    all_v = list(equity_values) + (list(benchmark_values) if benchmark_values else [])
    lo, hi = min(all_v), max(all_v)
    span = (hi - lo) or 1.0

    def xy(i, v):
        return ml + (i / (n - 1)) * pw, mt + ph - ((v - lo) / span) * ph

    def path(vals):
        pts = [xy(i, v) for i, v in enumerate(vals)]
        return "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    y_ticks = _nice_ticks(lo, hi, 5)
    y_svg = "".join(
        f'<line x1="{ml}" y1="{xy(0,v)[1]:.1f}" x2="{width-mr}" y2="{xy(0,v)[1]:.1f}" class="grid-line"/>'
        f'<text x="{ml-6}" y="{xy(0,v)[1]+4:.1f}" text-anchor="end" class="axis-label">${v:,.0f}</text>'
        for v in y_ticks
    )
    x_svg = ""
    for k in range(min(5, n)):
        i = round(k * (n - 1) / (min(5, n) - 1)) if min(5, n) > 1 else 0
        x, _ = xy(i, equity_values[i])
        label = dates[i].strftime("%b %d") if dates else str(i)
        x_svg += f'<text x="{x:.1f}" y="{height-8}" text-anchor="middle" class="axis-label">{label}</text>'

    bm_path = (
        f'<path d="{path(benchmark_values)}" fill="none" stroke="{BENCHMARK_COLOR}" stroke-width="2" stroke-dasharray="5,4"/>'
        if benchmark_values else ""
    )
    svg = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">'
        + y_svg + x_svg + bm_path
        + f'<path d="{path(equity_values)}" fill="none" stroke="{STRATEGY_COLOR}" stroke-width="2"/>'
        + "</svg>"
    )
    legend = (
        f'<div class="legend"><span><span class="swatch" style="background:{STRATEGY_COLOR}"></span>Strategy</span>'
        + (f'<span><span class="swatch" style="background:{BENCHMARK_COLOR}"></span>TQQQ Buy &amp; Hold</span>' if benchmark_values else "")
        + "</div>"
    )
    return svg + legend


def compute_sharpe(equity_values) -> float | None:
    vals = [e for e in equity_values if e]
    if len(vals) < 2:
        return None
    returns = [math.log(vals[i] / vals[i - 1]) for i in range(1, len(vals)) if vals[i - 1] > 0]
    if len(returns) < 2:
        return None
    std = statistics.stdev(returns)
    return (statistics.mean(returns) / std) * math.sqrt(BAR_CONFIG["1d"]["bars_per_year"]) if std else None


def build_benchmark_series(symbol: str, dates) -> list[float] | None:
    if len(dates) < 2:
        return None
    try:
        df = get_bars(symbol, dates[0], dates[-1] + dt.timedelta(days=1), interval="1d")
    except Exception as e:
        print(f"Benchmark fetch failed: {e}")
        return None
    closes = {row.timestamp.date(): row.close for row in df.itertuples()}  # type: ignore[reportAttributeAccessIssue]
    last = None
    aligned = []
    for d in dates:
        if d in closes:
            last = closes[d]
        aligned.append(last)
    if aligned[0] is None:
        first = next((c for c in aligned if c is not None), None)
        if first is None:
            return None
        aligned = [c if c is not None else first for c in aligned]
    base = aligned[0]
    return [c / base for c in aligned]


def build_scan_metrics_html(scan_data: dict) -> str:
    scans = scan_data.get("scans", [])
    underlyings = list(tqqq_orb.ETF_UNIVERSE.keys())

    if not scans:
        body = '<tr><td colspan="6" class="muted">No scans run yet today.</td></tr>'
    else:
        rows = []
        for scan in reversed(scans):
            try:
                ts = dt.datetime.fromisoformat(scan["scan_time"]).astimezone(ZoneInfo("America/Chicago"))
                time_str = ts.strftime("%H:%M CT")
            except Exception:
                time_str = scan.get("scan_time", "")[:16]

            direction = scan.get("direction")
            if direction == "bull":
                sig_cell = '<td class="side-buy">Bull &#9650;</td>'
            elif direction == "bear":
                sig_cell = '<td class="side-sell">Bear &#9660;</td>'
            else:
                sig_cell = '<td class="muted">&mdash;</td>'

            sector_cells = ""
            for u in underlyings:
                rvol = scan.get("sectors", {}).get(u, {}).get("rvol")
                if rvol is None:
                    sector_cells += '<td class="num muted">&mdash;</td>'
                else:
                    cls = "positive" if rvol >= tqqq_orb.RVOL_THRESHOLD else (
                        "" if rvol >= 1.5 else "negative"
                    )
                    sector_cells += f'<td class="num {cls}">{rvol:.2f}x</td>'

            rows.append(f"<tr><td>{html.escape(time_str)}</td>{sector_cells}{sig_cell}</tr>")
        body = "\n".join(rows)

    header_cells = "".join(f'<th class="num">{html.escape(u)}</th>' for u in underlyings)
    return (
        '<div class="card">'
        f'<h2>Today\'s Scan Activity <span style="font-weight:400;font-size:.85rem;color:var(--muted)">'
        f'(threshold: {tqqq_orb.RVOL_THRESHOLD:.1f}x RVOL)</span></h2>'
        '<div class="table-wrap"><table>'
        f'<thead><tr><th>Time</th>{header_cells}<th>Signal</th></tr></thead>'
        f'<tbody>{body}</tbody>'
        '</table></div></div>'
    )


def run() -> None:
    trading_client = get_alpaca_trading_client()

    account = trading_client.get_account()
    equity = float(account.equity)  # type: ignore[reportAttributeAccessIssue]
    last_equity = float(account.last_equity)  # type: ignore[reportAttributeAccessIssue]
    daily_pnl_pct = (equity - last_equity) / last_equity if last_equity > 0 else 0.0
    _, drawdown_pct = rm.check_max_drawdown(trading_client, max_drawdown_pct=1.0)
    halted = rm.is_halted()

    tqqq_sh = executor.get_current_shares(trading_client, tqqq_orb.BULL_SYMBOL)
    sqqq_sh = executor.get_current_shares(trading_client, tqqq_orb.BEAR_SYMBOL)
    if tqqq_sh > 0:
        position_display = f"{tqqq_sh} TQQQ"
    elif sqqq_sh > 0:
        position_display = f"{sqqq_sh} SQQQ"
    else:
        position_display = "Flat"

    all_dates, all_equity = rm.get_real_equity_history(trading_client)
    today = dt.datetime.now(ZoneInfo("America/New_York")).date()
    if today.weekday() < 5 and (not all_dates or all_dates[-1] < today):
        all_dates, all_equity = all_dates + [today], all_equity + [equity]

    strategy_start = executor.find_strategy_start_date()
    if strategy_start:
        trimmed = [(d, e) for d, e in zip(all_dates, all_equity) if d >= strategy_start]
        dates = [d for d, _ in trimmed]
        equity_series = [e for _, e in trimmed]
    else:
        dates, equity_series = all_dates, all_equity

    total_pnl_pct = None
    if equity_series:
        total_pnl_pct = equity / equity_series[0] - 1

    benchmark_series = None
    if len(dates) >= 2:
        ratios = build_benchmark_series(tqqq_orb.BULL_SYMBOL, dates)
        benchmark_series = [equity_series[0] * r for r in ratios] if ratios else None

    equity_svg = build_chart_svg(dates, equity_series, benchmark_series)
    sharpe = compute_sharpe(equity_series)

    scan_data = rm.get_scan_metrics()

    if not TRADE_LOG_PATH.exists():
        trades = []
    else:
        with open(TRADE_LOG_PATH, newline="") as f:
            trades = list(reversed(list(csv.DictReader(f))))

    def fmt_ts(raw):
        try:
            return dt.datetime.fromisoformat(raw).astimezone(dt.timezone.utc).strftime("%m-%d-%Y %H:%M")
        except ValueError:
            return raw

    def trade_row(t):
        side = (t.get("side") or "").lower()
        sc = "side-buy" if side == "buy" else ("side-sell" if side == "sell" else "muted")
        raw_price = t.get("filled_avg_price") or t.get("limit_price") or ""
        price = f"${float(raw_price):,.2f}" if raw_price else "&mdash;"
        qty = t.get("qty") or ""
        qty_d = html.escape(qty) if qty and qty != "0" else "&mdash;"
        status = t.get("status", "")
        stc = "status-ok" if status == "filled" else ("status-bad" if any(x in status for x in ["breach", "halt", "triggered"]) else "")
        return (
            f"<tr><td>{html.escape(fmt_ts(t.get('timestamp', '')))}</td>"
            f"<td>{html.escape(t.get('symbol', ''))}</td>"
            f"<td class='{sc}'>{html.escape(side.capitalize()) if side else '&mdash;'}</td>"
            f"<td class='num'>{qty_d}</td><td class='num'>{price}</td>"
            f"<td class='{stc}'>{html.escape(status.replace('_', ' ').title())}</td></tr>"
        )

    html_out = PAGE_TEMPLATE.format(
        updated_at=dt.datetime.now(dt.timezone.utc).strftime("%m-%d-%Y %H:%M:%S"),
        halted_banner=(
            '<div class="halted-banner">HALTED -- max drawdown breached, awaiting manual review</div>'
            if halted else ""
        ),
        equity=equity,
        daily_pnl_pct=daily_pnl_pct,
        pnl_class="positive" if daily_pnl_pct >= 0 else "negative",
        total_pnl_display=f"{total_pnl_pct:+.2%}" if total_pnl_pct is not None else "N/A",
        total_pnl_class=("positive" if total_pnl_pct >= 0 else "negative") if total_pnl_pct is not None else "",
        drawdown_pct=drawdown_pct,
        sharpe_display=f"{sharpe:.2f}" if sharpe is not None else "N/A",
        position_display=position_display,
        equity_svg=equity_svg,
        trade_count=len(trades),
        trade_rows="\n".join(trade_row(t) for t in trades) if trades else
            '<tr><td colspan="6" class="muted">No activity logged yet.</td></tr>',
        scan_metrics_card=build_scan_metrics_html(scan_data),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "index.html").write_text(html_out, encoding="utf-8")
    print(f"Dashboard written to {OUTPUT_DIR / 'index.html'}")


if __name__ == "__main__":
    run()
