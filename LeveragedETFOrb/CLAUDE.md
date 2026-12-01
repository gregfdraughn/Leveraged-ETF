Keep this project as simple as possible -- the goal is to understand how each layer works,
not to be production-ready. When in doubt, do less.

## Architecture in one sentence per layer

- `src/data/market_data.py` -- unified bar fetcher (yfinance vs Alpaca, auto-routed by date)
- `src/data/economic_calendar.py` -- hardcoded NFP/FOMC/CPI dates for 2026
- `src/strategy/tqqq_orb.py` -- signal logic only: RVOL + ORB + VWAP → "bull", "bear", or None
- `src/trading/signal_and_entry.py` -- hourly entry runner (10:30am-1:30pm CT)
- `src/trading/stop_management.py` -- 15-min trailing stop ratcheter
- `src/trading/force_flat.py` -- 3:30pm CT close-all
- `src/trading/eod_summary.py` -- 4:00pm CT P&L notification
- `src/trading/executor.py` -- order placement, fill reconciliation, trade logging
- `src/risk/risk_manager.py` -- halt state, daily loss, trailing stop state (JSON files)
- `src/notifications/notifier.py` -- ntfy.sh push notifications

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool.
Key routing rules:
- Architecture → /plan-eng-review
- Bugs/errors → /investigate
- Code review → /review
