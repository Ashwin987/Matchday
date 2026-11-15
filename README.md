# tactical-platform

Parse one WhoScored match into a clean events table and check it against the page totals.

Current scope: a single test match only —
<https://www.whoscored.com/matches/1983850/live/england-premier-league-2026-27-manchester-united-aston-villa>
(Man Utd 4-4 Aston Villa).

## Data-use rules

- The project owner holds written research permission from the data owner. Collection is for private research only.
- Check `robots.txt` and record what it says before fetching anything.
- One match per task. One request at a time, at least 5 seconds between requests, with a descriptive User-Agent.
- Every response is cached to `data/raw/`. A cached page is never downloaded again.
- On a 403, 429, captcha or login wall: stop and report. Do not rotate IPs or user agents, use proxies, solve captchas, or otherwise work around a block.
- `data/` is gitignored. Raw data is never committed.
- No API keys are printed, logged or saved.

## Layout

```
src/collect.py        fetch + cache (data/raw/)
src/parse.py          raw page -> data/clean/events.parquet, lineups.parquet
tests/check_totals.py parsed team totals vs page totals
src/plot_checks.py    corners, goal kicks, shots on a 105x68 pitch -> data/checks/
```

## Usage

```
pip install -r requirements.txt
python src/collect.py
python src/parse.py
python tests/check_totals.py
python src/plot_checks.py
```

## Coordinates

WhoScored gives x/y as 0-100 percentages, with each team attacking left to right. `parse.py` converts them to metres on a 105 x 68 pitch (`x * 1.05`, `y * 0.68`), keeping each team's own attacking direction (left to right). See `parse.py` for the period-direction handling.
