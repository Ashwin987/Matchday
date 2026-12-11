# tactical-platform: project notes

(Moved from the repository README; the public overview is [README.md](../README.md).)

Parse one WhoScored match into a clean events table and check it against the page totals.

Current scope: a single test match only —
<https://www.whoscored.com/matches/1983850/live/england-premier-league-2026-27-manchester-united-aston-villa>
(Man Utd 4-4 Aston Villa).

## Data-use rules

- The project owner holds written research permission from the data owner. The public site publishes derived outputs only, with the
  source credits (match event data: WhoScored (Opta); estimated values: FootballTransfers; estimated wages: Salary Sport); the raw
  event data are not redistributed.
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

## How to run

Everything runs locally on Windows (PowerShell) or any shell with Python. Nothing here downloads data, and the app makes no external
requests.

### Requirements

- Python 3.12 (tested with 3.12.3) and git.
- `pip install -r requirements.txt` (versions used by the final audit are noted in the file). The browser checks also need
  `python -m playwright install chromium` (optional).
- The local data folders `data/` and `app/data/`. They are git-ignored, so a fresh clone has no data: copy them from the project
  owner's machine (see "Where the data come from" below). Nothing in this section fetches them.

### Start the app

```
powershell -ExecutionPolicy Bypass -File app\run.ps1      # prints "Serving commit: <hash> ..." then serves the app
```

Open <http://127.0.0.1:8765/>. The app binds to 127.0.0.1 only. The first run exports `app/data/`, `app/data/v2/` and `app/data/v3/`
from `data/` (about 6 minutes); later runs start in a few seconds. Options: `-Port 9000`, `-Build` (re-export). Without PowerShell:
`python app/server.py --port 8765`. Check the commit being served at <http://127.0.0.1:8765/api/version>.

### Rerun the tests

```
python -m pytest -q tests                    # whole suite, about 20 minutes
python -m pytest -q tests/test_app_v34.py    # one file
```

The tests read the saved outputs and check the registered hashes; none re-scores a pre-registered test (test-season stages refuse to
run twice). `tests/test_app_v34.py::test_browser_final_checks` reads the result of the browser pass, so run
`python app/screens_final.py` first (headless Chromium on 127.0.0.1:8770; screenshots to `reports/app_screens/final/`).

### Rebuild the technical report

```
python src/report/build_report.py            # add --no-pdf to skip the PDF
```

Writes `reports/technical_report/technical_report.html` and `.pdf` (served at `/report` and `/technical_report.pdf`),
`docs/technical_report.md` and `reports/technical_report/provenance.json`. Every number is read from a saved output; the report
shows the commit it was built from, so rebuild it after the last commit.

### Where the data come from

| Data | Where it comes from | Local path |
|---|---|---|
| Match events, lineups, formations (2024-25, 2025-26: 380 matches each; 2026-27: rounds 1-10, 100 matches) | WhoScored match-centre pages saved by hand by the project owner under the data-use rules above | `data/raw/manual/<season>/` |
| Clean event tables | `python src/parse.py` / `src/batch.py` from the saved pages; version record in `data_version.txt` | `data/clean/` |
| Model outputs (xG, xPass, possession value, style, roles, positions, PAR, club value, system fit) | the stage commands in each `src/` module's docstring; pre-registrations and settings hashes in `config/` | `data/<model>/` |
| Estimated transfer values | FootballTransfers "Estimated Transfer Value", entered by hand on 2026-12-07 (not fetched by code) | `data/market/market_values.csv` |
| Estimated wages | Salary Sport (gross weekly), entered by hand on 2026-12-07 (not fetched by code) | `data/market/market_values.csv` |
| App data | `app/build_data.py`, `app/build_data_v2.py`, `app/build_data_v3.py export`, `src/bargains.py` | `app/data/` |

No API keys, passwords or tokens are needed for any of the above. No player photos, crests or logos are used. Data terms:
Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date 2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.
