# Matchday: player value and system fit in the Premier League

Matchday is an independent football analytics app covering the Premier League from 2024-25 to 2026-27 (rounds 1 to 10). For every
player it estimates how many league points he is worth to his club compared with a fringe player of his position, and gives an
overall rating (OVR) built from the key measures for that position. It also describes how every team plays and shows what a move
would change, through a transfer simulator, a hidden-gems list and a value-for-money list. The models are pre-registered and each
test is scored once on held-out matches. The technical report (on the site at /report) explains the methods, the test results and
the limits.

Live site: <https://matchday-two-inky.vercel.app/>

## Run it locally

You need Python 3.12 and git, plus the local data folders (see the next section).

```
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File app\run.ps1      # or: python app/server.py --port 8765
```

Then open <http://127.0.0.1:8765/>. The app binds to 127.0.0.1 only and makes no external requests.

- Tests: `python -m pytest -q tests`
- Static copy of the site (the version that is deployed): `python src/export_static.py`, then `python src/serve_static.py` and open
  <http://127.0.0.1:8790/>
- Full developer notes (data-use rules, rebuilding the report, where each output comes from): [docs/project_notes.md](docs/project_notes.md)

## Data files are not included

The `data/` and `app/data/` folders are git-ignored and are not in this repository. The match event data come from WhoScored (Opta)
and are not ours to redistribute: the public site shows derived outputs only, with the source credits below, and leaves out the raw
event data (match replays and event-level highlight clips are in the local version only). The estimated transfer values and wages are third-party estimates that were entered by hand. The
repository therefore holds the code, the registered configurations and their hashes, the tests and the documentation, but no data
files. Without the data folders the app and most tests cannot run.

## Sources

- Match event data: WhoScored (Opta)
- Estimated transfer values: FootballTransfers
- Estimated wages: Salary Sport

Independent analysis, not affiliated with or endorsed by any club, league or data provider.

## License

The code in this repository is licensed under the [GNU Affero General Public License, version 3](LICENSE) (AGPL-3.0).

The license covers the code only. The match event data (WhoScored/Opta) and the third-party estimates of transfer values
(FootballTransfers) and wages (Salary Sport) are not included in this repository and are not licensed by it; they stay under their
owners' terms. No third-party code or fonts are bundled here: the packages in `requirements.txt` are installed separately and keep
their own licenses.

## Author

Ashwin Ramaseshan:
[LinkedIn](https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/) ·
[Sports analytics site](https://sports-analytics-site-wine.vercel.app/) ·
[ashwin.ramases@gmail.com](mailto:ashwin.ramases@gmail.com)
