# Tactical platform app (local, read-only)

One command, from the repository root:

```
powershell -ExecutionPolicy Bypass -File app\run.ps1
```

Then open <http://127.0.0.1:8765/>. The first run exports `app/data/` (about 5 minutes); later runs start in a few
seconds. Use `-Build` to re-export and `-Port 9000` to change the port.

## Rules it follows

- **Local only.** The server binds to `127.0.0.1` (WhoScored terms: local use only). There are no external fonts, CDNs,
  analytics or map tiles; the front end calls only its own origin. A test fails if any web asset contains an external
  URL or if any test request tries to open a non-loopback connection.
- **Read-only.** `app/build_data.py` only reads frozen model outputs and records the sha256 of every input in
  `app/data/meta.json`; the API has GET endpoints only.
- **Data stop at 2026-27 round 10.** The export checks every match against `roles.allowed_matches()`.
- **Players are matched by `player_id`**, never by name. Search is by name (accent-insensitive), and results carry ids.
- **Scouting data** come from `src/scouting_data.py`: current data only (2025-26 and 2026-27 rounds 1-10), with current
  movers' 2026-27 rows excluded, and no post-move outcome.

## Stack

Python standard tooling already installed: FastAPI 0.115.14 + uvicorn 0.52.4 (server), pandas 2.3.3 + pyarrow 22.0.0
(data). The front end is plain ES-module JavaScript with hand-written SVG and no build step or runtime dependencies
(`app/web/`). Nothing was installed for the app.

## Layout

```
app/build_data.py      export -> app/data/ (parquet + JSON, input hashes in meta.json)
app/server.py          read-only JSON API + static front end (127.0.0.1)
app/web/               index.html, css/app.css (palette from src/viz/style.py), js/ (router, SVG toolkit, 8 pages)
app/run.ps1            start script
tests/test_app.py      a test per endpoint, local-only and no-external-request checks, export hashes
```

## API (GET, JSON)

| endpoint | returns |
|---|---|
| `/findings` | the one-sentence answer, finding cards with chart data and verdicts, tests pending on fresh data |
| `/teams`, `/teams/{id}?season=` | teams; style ratings by match (rating ± sd, raw value), archetype, manager spells, block height |
| `/players?search=&limit=` | players by name (ids returned) |
| `/players/{id}` | per season: value per 90 with interval and by action family, role, membership, depth, risk with percentiles, PCOE, npxG + xA; age; turnovers; shots |
| `/players/{id}/scouting` | the scouting card (any player with a 900-minute unit): forecast, zone profiles, league-blend prediction, club templates, mismatch, displacement, league-mean flags |
| `/compare?a=&b=&season=` | two players side by side |
| `/matches?team=&season=`, `/matches/{id}` | match list; one match's actions (x/y, value, xG, phase), value and xG timelines, possession sequences |
| `/movers` | mover test (dumbbell, RMSE with intervals) and the v3 profile results with robustness checks |
| `/models` | each model's validation summary, hash and verdict; pending tests and their hashes; input hashes |
| `/model-cards/{name}` | a model card (Markdown text) |

## Known gaps

- Possession phases are matched to action sequences by time (65% of sequences labelled); sequences are runs of
  consecutive actions by one team, not the context layer's possessions.
- PCOE player tables cover 2024-25 and 2025-26 only.
- Screenshots and page checks were done with a headless browser whose non-local traffic was routed to a dead proxy.
