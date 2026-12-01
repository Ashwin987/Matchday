# Tactical platform app (local, read-only)

One command, from the repository root:

```
powershell -ExecutionPolicy Bypass -File app\run.ps1
```

Then open <http://127.0.0.1:8765/>. The first run exports `app/data/` and `app/data/v2/` (about 6 minutes); later runs start
in a few seconds. Use `-Build` to re-export and `-Port 9000` to change the port.

Optional:

```
python src/viz/highlight_reel.py                      # the four example highlight MP4s -> reports/highlights/
powershell -ExecutionPolicy Bypass -File app\screenshots.ps1   # headless screenshots -> reports/app_screens/
```

## Rules it follows

- **Local only.** The server binds to `127.0.0.1` (WhoScored terms: local use only). No external fonts, CDNs, analytics or
  map tiles; the front end calls only its own origin. Tests fail if a web asset contains an external URL or a request tries
  to open a non-loopback connection. Screenshots use a headless browser whose non-local traffic goes to a dead proxy.
- **Read-only.** The exports only read frozen model outputs and record the sha256 of every input (`app/data/meta.json`,
  `app/data/v2/meta.json`); the API has GET endpoints only.
- **Data stop at 2026-27 round 10.** Every exported match is checked against `roles.allowed_matches()`.
- **Players are matched by `player_id`.** Search is by name (accent-insensitive); results carry ids.
- **Scouting data** come from `src/scouting_data.py` (current data, current movers' 2026-27 rows excluded, no post-move outcome).

## Stack

FastAPI 0.115.14 + uvicorn 0.52.4 (server), pandas 2.3.3 + pyarrow 22.0.0 (data), ffmpeg (already installed) for the
highlight MP4s. The front end is plain ES-module JavaScript with hand-written SVG and no build step or runtime dependencies
(`app/web/`). Nothing was installed for the app.

## Layout

```
app/build_data.py      v1 export -> app/data/
app/build_data_v2.py   v2 export -> app/data/v2/ (possessions, map events, GK shots, PCOE 2026-27, position tables v2.1)
app/server.py          read-only JSON API + static front end (127.0.0.1); /media/highlights serves reports/highlights/
app/web/               index.html, css/app.css (palette from src/viz/style.py), js/ (router, SVG toolkit, pages)
app/run.ps1            start script;  app/screenshots.ps1  headless screenshots
src/highlights.py      highlight selection (shared by the API and the MP4 renderer)
src/viz/highlight_reel.py  1080p MP4 highlight reels
tests/test_app.py, tests/test_app_v2.py
```

## Pages

Findings · Teams (style over the season by date, manager changes, block height) · Players (position-specific: group panel
from `config/position_templates_v2_1.json` with peer percentiles, reliability and a "more" drawer; position maps; risk and
possession value; a Highlights tab) · At another club (scouting) · Compare (same group: panels side by side; cross group:
shared metrics only) · Matches (shots and shot-leading passes by default, all actions or density; possession replays) ·
Movers · Models.

## API (GET, JSON)

| endpoint | returns |
|---|---|
| `/findings` | the answer, finding cards with chart data and verdicts, tests pending on fresh data |
| `/teams`, `/teams/{id}?season=` | style ratings by match (rating ± sd, raw value), archetype, manager spells, block height |
| `/players?search=&limit=` | players by name (ids returned) |
| `/players/{id}` | per season: value per 90 (interval, action families), role, risk with percentiles, PCOE (2026-27 from stored test predictions), npxG + xA; age; turnovers; shots |
| `/players/{id}/position?season=&vs=` | position group, hybrid flag, blocks with metrics (value, percentile vs group peers, reliability, definition), shown-separately metrics, "more" drawer (incl. model-based values labelled "CV-validated, test pending"), maps |
| `/players/{id}/scouting` | the scouting card |
| `/highlights/{id}?season=&option=` | top 10 actions (value / shots / ball_wins / saves) with their full possessions, and any rendered MP4 |
| `/compare?a=&b=&season=` | two players side by side, with position panels |
| `/matches?team=&season=`, `/matches/{id}` | match list; actions with possession and phase (v1.5), timelines, possession list with labels |
| `/movers`, `/models`, `/model-cards/{name}` | mover test and v3 results; model validation and pending tests; model cards |

## Known gaps

- Highlights and replays show only the ball and on-ball actions (event data); there are no off-ball runs or tracking.
- PCOE 2026-27 comes from the stored xpass-v1 test predictions (labelled "test season"); there is no 2026-27 player-table PCOE.
- xDuel v2 and PSxG v2 values exist for the development seasons only (out-of-fold) and are not used in panels until the
  fresh-data test runs.
