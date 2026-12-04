# Matchday: the tactical platform app (local, read-only)

One command, from the repository root:

```
powershell -ExecutionPolicy Bypass -File app\run.ps1
```

Then open <http://127.0.0.1:8765/>. The first run exports `app/data/`, `app/data/v2/` and `app/data/v3/` (about 6 minutes); later
runs start in a few seconds. Use `-Build` to re-export and `-Port 9000` to change the port. Without PowerShell:
`python app/server.py --port 8765`.

Optional:

```
python app/screens_v3.py                              # App v3 checks + screenshots -> reports/app_screens/v3/ (headless Chromium, local only)
python src/viz/highlight_reel.py                      # the four example highlight MP4s -> reports/highlights/
powershell -ExecutionPolicy Bypass -File app\screenshots.ps1   # v2 screenshots -> reports/app_screens/
```

## App v3 "Matchday" (story first, numbers on demand)

Modes in the top bar: **HUB / PLAYERS / CLUBS / TRANSFER ROOM / RESULTS**, a global search (players and clubs, accent-insensitive)
and a **Scout view / Analyst view** switch (remembered in `localStorage`, default Scout).

- **Scout view**: plain words from `app/content/plain_language_v3.json` (= `plain_language.json` -> v2 + v3 words); every number has a
  one-line meaning; ranges read "likely between X and Y"; verdict words Proven / Not proven / Couldn't test / Early sign / Description;
  measures with split-half reliability below 0.4 are hidden (GK goals prevented is always shown, with its range and "noisy over one
  season"); transitions after a player's turnover are Analyst-only.
- **Analyst view**: the same screens with technical names, exact values, intervals, reliability, model versions and links to the v1/v2
  pages (Findings, Teams, Matches, Movers, Models, Value, player panels, At another club, Compare), all under RESULTS > For analysts.

Pages:

| page | route | what it shows |
|---|---|---|
| HUB | `#/hub` | transfer simulator (3 story beats: level travels with him / his job would change / watch out for), 3 story cards generated from data, "Most valuable to their club" (PAR v2 top 10), Transfer Room strip, Clubs strip, results teaser |
| PLAYERS | `#/player`, `#/player/{id}/{tab}` | tabs Overview (game card, departure tool, risk vs reward, attacks he ends, shooting; transitions in Analyst view), Highlights, At another club, Compare, Details (positions v2.1 panels and maps) |
| CLUBS | `#/clubs`, `#/club/{id}` | club band, managers, style tags, "<Club> in one sentence", most-used XI board, "If <MVP> left", where to strengthen (+ diamonds outside the big six), rest defence (descriptive, moderate reliability) |
| TRANSFER ROOM | `#/transfer` | diamonds as flip cards (front: Scout; back: Analyst numbers), filters and sort, the retro-check banner |
| RESULTS | `#/results` | every finding: plain sentence + verdict word + why it matters, expandable to the analyst numbers and registration/settings hash; waiting on fresh data; links for analysts |

Design system: `app/web/css/tokens.css` (4 surfaces + lines, text and muted checked >= 4.5:1 on every surface, gold = ratings,
blue = good/interactive, orange = risk; never red vs green), local fonts only (Bahnschrift / Arial Narrow; Segoe UI). Club colours
(`app/content/clubs.json`) appear only as chips and bands; there are no crests, logos or photos. The PhotoSlot shows initials on kit
colours and would show `app/web/img/players/<player_id>.jpg` only if that file existed (none are shipped). Motion (card flip,
count-up, replay animation) is off under `prefers-reduced-motion`.

How the words are made: `app/v3.py` generates every story beat and sentence from frozen outputs with the rules in
`config/app_v3.json`, and returns the analyst numbers next to each sentence; `tests/test_app_v3.py` re-derives the words from those
numbers. `app/build_data_v3.py` copies the two extra inputs (the PAR pipeline's 2025-26 M0 forecasts and the PAR v2 replacement
levels) to `app/data/v3/` with sha256 hashes and writes `plain_language_v3.json`; its `snapshot` / `check` stages confirm that
nothing earlier changed. One finding sentence was corrected in v3 (transitions_team_vs_player: v2's sentence contradicted its own
variance shares; v3 generates it from them); `plain_language_v2.json` itself is unchanged.

v3 API (GET, JSON): `/v3/meta`, `/v3/search?q=`, `/v3/hub`, `/v3/sim-options`, `/v3/simulate?player=&club=`,
`/v3/departure?player=&season=&team_id=&replacement=`, `/v3/player/{id}?season=&view=scout|analyst`, `/v3/player/{id}/details`,
`/v3/club/{id}?season=&view=`, `/v3/transfer?season=`, `/v3/results`.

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
app/build_data_v3.py   v3 export -> app/data/v3/ + app/content/plain_language_v3.json (snapshot / export / check)
app/v3.py              v3 view models: story beats and plain sentences (registered on the server)
app/screens_v3.py      v3 headless-browser checks and screenshots
app/web/               index.html, css/tokens.css + css/matchday.css (v3), css/app.css (v2, unused), js/ (router, ui.js, SVG toolkit, pages)
app/run.ps1            start script;  app/screenshots.ps1  headless screenshots
src/highlights.py      highlight selection (shared by the API and the MP4 renderer)
src/viz/highlight_reel.py  1080p MP4 highlight reels
tests/test_app.py, tests/test_app_v2.py, tests/test_app_v3.py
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
