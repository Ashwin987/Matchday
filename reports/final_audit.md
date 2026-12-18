# Final audit: App v3.4 and technical report

Date: 2026-12-07 (deadline 2026-12-08). Repository: C:\UCLA\tactical-platform, branch master, local commits only (no remote).
Audited commit: 03dd798, followed by a52688d (PV card wording, after the browser pass) ("v3.4: retire v2 ratings, small-pool rule, final audit"); the report was rebuilt at a52688d (the final code commit; the report shows it) and committed in "Report rebuilt at final commit".

## Summary

| Check | Result | One line |
|---|---|---|
| L1 Retire v2 area ratings | PASS | Defending / Creation / Progression and retention removed from every user-reachable page. /players and the old compare redirect. A test and the browser pass find 0 area labels. Old code moved to app/web/js/pages/archive/. |
| L2 Small pools | PASS | Default season 2025-26 everywhere. A pool under 20 players shows values only, with "Too few <position>s with 900+ minutes this season to rank fairly (N)". OVR follows the same rule. |
| L3 Placeholders | LISTED | 4 author placeholders are visible in the app (/about, homepage footer) and 2 in the report ([URL], [DATE]); full list below. None filled in. |
| M1 Full test suite | PASS | Entire suite from a fresh process after all fixes: **654 passed, 0 failed** (23 min). An earlier run found 1 failure caused by the L1 file move; it was fixed in the test. |
| M2 Frozen files and hashes | PASS (1 explained) | Every registered rule, amendment and cross-reference hash matches. Registered outputs: 1,293 of 1,294 match; the one difference is explained (a guard file that records two separate tests). 17 recorded input snapshots predate this work and are listed. |
| M3 Pre-registration integrity | PASS | Every guard is scored at most once. No 2026-27 match after round 10 exists in the repo (100 matches, last 2026-11-08), so no code path can read one. Every amendment is labelled. |
| M4 Numbers check | PASS | 20 provenance tests pass; all 10 hand spot-checks match their source files. |
| M5 Wording audit | PASS after fixes | 0 None / null / NaN / undefined; 0 unsourced "market value". Fixed 7 wording problems (6 numbered items in M5, one covering both xG and PV). The most important: System fit v3 H-A/H-B were described as passing "on matches never seen", and xG/PV read as if v1.2 had passed. |
| M6 Security and data rights | PASS | No secrets in the tree or the git history. The app binds to 127.0.0.1 only. 0 external requests. No images tracked. Data folders git-ignored. All three data sources named. |
| M7 Report | PASS (1 note) | Rebuilt last, showing commit a52688d. 0 [CITATION NEEDED]. The PDF opens (63 pages). Every HTML table-of-contents link and every app↔report link resolves. The PDF itself has no clickable contents or bookmarks. |
| M8 Browser pass | PASS | Run on commit a52688d after restarting with run.ps1. 344 loads (43 pages × 2 widths × 2 views × direct + reload): 0 console errors, 0 external requests, 0 JSON on page paths, 170 full-page screenshots. |
| M9 Reproducibility | PASS | README "How to run" written; requirements.txt completed; fresh start via run.ps1 confirmed (run.ps1 printed "Serving commit: a52688d …"; /api/version agrees). |

### Open issues, most severe first

1. **Data rights before anything goes public.** WhoScored event data are for private research under written permission. Player-level outputs (app, report, screenshots) need the data owner's permission before publication. The Terms-of-Use sentence in the report still has [URL] and [DATE].
2. **Author placeholders still visible:**
   - [CONTACT], [TOOLS/ASSISTANCE DISCLOSURE] and [project title] on /about;
   - [DATA SOURCE & LICENCE] on /about, the homepage footer, the game cards and the README.
3. **Pending pre-registered tests.** Wait for 2026-27 round 11 onwards:
   - xG v1.2 challenger;
   - xPass v2 challenger;
   - possession value v1.1 / v1.2 on new matches;
   - PSxG v2;
   - positions v2;
   - System fit v3 confirmatory H-A … H-E and the amendment-3 tests.

   Until then, the current xG v1.2 and PV v1.2 are used on the strength of their predecessors' tests (v1 / v1.1). The wording now says so.
4. **The system_fit/test_scored.json guard differs from its first manifest** because the mover test was appended to it (two separate tests, each scored once). Explained, not a re-score. A reviewer will see it in any hash check.
5. **17 input-snapshot files were rebuilt after their snapshot was taken,** all before this session (detail in M2). None is a registered model output.
6. **The PDF report has no clickable contents or bookmarks,** and page 2 is blank. The HTML report at /report has a working contents list. Low severity.
7. **Analyst view shows some file paths and formula symbols** (e.g. `Source: data/par_v2/par_v2.json`, `upgrade_goals`). This is deliberate provenance, not a raw-key leak; Scout view shows none of it.

### Placeholders (not filled in; the author will)

| Placeholder | File:line | Where a reader sees it |
|---|---|---|
| [CONTACT] | app/web/js/pages/about.js:60 | /about |
| [TOOLS/ASSISTANCE DISCLOSURE] | app/web/js/pages/about.js:61 | /about |
| [project title] | app/web/js/pages/about.js:62 | /about |
| [DATA SOURCE & LICENCE] | app/web/js/pages/about.js:42 | /about |
| [DATA SOURCE & LICENCE] | app/web/js/pages/home.js:93 | homepage footer (/) |
| [DATA SOURCE & LICENCE] | src/card_data.py:19 | game-card footer (scouting cards in the app) |
| [DATA SOURCE & LICENCE] | src/viz/game_card.py:8 | game-card PNG images |
| [DATA SOURCE & LICENCE] | README.md (How to run, last line); app/README.md:27 | README |
| [URL], [DATE] | src/report/content3.py:58 | Technical report §3.6 / ethics paragraph (docs/technical_report.md, HTML at /report, PDF) |
| [VERSION], [DATA VERSION], [LAST UPDATED], [VALUE DATE] | app/v3.py about() defaults; app/web/js/pages/about.js:22, 63 | /about only if the version record is missing (not shown now) |
| [MATCHES], [SEASONS], [DATA LIMIT] | app/web/js/pages/about.js:35–36 | /about only if the data summary is missing (not shown now) |
| [RATE DATE] | src/bargains_config.py:43 | not shown (config template default; the rate date is set to 2026-12-01) |

The browser pass confirms that the only placeholders rendered on any page are:
- [DATA SOURCE & LICENCE] (/, /about);
- [CONTACT], [TOOLS/ASSISTANCE DISCLOSURE] and [project title] (/about).

Excluded: bracketed code names such as `[PAR_COLS]`, `[FEATURES]` and `[COUNT_COLS]` are Python list variables in src/ and are not placeholders. tests/test_app_v31.py:120 checks that [CONTACT] is still present.

---

## L. Last fixes

### L1: v2 area ratings retired

- **Server (app/v3.py, src/card_data.py):** the player card no longer carries `block::` area ratings; it shows the position measures (cards31 top 4) instead.
  - Analyst summaries drop best_area / second_area.
  - /value player rows (app/server.py) carry `attributes` (position measures) instead of `blocks`.
- **Routes (app/web/js/main.js `retired()`):**

  | Old route | Redirects to |
  |---|---|
  | /players, /players/<id>, /players/<id>/highlights | /player/<id>/<tab>?season= |
  | /compare?a=&b= | /player/<a>/compare?with=<b> |

  Redirects use history.replaceState. The PAGES entries for `players` and `compare` are removed.
- **Archived, not deleted:**
  - the old compare page moved with `git mv` to app/web/js/pages/archive/compare_v2.js (header marks it archived);
  - players.js stays in place because player.js and scouting.js import helpers from it;
  - the v2 rating columns stay in the data files (frozen outputs untouched).
- **Labels:** "Position measures (percentile among regulars of his position)".
- **Tests:** tests/test_app_v34.py asserts no area-rating labels in:
  - player payloads (5 players × 3 seasons × 2 views);
  - /v3/cards;
  - /value rows.

  The browser pass (app/screens_final.py) checks every rendered page in both views and both widths: 0 hits.

### L2: small pools

- Default season is 2025-26 on every page (test_app_v34::test_default_season).
- POOL_MIN = 20 (app/v33.py). When the same-position 900+ minute pool has fewer than 20 players:
  - percentiles are None and the bars are hidden;
  - strengths, risks and leaders are not computed;
  - the page shows "Too few <position>s with 900+ minutes this season to rank fairly (N)".

  This applies to the profile, compare, players table and the player overview card.
- **OVR rule:** OVR is hidden when its peer pool is under 20. In 2026-27, OVR is ranked against the 2025-26 pool (`ovr_peer_season` = 2025-26, e.g. 77 central midfielders), so it stays shown and says which pool it uses. The 2026-27 position measures, whose pool is 2026-27 (rounds 1–10), are values only.

### L3: placeholders

See the summary table above.

---

## M1. Full test suite

Command: `python -m pytest -q -p no:cacheprovider tests -rfE`, run once from a new process after every fix. The full log is in reports/final_audit/pytest_final.txt.

| Run | Passed | Failed | Errors | Time |
|---|---|---|---|---|
| Final (after all fixes, incl. the PV wording fix) | **654** | **0** | 0 | 1,379 s |
| Second run (after the test fix, before the PV wording fix; log pytest_run2.txt) | 654 | 0 | 0 | 754 s |
| First full run (before the test fix) | 653 | 1 | 0 | 833 s |

The 2 warnings are library warnings (joblib core count, a pandas FutureWarning in test_context_v12) and do not affect any result.

**The failure in the first run, verbatim** (log: reports/final_audit/pytest_run1.txt):

```
FAILED tests/test_app.py::test_front_end_served - AssertionError: js/pages/compare.js
E           AssertionError: js/pages/compare.js
E           assert 404 == 200
```

- **Cause:** L1 moved the old v2 compare page to app/web/js/pages/archive/compare_v2.js, and the test still requested the old path. This was not a bug in the app.
- **Test changed:** tests/test_app.py::test_front_end_served now requests `js/pages/archive/compare_v2.js`. The test only checks that front-end files are served; it does not check any frozen model output.
- **Tests added in this task:** tests/test_app_v34.py.

No other test was changed in v3.4.

---

## M2. Frozen files and model-output hashes

`python src/final_audit_hashes.py` recomputes every registered hash and writes the full table (file, expected, actual, OK) to reports/final_audit/hashes.csv. It has 49,948 rows. Summary:

| Kind | Checked | OK | Not OK |
|---|---|---|---|
| Registered rules / registrations (settings hashes, incl. settings.sha256 sidecars) | 19 | 19 | 0 |
| Registered amendments | 3 | 3 | 0 |
| Cross-references (amendment → registration, registration → frozen manifests) | 17 | 17 | 0 |
| Registered model outputs (output_hashes.json / frozen_hashes.json manifests) | 1,294 | 1,293 | 1 |
| Input snapshots (data/*/prior_file_hashes.json) | 48,615 | 48,598 | 17 |

**Registered rules, amendments and manifests:**

| File | Expected | Actual | OK |
|---|---|---|---|
| config/bargains.json [rules] | 4d204c52… | 4d204c52… | ✓ |
| config/club_value.json [rules] | 0780c4fb… | 0780c4fb… | ✓ |
| config/club_value_amendment1.json [amendment] | 5215bc7e… | 5215bc7e… | ✓ |
| config/club_value_amendment2.json [amendment] | 1a9758fc… | 1a9758fc… | ✓ |
| config/par_diamonds.json, par_diamonds_amendment1.json, par_v2_transitions.json | registered | same | ✓ |
| config/position_models_preregistration.json, position_models_v2_preregistration.json, position_relevance.json, turnover_danger.json | registered | same | ✓ |
| config/system_fit_preregistration.json [registration], [amendment_1] | registered | same | ✓ |
| config/system_fit_v2_preregistration.json [registration] | registered | same | ✓ |
| config/system_fit_v3_preregistration.json [registration], [amendment_2], [amendment_3] | registered | same | ✓ |
| data/context/style_ratings_v1, data/model/pv_v1, data/model/xpass_v2 (+ challenger_path_b), data/roles settings | registered | same | ✓ |
| data/model/pv_v1_1/frozen_hashes.json, data/model/pv_v1_2/frozen_hashes.json | manifest | same | ✓ |
| data/positions, positions_v2, positions_v2_1, scouting, system_fit, system_fit/movers, system_fit_v2, system_fit_v3, system_fit_v3_robust output_hashes.json | manifest | same | ✓ |

Full hashes for every row are in reports/final_audit/hashes.csv.

**The one registered-output difference:**

| File | Expected | Actual | OK | Explanation |
|---|---|---|---|---|
| data/system_fit/test_scored.json | bad3df2c… | 46dc7d5d… | ✗ (explained) | The manifest (data/system_fit/output_hashes.json) was written at 14:41 on 2026-11-29, right after the development test was scored. At 15:34 the mover test added its own entry to the same guard file. These are two separate pre-registered tests, each scored once. The file is identical in every snapshot taken during the v3.x sessions. |

**Input snapshots that differ** (each recorded by a later build, all before this session; none is a registered model output):

| File | Reason |
|---|---|
| app/data actions / meta / player_pv | app data re-exported by app/build_data*.py after the snapshot |
| config/system_fit_v3_preregistration.json | amendments 2 and 3 appended (both amendment hashes verify above) |
| docs/model_card_xpass.md | doc updated after the snapshot |
| reports/visuals/index.html, manifest.csv | rebuilt 2026-12-04 by src/viz/build_visuals.py (git-ignored, not frozen) |

**Before vs after this task (v3.4):** a full sha256 snapshot of the tracked and data trees was taken before any v3.4 change and again at the end.

The snapshot covers config/, data/, app/data/, app/data_archive/, app/content/, docs/ and reports/: 9,673 files before and 9,851 after.

| Change | Files | What |
|---|---|---|
| Changed in config/, data/, app/data/, app/data_archive/ | **0** | no frozen file, setting or model output changed |
| Changed elsewhere | 6 | the rebuilt report (reports/technical_report/ html, pdf, provenance.json, provenance_full.csv; docs/technical_report.md) and app/content/model_results_v32.json (gems card wording only; all 303 numbers identical) |
| New | 178 | reports/app_screens/final/ (170 screenshots + checks.json + texts.json) and reports/final_audit* |
| Removed | 0 | nothing deleted |

**Hash mismatches introduced by v3.4: none.**

---

## M3. Pre-registration integrity

**2026-27 data:**
- data/clean/matches_all.parquet holds 100 matches for 2026/2027, from 2026-08-21 to 2026-11-08 (rounds 1–10).
- data/raw/manual/2026-27 holds 100 saved pages, and every event in events_all belongs to a listed match.
- No 2026-27 match after round 10 exists in the repository, so no code path could have read one.
- Fresh-data gates (e.g. `positions_v2.py test`, the xG v1.2 and xPass v2 challengers) refuse to run until enough round-11+ matches exist. None was run.
- No pre-registered guard was run in this task. The full test suite only reads guard files.

| Model / test | Registration | Guard state | Scored | Post-round-10 data read | Amendments and labels |
|---|---|---|---|---|---|
| xG v1 | config/xg_preregistration.json (registered) | scored once (data/model/test_scored.json) | 2026-11-16 13:47 | no | none |
| xG v1.1 "second look" | xg_v1.1/test_scored.json | scored once | 2026-11-16 15:09 | no | labelled second look (not a replacement of v1's verdict) |
| xG v1.2 challenger | its own test | **not yet scored** (needs ≥ 50 round-11+ matches) | — | no | — |
| xPass v1 | data/model/xpass_v1 | scored once | 2026-11-17 | no | none |
| xPass v2 challenger | config/xpass_v2_preregistration.json | settings scored once on the development set (data/model/xpass_v2, 2026-11-20); challenger test **not yet scored** | 2026-11-20 (dev) | no ("round_11_plus_matches_present": 0) | amendment 1 and amendment 2 (2026-11-20), both labelled with original_registration kept |
| Possession value v1 | data/model/pv_v1/settings.json | scored once | 2026-11-20 | no | v1.1 and v1.2 are labelled revisions (frozen_hashes.json); their own new-match test **not yet scored** |
| Style ratings v1 | data/context/style_ratings_v1 | scored once | 2026-11-18 | no | none |
| Roles v1 | data/roles/settings.json | descriptive (no test) | — | no | — |
| System fit v1 (development test) | config/system_fit_preregistration.json | scored once (data/system_fit/test_scored.json) | 2026-11-29 | no | amendment 1 (screened features, written before any model was fitted) |
| Mover test | same registration | scored once (same guard file, separate entry) | 2026-11-29 15:34 | no | registered |
| System fit v2: IV (primary) and event study (secondary) | config/system_fit_v2_preregistration.json | scored once each (data/system_fit_v2/scored.json) | 2026-11-29 | no | none |
| System fit v3 H-A and H-B | config/system_fit_v3_preregistration.json | scored once each (data/system_fit_v3/scored.json) on a previously used sample | 2026-11-30 07:03 | no | registered; amendment 2 (H-D, H-E) and amendment 3 (H-A2, H-B2, H-C) **not yet scored** (fresh data); robustness = exploratory |
| Positions v1 | config/position_models_preregistration.json | scored once (data/positions/test_scored.json) | 2026-11-30 | no | none |
| Positions v2 | config/position_models_v2_preregistration.json | **not yet scored** (fresh-data gate) | — | no | — |
| PSxG v2 / xDuel | model card "Pending" | **not yet scored** | — | no | — |
| Turnover danger | config/turnover_danger.json | registered rules; descriptive outputs | — | no | none |
| PAR + diamonds | config/par_diamonds.json | descriptive | — | no | amendment 1 (k with an intercept, labelled; registered k still reported) |
| Club-specific value | config/club_value.json | descriptive | — | no ("nothing after round 10 is read") | amendment 1 (labelled), amendment 2 (POST-HOC, labelled) |
| Bargains | config/bargains.json | descriptive | — | no | total-cost ranking is a labelled user setting (App v3.3), outside settings_sha256; the registered fee-only figures are still shown |

**Verdicts shown in the app** (app/data/models.json and app/content/model_results_v32.json) agree with the guard files.

| Verdict | Models |
|---|---|
| Passed / SUCCESS | xG, PV, xPass, style, System fit v3 H-A and H-B (both with the previously-used-sample label) |
| Failed | System fit v1, mover test, v2 event study, M0 card |
| Not testable | System fit v2 IV |
| Exploratory | v3 robustness, roles, positions, relevance, risk, turnover danger, transitions, promising attacks, PAR, club value, gems |
| Pending | PSxG/xDuel |

---

## M4. Numbers check

**Provenance tests**, 20 passed:
- tests/test_report.py::test_every_number_matches_its_source and test_numbers_rendered_with_their_source (every number in the report is re-read from its source and listed in Appendix G);
- the v3.1 / v3.2 tests for /models (303 numbers with sources in app/content/model_results_v32.json), /about and the homepage stories.

**Hand spot-checks.** "Source" is read directly with pandas/json; "Shown" is from the rendered page text in reports/app_screens/final/texts.json or the API.

| # | Number | Source (file → value) | Shown | Match |
|---|---|---|---|---|
| 1 | xG test log loss vs baseline | data/model/final_results.json test.main.log_loss 0.26601; distance_angle 0.28028; mean 0.30240 | /models, /results: "log loss 0.266 against 0.280 for a distance-and-angle model and 0.302 for the league average" | ✓ |
| 2 | PV v1.2 Palmer 0.226 | data/model/pv_v1_2/report.json named, Palmer 2025-26 v11 0.31556 → v12 0.22571 | /models: "fell from 0.316 to 0.226" | ✓ |
| 2 | PV v1.2 Bruno 0.361 | report.json Bruno 2025-26 v12 0.36056; app/data/par/ratings.parquet value_p90 0.360558 | player profile OVR line: "value 0.3606 per 90" | ✓ |
| 3 | Mover test −0.0072 [−0.0148, +0.0007] | app/data/models.json movers.verdict_note; RMSE M0 0.06149 vs B3 0.06869 | /models, /results: "difference -0.0072 (95% interval -0.0148 to 0.0007)" | ✓ |
| 4 | PAR b = 0.697 | app/data/par/departure_bk.json B.b 0.696477 (95% 0.638–0.755) | /models: "b = points per goal of goal difference (0.70)" | ✓ |
| 4 | Team MAE 8.1 | data/par_v2/par_v2.json b_team_baseline.v2.mae 8.1348 (v1 20.48) | /models: "Team points MAE 8.1 (v2) vs 20.5 (v1)" | ✓ |
| 5 | Bruno PAR 2025-26 | app/data/par_v2/par_v2.parquet PAR 10.2385 (7.146–13.318) | player page: "Points: 10.2 (90% interval 7.1–13.3)" | ✓ |
| 6 | Senesi PAR 2025-26 | par_v2.parquet PAR 10.4001 (7.717–13.988) | player page: "Points: 10.4 (90% interval 7.7–14.0)" | ✓ |
| 7 | Wharton club values | app/data/club_value/amendment2/club_value.parquet: Arsenal 2.6796 (0.84–4.10), Sunderland 5.3632 (1.63–8.69) | "At another club": Arsenal +2.7 (0.8 to 4.1), Sunderland +5.4 (1.6 to 8.7) | ✓ |
| 8 | Wharton OVR 99 (77 CMs) | app/data/par/ratings.parquet 2025-26 ovr 99, lo 87, hi 99, ovr_n_peers 77 | profile: "99 / 87–99"; "among 77 central midfielders with 900+ minutes" | ✓ |
| 9 | Bargains coverage | /api/v3/bargains n_ranked 190, n_no_value 151 | /bargains: "Ranked among 190 players with an estimated value (151 players in the forecast pool have none)" | ✓ |
| 10 | Jensen | bargains: PAR/38 2.33; fee £4.59m (€5.5m × 0.835); wages £2.55m (£49k × 52); total £7.14m; 3.26 pts per £10m (total), 5.07 (fee only); tier Bargain | /bargains row, hub | ✓ (recomputed by hand: 2.3266 / 0.71405 = 3.258) |

Mismatches found: **none**.

---

## M5. Wording audit

**What was scanned:** the rendered text of every page from the browser pass:
- 43 page states (including all player tabs and 6 bargains variants);
- Scout and Analyst views;
- 1440 and 390 px.

**Searched for:** raw keys, None / null / NaN / undefined, "market value", causal words, system-fit claims, and pass-sounding claims about models that did not pass.

| Check | Hits | Result |
|---|---|---|
| None / null / NaN / undefined | 0 | — |
| "market value" (any, with or without source) | 0 | Values are always "estimated value (FootballTransfers)". |
| "makes the team better", "system causes", "proves" as a positive claim | 0 | Every "prove" is negative ("not by enough to prove it", "did not prove", "Not proven"). "Proven" is the verdict word for a registered SUCCESS. |
| System-fit claims stronger than "quality travels with the player; value depends on the squad" | 1 fixed | see fix 1 |
| Claims that read as a pass for a model that is not passed | 2 fixed | see fixes 1–2 |
| Raw keys / JSON shown to readers | 3 fixed | see fixes 3–5; provenance file paths and formula symbols in Analyst view are deliberate and kept |

**Fixes.** Wording only; no number changed. Fixes 1–3 are applied when the text is served, so the frozen content files are unchanged.

1. **/results System fit v3 H-A and H-B.**
   - Was: "System fit v3 H-B: mismatch costs value passed its test on matches it had never seen." (H-A likewise.)
   - Both were scored on a previously used sample, and the H-B placebo shows the effect is not specific to the new team.
   - Now: "System fit v3 H-B: met its pre-registered criterion, but on a sample we had already used, not on fresh matches; a random-team placebo shows the effect is not specific to the new team."
   - Location: app/v3.py `FINAL_SCOUT`.
2. **/results xG.**
   - Was: "xG (xg-v1.2) … xG passed its test on matches it had never seen."
   - Now: "xG (xg-v1) passed its test on matches it had never seen; the current xg-v1.2 has not had its own test yet."
   - Same fix for possession value (found in the browser pass after the first commit): "Possession value (pv-v1) passed its test on matches it had never seen; v1.1 and v1.2 have not had their own test yet."
3. **/results Analyst.** The model summaries were raw JSON dumps (`summary {"test_log_loss": 0.2660073035499707, …}`). They now read as plain text with 4 decimals (`summary: test log loss: 0.2660, …`); the source line is unchanged.
4. **Player overview Analyst.**
   - Was: "Summary rule: elite_ovr" / "two_strengths".
   - Now: "Summary rule: elite ovr" / "two strengths".
   - Location: app/web/js/pages/player.js.
5. **/bargains Analyst.**
   - Was: the cost-rule line quoted config keys (`rules.value_for_money`, `settings_sha256`).
   - Now: "User setting (App v3.3, 2026-12-07, at the author's request): ranks by total cost (fee + wages) instead of the registered fee-only rule; the registered fee-only figures are shown with wages off. Not part of the registered settings."
6. **/models gems card** (src/model_results_v32.py, regenerated; numbers identical). It said "points per £10m of estimated value" although the app now ranks by total cost. Now:
   - "points per £10m of cost (registered: estimated fee; app default: fee + a year's wages)";
   - the example figures are marked "of fee";
   - the top example is "Top bargain on the registered fee-only rule".

**Kept on purpose:**
- Analyst-view provenance (`Source: data/…json`, settings hashes);
- the PAR formula symbols on /hub (Analyst);
- the highlight video file name;
- "Proven / Not proven / Couldn't test / Early sign", which map one to one onto the registered verdicts.

---

## M6. Security and data rights

| Check | Result |
|---|---|
| Secrets in the working tree | none. `git grep` for api_key / token / password / secret assignments and known key formats (sk-, AKIA, ghp_, AIza, xox) found 0. The only secret-like file name is app/web/css/tokens.css (design tokens). |
| Secrets in git history | none. `git log --all -p -G` with the same patterns found 0 commits. No .env file has ever been committed. .gitignore covers .env and *.key. |
| App bind address | 127.0.0.1 only: app/server.py `HOST = "127.0.0.1"` → `uvicorn.run(app, host=HOST, …)`. app/run.ps1 starts server.py; tests/test_app.py asserts "0.0.0.0" is not in the server source. |
| External URLs in pages | none. No http(s):// or protocol-relative URL in app/web (HTML, CSS, JS) except the SVG namespace. The browser pass recorded 0 external requests on every page (fonts, CDNs, images, analytics). |
| Player photos, crests, logos | none. No image file is tracked in git. app/web/img/players/ holds only a README. data/market/photo_checklist.csv lists has_photo = no and contains no URLs. The only local images are model plots in git-ignored data/ and screenshots in git-ignored reports/. |
| Data folders git-ignored | yes: data/, app/data/, app/data_archive/, tests/fixtures/ and reports/. `git ls-files data` = 0 files. |
| Sources named | WhoScored, FootballTransfers and Salary Sport are named on /about (both views) and in the report §3.6 "Data rights and publication" (docs/technical_report.md:1071), with §3.1 for WhoScored. |

**Before anything is made public, a reviewer should know:**
1. **WhoScored.** The event data come from WhoScored pages saved by hand under written research permission, for private research. Publishing player-level outputs (the app, report tables, screenshots, game cards) needs the data owner's permission. The report says so (§3.6), and the Terms-of-Use citation still has [URL] / [DATE].
2. **FootballTransfers and Salary Sport.** Their values and wages are third-party estimates entered by hand. Their terms apply. They should not be republished as a dataset.
3. **Committed screenshots.** reports/ (screenshots, report HTML/PDF) is git-ignored. The two deliverables reports/final_audit.md and reports/final_audit/ were added with `git add -f`; they contain player names and model numbers but no raw data. docs/technical_report.md is tracked and contains player-level results.
4. **Personal data.** The git author name and e-mail appear in the commit history.
5. **Local server only.** The app has no authentication and is meant for local use only. Keep the 127.0.0.1 bind.

---

## M7. Technical report

`python src/report/build_report.py` was run after the last code commit (a52688d) and took 1 min 57 s. Its outputs:
- reports/technical_report/technical_report.html (8.7 MB, self-contained);
- technical_report.pdf (7.1 MB);
- docs/technical_report.md;
- provenance.json.

| Check | Result |
|---|---|
| Commit shown | a52688d (HTML, Markdown, PDF page 57, commit log appendix) |
| [CITATION NEEDED] | 0 (HTML and Markdown) |
| PDF opens | yes: pypdf reads all 63 pages; text extracts from the abstract onwards |
| Page count | 63 (A4) |
| Contents links (HTML) | 196 internal links, 0 broken (every `href="#…"` has a matching id) |
| Contents links (PDF) | **none**: the PDF has no clickable contents page and no bookmarks (reportlab build). Page 2 is blank apart from the running header. Readers should navigate the PDF by page number or use the HTML at /report. Not changed this close to the deadline. |
| App → report links | 36 links to /report#… (18 distinct anchors) in app JS, server and content; all 18 anchors exist in the report |
| Report → app links | 17 "Model card in the app" links to /models#m-<card>; all 17 card ids exist in app/content/model_results_v32.json, and /models renders `id="m-<card>"` |
| External resources | none: no http(s) src/href in the HTML |
| Served | /report 200, /technical_report.pdf 200 |

---

## M8. Browser pass

Restarted with `app
un.ps1`, which printed "Serving commit: a52688d 2026-12-07 v3.4: PV card wording (pv-v1 passed; v1.1/v1.2 pending), final test run". Then `python app/screens_final.py` (headless Chromium, its own server on 127.0.0.1:8770, every non-local request blocked and counted).

**Pages:**
- /, /hub, /player (players table);
- /clubs and /club/162 (Crystal Palace);
- /transfer-room;
- /bargains: All ages, Under 25, 31+, each with wages on and off;
- /results, /models, /about, /report;
- the two retired routes;
- player pages for Bruno Fernandes, Adam Wharton, David Raya, Marcos Senesi and Mohamed Salah (no 2026-27 minutes), each on all 5 tabs (overview, highlights, at another club, compare, details).

Each page was loaded at 1440 and 390 px, in Scout and Analyst views, by direct URL and by reload.

| Check | Result |
|---|---|
| Loads checked | 344 |
| Console errors / page errors | 0 |
| External requests | 0 |
| JSON on a page path | 0 |
| None / null / NaN / undefined | 0 |
| Raw metric keys | 0 |
| v2 area-rating labels | 0 |
| Heading visible | all 344 |
| Retired routes | /players/430774 → /player/430774/overview?season=2025-26; /compare?a=430774&b=332325 → /player/430774/compare?season=2025-26&with=332325 |
| Screenshots | 170 full-page PNGs (direct loads) in reports/app_screens/final/ |

Results: reports/app_screens/final/checks.json. Page text used by M5: texts.json.

---

## M9. Reproducibility

- **README.md "How to run"** covers:
  - requirements (Python 3.12, `pip install -r requirements.txt`, optional Playwright Chromium);
  - starting the app (app\run.ps1 or `python app/server.py`);
  - rerunning the tests;
  - rebuilding the report;
  - a table of where each data file comes from.

  It contains no secrets.
- **requirements.txt** listed only 4 of the packages the code imports. It now lists all of them, with the versions the audit ran with: fastapi, uvicorn, httpx, scipy, scikit-learn, statsmodels, pillow, reportlab, pytest, plus optional playwright and imageio.
- **Fresh start:** `powershell -ExecutionPolicy Bypass -File app
un.ps1`, run as the README says, stopped the old server and printed "Serving commit: a52688d 2026-12-07 v3.4: PV card wording …". It then served the app on 127.0.0.1:8765, where /, /hub, /player, /about, /models, /report, /technical_report.pdf and the APIs returned 200, and /api/version reported `a52688d`.

A truly fresh clone has no data/ or app/data/, because they are git-ignored. The README says to copy them from the project owner's machine, and nothing in the README downloads anything.

---

## v4.1. Robustness fixes to v4 (post-hoc) and short final audit

Date: 2026-12-08. Rules: config/game_state_v41_posthoc.json, written after the v4 results (commit 74bf63f) and committed (1b1c953) before any
v4.1 number was computed; amendment 1 (p-value +1 correction) written after the first FDR output and labelled as such. Everything in this
section follows the v4 results and is labelled post-hoc. New outputs: data/teams_v4_1/ only; no v4 or frozen output was changed.

| Check | Result | One line |
|---|---|---|
| 1 Labelled hash updates | PASS | Update record moved from git-ignored data/system_fit/ to committed config/hash_updates/output_hashes_update_1.json. A mismatch passes only for the named manifest, exact path and exact new sha256, with a reason and a date; malformed records are rejected. Tests: an unlisted change, a listed file with another hash, another manifest, and records missing a field all fail. |
| 2 Robust-only rule | DONE | 38 effects: 23 robust, 12 depend on method, 3 no clear effect. Leading effects on shots and npxG are robust; trailing shots and npxG depend on method. Only robust effects are stated as findings in the app, /models and the report; Analyst view shows all 38 with both numbers and the label. |
| 3 Player movers (FDR 10%) | DONE | 0 of 761 player-seasons survive on any of the seven measures. Scout view no longer lists movers; Analyst view and the report keep the list as "uncorrected, likely noise". |
| 4 Manager-change ranges | DONE | Block bootstrap by match plus the Kalman ratings' uncertainty. 4 of 15 changes have fewer than 8 matches on a side: "too few matches to judge". 0 of 132 style changes are clear (78 would be with match blocks alone). |
| 5 Wording | DONE | Game-state chapter, /models cards (game_state rewritten, new player_game_state card), Teams & styles page and Known limitations updated. |
| 6 Final audit | PASS | 710 tests passed from a fresh process; hash audit clean apart from the 17 known input snapshots; browser pass 28 loads, 0 problems, 0 console errors, 0 external requests; 0 [CITATION NEEDED]; PDF bookmarks checked. |

### Robust / depends-on-method table (change relative to drawing; regression vs simple same-team, same-minute check)

| Measure | State | Regression | Simple check | Label |
|---|---|---|---|---|
| Shots per 90 | winning | −3.68 (−4.12 to −3.35) | −2.77 (−3.31 to −2.40) | robust |
| Shots per 90 | losing | +0.96 (0.57 to 1.34) | −0.11 (−0.51 to 0.40) | depends on method |
| npxG per 90 | winning | −0.247 (−0.310 to −0.199) | −0.167 (−0.249 to −0.122) | robust |
| npxG per 90 | losing | +0.065 (0.009 to 0.122) | −0.043 (−0.103 to 0.027) | depends on method |

Other effects that depend on method: shots conceded and npxG conceded when winning, big chances when winning, big chances conceded when
losing, PPDA when losing, directness and average pass length when winning, value per possession when losing, xG incl. penalties when
losing, xG conceded incl. penalties when winning. No clear effect: npxG per shot when losing, big chances when losing, big chances
conceded when winning. Full table: data/teams_v4_1/robust_labels.csv and report Table 36.

### Player movers

Benjamini–Hochberg at 10% across players, separately per measure (tests: 761, npxG per shot 694). Ranges excluding zero before
correction: shots 47, npxG 43, npxG per shot 14, xA 42, turnover cost 48, risky passes 55, value gained 19, all below the ~76 expected
by chance. Survivors: 0. Sensitivity (reported, not used): the formula first written (p can be 0) passes 15, 11 of them goalkeepers whose
shift is the zero-count fallback; a normal approximation passes 3, all goalkeepers of the same kind. Bruno Fernandes: "Adjusting for Man
Utd's game state barely changes his numbers, so his risk-and-reward profile is his own."

### Manager-change examples (axis 1, possession ↔ direct; 90% ranges)

| Change | Matches before / after | Before | After | Change | Points per game |
|---|---|---|---|---|---|
| Southampton 2024-25, Martin → Jurić | 10 / 10 | 0.93 (0.45 to 1.40) | 0.49 (0.04 to 0.94) | −0.44 (−1.09 to +0.22) | 0.40 → 0.40 |
| West Ham 2025-26, Potter → Nuno | 5 / 10 | too few matches to judge | | | 0.60 → 1.00 |
| Man Utd 2025-26, Amorim → Carrick | 10 / 10 | −0.34 (−0.77 to 0.08) | −0.01 (−0.41 to 0.42) | +0.32 (−0.24 to +0.93) | 1.40 → 2.30 |

v4's Southampton ranges were 0.78 to 1.07 (before) and 0.35 to 0.62 (after); with match blocks alone the change would be −0.58 to −0.27.
Whether a single change looks clear depends on the ratings' own uncertainty, which v4 left out.

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 710 passed, 0 failed (12 min 47 s). New: tests/test_v41.py
  (29 tests). Changed: tests/test_app_v32.py card order gains player_game_state (checks no frozen output).
- **Hashes** (src/final_audit_hashes.py): registered rules 22/22, amendments 4/4, registered outputs 1,294/1,294 (one, data/system_fit/test_scored.json,
  via the committed labelled update), references 19/19, input snapshots 48,598/48,615 (the same 17 as in M2). Full before/after hash of
  config, data, app/data, reports, docs and app/content: 0 frozen or model outputs changed; changed files are the regenerated report,
  model cards, app/data/v4/meta.json and the audit's own outputs; new files are v4.1 outputs and screenshots; one file moved
  (the update record).
- **Browser pass** (python app/screens_v41.py; reports/app_screens/v41/): Teams & styles, manager changes, Arsenal, Man Utd, Bruno's
  Game-state view, /models and /report at 1440 and 390 px in Scout and Analyst: 28 loads, 0 problems, 0 console errors, 0 external
  requests. Drawers are opened before checking, so collapsed content is checked too. Two issues found and fixed during the pass: the
  "match blocks only" column was empty (the app dropped those fields), and small values rounded to −0.000.
- **Report:** 0 [CITATION NEEDED]; PDF bookmarks and contents checked by test_v4 (rebuilt at the final commit).

---

## v4.2: position-specific OVR v2, Contract tab, proven-only Results

### OVR v2 (descriptive rating; weights are a design choice set before results)

- **Config:** config/ovr_v2.json, committed alone in 4734103 ("OVR v2 config (before results)") before any value was computed.
  Rules sha256 b889cf28113711bf45c0cca7dec74a0d899074b881d1e5e530e2fda655075e47 (file sha256 85dee024ee415884baa58944a3763fd44e99da5320cc8c6dbd3f7dcf2711af45).
  No weight or measure was changed after results.
- **Inputs:** only the group's USED strength and risk measures from relevance_final.json; where both the per-90 and the opponent-touch-adjusted
  (*_padj) version are USED, only the adjusted one; plus value_p90 for the on-ball value area. Weights: GK shot-stopping 40, distribution 25,
  claiming/sweeping 25, risks 10; CB ball-winning 25, aerial/box 30, passing/progression 25, on-ball value 10, risks 10; FB defending 30,
  progression 25, creation 25, on-ball value 10, risks 10; DM/CM ball-winning 30, progression 30, creation 15, on-ball value 15, risks 10;
  AM creation 30, shooting 20, progression/dribbling 20, pressing 10, on-ball value 10, risks 10; W creation 25, shooting 25,
  dribbling/carrying 25, pressing 5, on-ball value 10, risks 10; ST shooting 40, link-up/aerial 20, creation 15, pressing 15, risks 10.
- **Outputs** (src/ovr_v2.py): data/ovr_v2/ (ovr_v2.parquet, checks.json, summary.json, output_hashes.json). Every measure rebuilt from
  summed match counts reproduces the saved value exactly (54 measures). 1,589 player-season-club units, 1,198 rated; 391 in pools under 20
  have no rating. 90% ranges from 200 match-bootstrap draws (seed 20261209). data/par/ratings.parquet is unchanged; the app overlays
  OVR v2 at load time and keeps the old value as the "On-ball value rating".

**Split-half reliability** (alternating matches, 2024-25 and 2025-26, 1,800+ minutes, Spearman-Brown):

| Group | n | OVR v2 | On-ball value rating (old OVR) |
|---|---|---|---|
| GK | 39 | 0.44 (0.05 to 0.68) | 0.52 (0.15 to 0.74) |
| CB | 88 | 0.83 (0.76 to 0.89) | 0.74 (0.63 to 0.82) |
| FB | 81 | 0.61 (0.41 to 0.74) | 0.50 (0.29 to 0.65) |
| DM/CM | 93 | 0.83 (0.77 to 0.88) | 0.73 (0.59 to 0.82) |
| AM | 38 | 0.73 (0.52 to 0.85) | 0.39 (not estimable to 0.67) |
| W | 65 | 0.82 (0.73 to 0.88) | 0.40 (0.11 to 0.61) |
| ST | 36 | 0.50 (0.14 to 0.74) | 0.53 (0.21 to 0.72) |

**Spearman correlation with PAR per 90** (2025-26, rated players; the old rating is 1.00 by construction): AM 0.87 (n 29), CB 0.74 (70),
DM/CM 0.81 (77), FB 0.70 (63), GK 0.67 (25), ST 0.32 (36), W 0.83 (55).

**Named players, 2025-26** (old → OVR v2 with 90% range): Saliba 61 → 35 (24 to 57); Gabriel 49 → 59 (26 to 74); van Dijk 78 → 85 (73 to 99);
Senesi 99 → 98 (84 to 99); Humphreys 79 → 26 (7 to 57); Rice 93 → 98 (92 to 99); Wharton 99 → 89 (75 to 94); Bruno Fernandes 98 → 88
(86 to 93); Saka 95 → 99 (95 to 99); Haaland 96 → 99 (89 to 99); Raya 66 → 82 (52 to 96).

**Top 10 per position, 2025-26** (OVR v2 / old): in data/ovr_v2/checks.json and the report's OVR v2 section. Leaders: GK Johnstone 98/98,
CB Guéhi 99/91, FB Reece James 99/85, DM/CM Rodri 99/94, AM Cherki 98/95, W Saka 99/95, ST Haaland 99/96.

### App

- Card big number, Players table (new OVR column), Compare, cards gallery, scout summaries, /models card and report read OVR v2. The old
  number appears only as "On-ball value rating" (Overview and Analyst view); the Analyst view lists the area scores and weights. Scout
  summaries rebuilt with OVR v2 (app/data/ovr_v2/scout_summaries_v42.parquet); with the old OVR the rebuild reproduces all 764 v3.1
  summaries exactly; with OVR v2, 274 change. Game cards re-rendered to reports/cards/v4_2/ (491 cards). No story card uses OVR, so no
  story premise changed; the report's diamonds caption now says "on-ball value rating".
- Contract tab after Overview (app/v42.py, /api/v42/contract/{id}); value, contract and wage removed from the game card and Overview.
- /results shows only proven (6) or robust (1) findings, with the line "Tests that failed or are still pending are described in the
  Technical Report." linking to the report.
- "Too close to call" removed everywhere; the departure sentences give the number with its 90% range.
- /about and the report title page link to LinkedIn and the sports analytics site (plain links, new tab, nothing loaded).

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 729 passed, 0 failed (6 min 57 s). New: tests/test_v42.py (19 tests).
  Changed (none checks a frozen output): test_app.py, test_app_v2.py, test_app_v3.py (no-external-URL patterns allow the two author
  links only); test_report.py (the two title-page links); test_app_v3.py overview sentences read the v4.2 summaries, departure sentence
  checks "likely between" instead of "too close to call", results test expects proven-only findings; test_app_v31.py checks the report
  line instead of the removed locked note; test_app_v33.py and test_app_v34.py read Wharton's OVR v2 and check the old 99 as the on-ball
  value rating.
- **Hashes** (src/final_audit_hashes.py): registered rules 23/23 (new: config/ovr_v2.json), amendments 4/4, registered outputs
  1,298/1,298 (new: the four data/ovr_v2 manifest entries), references 19/19, input snapshots 48,598/48,615 (the same 17 as in M2).
  0 frozen or model outputs changed; data/par/ratings.parquet unchanged.
- **Browser pass** (python app/screens_v42.py; reports/app_screens/v4_2/): Saliba, Senesi, Humphreys, Wharton, Raya, Haaland (Overview,
  Contract, All measures), the centre-back Players table sorted by OVR, /results, /about and the homepage at 1440 and 390 px in Scout and
  Analyst: 88 loads, 0 problems, 0 console errors, 0 external requests.
- **Report:** 0 [CITATION NEEDED]; rebuilt at the final commit.

---

## v4.3: OVR v2 amendment 1 (post-hoc), goalkeeper and striker labels

### Amendment 1 (post-hoc; written after the OVR v2 results, before any amendment value was computed)

- **Config:** config/ovr_v2_amendment_1.json, committed alone in c537d16 ("OVR v2 amendment 1 config (post-hoc, before results)").
  Rules sha256 6d85da85a40f04e1a89e3ac3643647c884c0efb91009a741a39a29d5ffbb10f6 (file sha256
  e1ffa4bdf52293e5136c2f0a296121e7f7bfa72c52e478bcfff9055967a0c0d5). Amends config/ovr_v2.json (b889cf28…).
- **Reason:** in OVR v2, raw per-90 volume counts in defending, aerial and pressing areas reward players whose teams spend more time
  defending (e.g. aerials and clearances for centre-backs in deep teams).
- **Rule (one for every group):** in ball-winning, defending, aerial/box-defending, claiming/sweeping and pressing areas, only context-free
  measures (success rates, above expected per duel, per 1,000 opponent touches). A raw per-90 count is replaced by its context-free version
  where that version is USED for the group, and dropped otherwise. Attacking areas (shooting, creation, progression, on-ball value), risks,
  goalkeeper distribution and shot-stopping, and the striker link-up/aerial area are unchanged; weights unchanged. Tackle success is not in
  the measure catalogue. **No measure is added** (every USED context-free measure of a covered area was already in OVR v2).
- **Removed:** GK claiming/sweeping: gk_claims_punches_p90, gk_sweeper_outside_p90. CB ball-winning: recoveries_p90,
  interceptions_own_half_p90; CB aerial/box: aerials_won_p90, aerial_above_exp_p90, clearances_own_box_p90, aerials_own_box_won_p90,
  shots_blocked_p90, xg_blocked_p90. FB defending: tackles_won_p90, interceptions_p90, aerials_won_p90, aerial_above_exp_p90 (their
  context-free versions are not USED for full-backs). DM/CM ball-winning: recoveries_mid_p90, high_regains_p90, ball_winning_value_p90.
  AM pressing: recoveries_final_p90. W pressing: ball_winning_value_p90. ST pressing: recoveries_final_p90.
- **Acceptance rule (in the same config, before computing):** adopt for a group only if split-half reliability ≥ 0.60 and not more than
  0.05 below OVR v2's; otherwise keep OVR v2. Mechanical, per group.
- **Outputs** (src/ovr_v2_amend1.py, reusing src/ovr_v2.py's functions): data/ovr_v2_amend1/. OVR v2 recomputed in the same run equals
  data/ovr_v2/ exactly (ratings and reliabilities). data/ovr_v2/ and every frozen output unchanged.

| Group | Reliability OVR v2 | Reliability amendment 1 (90% interval) | PAR per 90: v2 | PAR per 90: amendment 1 | Decision |
|---|---|---|---|---|---|
| GK | 0.44 | not estimable (split-half r −0.11) | 0.67 | 0.55 | keeps OVR v2 |
| CB | 0.83 | 0.82 (0.74 to 0.88) | 0.74 | 0.72 | adopts amendment 1 |
| FB | 0.61 | 0.79 (0.70 to 0.86) | 0.70 | 0.61 | adopts amendment 1 |
| DM/CM | 0.83 | 0.82 (0.74 to 0.88) | 0.81 | 0.81 | adopts amendment 1 |
| AM | 0.73 | 0.74 (0.53 to 0.86) | 0.87 | 0.87 | adopts amendment 1 |
| W | 0.82 | 0.82 (0.72 to 0.88) | 0.83 | 0.82 | adopts amendment 1 |
| ST | 0.50 | 0.56 (0.24 to 0.77) | 0.32 | 0.32 | keeps OVR v2 (below 0.60) |

**Named players, 2025-26** (on-ball value rating / OVR v2 / amendment 1, 90% range; ← used): Saliba 61 / 35 / 35 (20–60) ←;
Gabriel 49 / 59 / 66 (30–86) ←; van Dijk 78 / 85 / 91 (79–99) ←; Senesi 99 / 98 / 86 (77–99) ←; Humphreys 79 / 26 / 16 (3–36) ←;
Guéhi (Palace) 94 / 84 / 82 (59–96) ←, (Man City) 91 / 99 / 96 (78–99) ←; Fofana 59 / 96 / 89 (66–99) ←; Rice 93 / 98 / 99 (95–99) ←;
Wharton 99 / 89 / 85 (71–95) ←; Haaland 96 / 99 ← / 99; R. Jiménez 4 / 74 ← / 85; Igor Jesus 21 / 82 ← / 79; Raya 66 / 82 ← / 86.

**Top 10 of each adopting group, 2025-26** (amendment 1 / OVR v2): in data/ovr_v2_amend1/checks.json and the report (Table "ovra1top").
Leaders: CB Andersen 99/88, FB A. Robinson 99/96, DM/CM Rice 99/98, AM Cherki 98/98, W Saka 99/99.

### App and labels

- The app uses the adopted version per group (src/ovr_v2_read.py overlay; app/data/ovr_v43/). The Analyst view says which version the
  group uses and the acceptance test result; area scores and weights are the adopted version's. Scout summaries rebuilt with the adopted
  OVR (the rebuild with OVR v2 reproduces all 764 v4.2 summaries; 48 change). Game cards re-rendered to reports/cards/v4_3/ (491).
- Goalkeepers (cards in both views, Analyst view, image cards, /models, report): "Shot-stopping isn't included: over one season,
  differences between keepers are smaller than the noise. This rating covers distribution, claiming and errors." The Analyst areas table
  notes that every keeper scores 50 on shot-stopping. Goals prevented is shown separately with its 90% range and "noisy over one season".
- Strikers: the striker group's correlation with PAR per 90 stays 0.32 (< 0.5), so striker cards (Analyst view), /models, the report's
  limitations and Known limitations carry: "The striker rating tracks overall value only loosely; use it alongside npxG and points above
  replacement."

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 740 passed, 0 failed (6 min 43 s). New: tests/test_v43.py (11 tests).
  Changed, because they check OVR values: tests/test_v42.py (card and Players table OVR = the adopted version), tests/test_app_v33.py
  (Wharton's OVR = the adopted version), tests/test_app_v34.py::test_ovr_follows_the_pool_rule (version "v2" or "v2-a1"),
  tests/test_app_v3.py::test_player_overview_sentences (summaries rebuilt with the adopted OVR). One further change, not an OVR value:
  tests/test_app_v34.py::test_no_area_ratings_on_cards_and_value_rows ignores the required goalkeeper sentence, which names
  "Shot-stopping" but is not an area rating. None checks a frozen output.
- **Hashes** (src/final_audit_hashes.py): registered rules 24/24 (new: config/ovr_v2_amendment_1.json), amendments 4/4, registered outputs
  1,302/1,302 (new: the four data/ovr_v2_amend1 manifest entries), references 19/19, input snapshots 48,598/48,615 (the same 17 as in M2).
  Full before/after hash of config, data, app/data, app/data_archive, reports, docs and app/content (snapshot taken before any v4.3
  change): 0 frozen or model outputs changed; changed files are app/content/model_results_v32.json, the report, docs/technical_report.md
  and this audit; new files are the amendment config, data/ovr_v2_amend1/, app/data/ovr_v43/, cards and screenshots; nothing removed.
- **Browser pass** (python app/screens_v43.py; reports/app_screens/v4_3/): Saliba, Senesi, Gabriel, Raya, Haaland, R. Jiménez (Overview and
  All measures), the Players table for centre-backs and for strikers sorted by OVR, and /models, at 1440 and 390 px in Scout and Analyst:
  60 loads, 0 problems, 0 console errors, 0 external requests.
- **Report:** 0 [CITATION NEEDED]; rebuilt at the final commit.

---

## v5: OVR v3 (key measures, game scale vs the position average), key measures across the app, bargains contract filter, About and source footer

### Key measures and OVR v3 (descriptive rating; key measures, equal weights and scale set before results)

- config/key_measures_v1.json (settings 0e81104e…, file 241fa668…) and config/ovr_v3.json (settings 6fc14dc8…, file 1abb41e2…) were committed
  together in 0de3cca before any OVR v3 value was computed. src/ovr_v3.py checks both hashes and reproduces every saved key-measure value
  exactly where one exists.
- OVR v3 = round(75 + 8 × composite), clamped to 55–97; composite = mean of z × r × m/(m+900) over the key measures (risk measures
  flipped), rescaled to mean 0 and SD 1 among the regulars (900+ minutes) of the same group and season; 2026-27 uses the 2025-26 regulars.
  Goalkeepers' goals prevented uses its pooled reliability: pooled over 17 keepers its halves correlate −0.19, so its reliability is 0 and
  it adds nothing. 90% ranges from 200 match-bootstrap draws.
- Regulars' OVR has mean 75.0 ± 0.1 and SD 7.5–8.1 in every group in 2024-25 and 2025-26. Split-half reliability: GK 0.64, CB 0.75,
  FB 0.80, DM/CM 0.84, AM 0.86, W 0.90, ST 0.72. Spearman with PAR per 90 (2025-26): GK 0.39, CB 0.54, FB 0.36, DM/CM 0.72, AM 0.59,
  W 0.62, ST 0.35. Full tables in the report (OVR v3 section).
- **Amendment 1 (post-hoc), config/ovr_v3_amendment_1.json** (settings 179b1e07…, file f006c45e…), committed alone in 149acca before
  recomputing. Seven regulars (five centre-backs, two strikers) had fewer than 20 aerial duels, so the aerial measures have no value. The
  player_id join to the duel model's outputs was checked first (every duel appears for both players; counts equal the event data's), so the
  gaps are genuine. OVR v3 had counted them as average; under the amendment a missing key measure is left out, the card and Analyst view
  say "based on N of M key measures", and at least 4 key measures are needed ("Not enough data for an overall rating" otherwise). 10 units,
  all goalkeepers with under 150 minutes, have no rating; 230 units are rated on fewer than all their key measures. Affected regulars
  (before → after): Cresswell 76 → 76, Stephens 73 → 73, Bree 66 → 62, Igor Julio 69 → 66, Lindelöf 70 → 68, Armstrong 64 → 62,
  Hwang 61 → 59; 20 further regulars in the same groups move by one or two points because the reference mean and SD change. No named
  player changes. Pre-amendment outputs are kept in data/ovr_v3/pre_amendment_1/.

### App

- OVR v3 replaces OVR on cards, the Players table, Compare, Transfer Room, bargains, hidden gems, club pages, the Hub, the card gallery and
  summaries; OVR v2 and its amendment appear only on /models and in the report. The on-ball value rating stays in Analyst view.
- Card bars are the position's key measures on the 75 scale with the value printed; the Players table's default columns are the key
  measures ("show all" adds the other used measures); Compare shows key measures first ("leads on X of N key measures") with the rest
  collapsed; strengths and risks come from key measures only. Summaries regenerated from the key measures: 759 of 764 differ from v4.3.
  Game cards re-rendered to reports/cards/v5/ (491).
- Transfer Room, bargains and hidden gems: "How the overall rating is calculated" (/models#m-positions) and an OVR column. Bargains:
  "Contract until" column and filter (Expires 2027 / 2028 / 2029 / 2030+, Within 12 months, All), combined with the age filter and the
  wages toggle, kept in the URL, sortable.
- About: the "Tools and assistance" line removed (app and report); mailto contact and the project title "Matchday: Player Value and System
  Fit in the Premier League" on /about and the report title page; the source footer on every page, the game cards, both READMEs and the
  report title page. Remaining placeholders: only [URL] and [DATE] in the report's WhoScored terms sentence.
- Limitation added to /models and the report: event data cannot see a defender's positioning, recovery pace or the danger he prevents
  before it becomes an action, so centre-backs on dominant teams (e.g. Saliba, van de Ven) can rate lower than their reputation.

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 767 passed, 0 failed (7 min 23 s). New: tests/test_v5.py (27 tests).
  Changed, because they check behaviour v5 intentionally changed (none checks a frozen model output; the OVR values they now read are
  the new app/data/ovr_v3 outputs): tests/test_app_v3.py::test_player_overview_sentences (summaries from the v5 file);
  tests/test_app_v31.py::test_nav_order_and_footer (Methods added to the footer); tests/test_app_v31.py::test_about and
  tests/test_app_v32.py::test_about_page_content (footer, mailto and title instead of placeholders; placeholders and the tools line must be
  absent); tests/test_app_v33.py::test_compare_three_players (leads counted on key measures), ::test_players_table_filters (default
  columns = key measures), ::test_ovr_explained (OVR v3 value and percentile); tests/test_app_v34.py::test_small_pool_values_only (card bars
  are key measures against the 2025-26 reference) and ::test_ovr_follows_the_pool_rule (version "v3");
  tests/test_report.py::test_structure_abstract_and_placeholders (tools placeholder absent; project title and mailto on the title page) and
  ::test_homepage_assets_local_and_reduced_motion (source footer); tests/test_v42.py (two tests) and tests/test_v43.py (two tests): the app
  OVR is OVR v3 with key-measure rows. One code fix found by the old tests: the OVR rule text names "the key measures for his position".
- **Hashes:** src/final_audit_hashes.py is the official audit (the ad-hoc whole-tree "before" snapshot started at the beginning of v5 was
  stopped unfinished and is not used). Registered rules 27/27 (new: config/key_measures_v1.json, config/ovr_v3.json, config/ovr_v3_amendment_1.json), amendments 4/4,
  registered outputs 1,307/1,307 (new: the data/ovr_v3 manifest), references 19/19, input snapshots 48,598/48,615 (the same 17 as in M2:
  snapshots of inputs taken before earlier steps ran). 0 frozen or model outputs changed.
- **Browser pass** (python app/screens_v5.py; reports/app_screens/v5/): Saliba, Haaland, Brobbey, Raya, Wharton and Saka (card and
  Overview, Compare, All measures), the Players table for every position, Transfer Room, bargains (all, and contract 2028 with age up to
  25), /models#m-positions, /about and the home page, at 1440 and 390 px in Scout and Analyst: 124 loads, 0 problems, 0 console errors,
  0 external requests; the source footer on every page.

## v6: finishing and pressure (multilevel), win probability and clutch value, set pieces, low-block profiles, tactic fit

### Definitions and pre-registration (written before results)

- config/v6_definitions.json (settings 9440e6a5…, file 6b51cf6b…) and config/v6_prereg.json (settings 7e07114b…, file 554209b9… at
  fe9c395) were committed in fe9c395 before any v6 value was computed. **Amendment 1** (amendment_1_sha256 314b660a…), committed alone in
  15877f4 before any Gaussian mixed-model result: statsmodels 0.14.2 is installed but fails to import with scipy 1.17.1, so the Gaussian
  linear mixed models use an own numpy/scipy profiled-likelihood implementation (src/v6_common.py `lmm`), checked on synthetic data first.
  No package was installed. Logistic random-intercept models: own maximum likelihood with adaptive Gauss–Hermite quadrature (25 nodes), as
  registered. Variance tests: boundary-corrected likelihood ratio (0.5·χ²₁; 0.5·χ²₁ + 0.5·χ²₂ for a slope with its covariance).
- Every test and reliability check pools 2024-25 and 2025-26. 2026-27 rounds 1–10 are shown descriptively only. The confirmatory reruns
  (finishing and pressure) are registered in src/v6_confirmatory_guard.py and were not run.

### Results

- **Finishing** (19,178 non-penalty shots): goal vs xG (outcome) variance p 0.28, split-half reliability 0 → not a real skill, so the
  "clinical finisher" label is never shown; on target vs xG p 0.009 but reliability 0.04 → not shown; shot execution (PSxG − xG per shot on
  target) p 8e-60, reliability 0.72 → real, "strong striker of the ball" for 36 players whose whole range is above 0 (PSxG model test still
  pending, shown with that note); shot selection (npxG per shot) reliability 0.80 → used. Team level: execution real (p 0.0001,
  reliability 0.50), outcome and on target not.
- **Win probability:** multinomial logistic on 76,496 match-minutes (760 matches); full model (score difference, minute, man advantage,
  pre-match Elo) beat the score-and-minute baseline in log loss in all 5 match-grouped folds (pooled 0.783 vs 0.809) and pooled calibration
  0.0128 vs 0.0198 → full model kept. Mean leverage 0.623 expected points per team-minute.
- **Clutch value** (457 players, 900+ minutes): τ² 6.7e-5, raw split-half reliability 0.19 → descriptive; 10 of 457 ranges exclude 0.
- **Pressure** (274 players, 83,321 player × match × game-state cells): output rises league-wide with pressure for every measure. Players
  differ (slope variance p < 0.05 and slope reliability ≥ 0.4) for box touches (p 3.5e-5, reliability 0.43; 5 performers), shot-creating
  actions (p 0.040, 0.88; 71) and progressive actions (p 2.8e-6, 0.57; 9); not for npxG, xA or shots. The fitted intercept–slope
  correlation for shot-creating actions is +1.00 (at the boundary), so that verdict mostly restates volume; the card, chapter, player
  panel and Transfer Room list say so. Box touches 0.37 and progressive actions 0.45.
- **Set pieces:** qualifiers CornerTaken 8,622, free kicks 20,739, throw-ins 29,614 (2,542 into the box), 17,324 CornerAwarded events (one
  per team per corner), 0 deliveries without an end point. Every player measure has split-half reliability ≥ 0.4 except set-piece goals
  per 90 (0.32, noisy). Hypothesis: bottom-half sides take 26.9% of their npxG from set pieces vs 23.5% for top-half sides (difference
  +3.5 points, 90% 1.7 to 5.2) → supported; goals 26.5% vs 23.9% (90% −0.8 to 6.0) → descriptive.
- **Tactic qualification** (team-matches meeting formation and style / style only): high press 4-3-3 121 / 150 (2024-25) and 121 / 144
  (2025-26) → full rule; low block 5-4-1 47 / 146 and 56 / 145 → full rule; counter 4-4-2 5 / 139 and 8 / 138 → the registered style-only
  fallback (also 2026-27: 1 / 41). Templates with too few players (not scored): low block wide midfielder (W 1, AM 3), low block striker
  (3), counter wide midfielder (AM 2).
- **Low-block profiles and tactic fit** are descriptive (OVR v3 method; fit 0–100 vs the template with a 90% range). Sanity fits
  (2025-26, best slot): Saliba 77–82, Rice (high press CM) 74, Xhaka 67–75, Saka (W) 53 high press / 15 counter, Bruno Fernandes 44,
  Andersen 39–60, Wharton 24–34, Haaland 8–17, Senesi 6–17.

### App

- Player Overview: Finishing (W/AM/ST), Under pressure (clutch value, situation tables for late / six-pointer / vs top six with 270+
  minutes, the "performs under pressure" tag only on passing measures), Low-block profile (DM/CM, AM). New "Set pieces" tab after All
  measures (Taking / Attacking / Defending, relevant sections only, noisy measures flagged). "At another club": Tactic fit (best slot per
  tactic, range, helps / hurts; main position group only).
- Club page "Set pieces and tactics" (takers, targets, shot pitch chart; most-played tactic, best fits); Teams & styles "Finishing and set
  pieces". Players table: "Set-piece specialists" and "Low-block midfielders" views, "Fits tactic" filter (fit ≥ 60), finishing columns for
  W/AM/ST under "show all". Transfer Room and bargains: "Fits tactic" filter and the "Pressure performers" list (passing measures only, top
  15 per measure with ranges). /models: six v6 cards; /results: only the findings that passed; 14 glossary terms.
- Fixed while checking: the club page printed "null" under "Where to strengthen" for clubs without a club value (pre-existing; Wolves).

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process on the final code: 800 passed, 0 failed (24 min 8 s).
  New: tests/test_v6.py (19 tests: configs and hashes, definitions on hand-checked matches and qualifiers, synthetic mixed-model and
  boundary-p checks, leverage by hand, shrinkage, split-half, qualification, fit score, relevance, label rules, no raw values, API,
  provenance, frozen files untouched). No existing test was changed.
- **Hashes:** src/final_audit_hashes.py before and after v6: registered rules 29/29 (new: config/v6_definitions.json,
  config/v6_prereg.json), amendments 5/5, registered outputs 1,307/1,307, references 19/19, input snapshots 48,598/48,615 (the same 17 as
  in M2, identical lists before and after). 0 frozen or model outputs changed; OVR v3, key measures, PAR and club value untouched.
- **Browser pass** (python app/screens_v6.py; reports/app_screens/v6/): Haaland, Bruno Fernandes, Saka, Wharton, Xhaka, Andersen and
  Saliba (Overview, Set pieces, At another club), Wolves and Arsenal (club and Teams & styles pages), the Players table views and filters,
  Transfer Room and bargains with the tactic filter, /models and /results, at 1440 and 390 px in Scout and Analyst: 132 loads, 0 problems,
  0 console errors, 0 external requests.
- **Static site:** src/export_static.py exports the v6 endpoints (player bundles, club bundles, /v6/models, /v6/lists); dist/ 2,289 files,
  60.7 MB. python app/screens_static.py (v6 pages added: Set pieces tab for six players, Wolves club and team pages, the Players-table views,
  tactic filters, the v6 pressure card): 600 loads by direct URL and reload, 0 problems, 0 console errors, 0 external requests, same text
  as the app on 40/40 pages, 0 computed and 0 bundle mismatches.

## v6.1: amendment 2 (post-hoc) - pressure proportional check, style-shape tactic fit, labels

### Amendment 2 (post-hoc; written after the v6 results, committed alone before recomputing)

- config/v6_amendment_2.json (settings 740adcf1…, file 805c4b7d…), commit 7d70d58 "v6 amendment 2 config (post-hoc, before recomputing)".
  The registered v6 outputs (data/v6/pressure_tests.json, pressure_slopes.parquet, tactic_fit.parquet) are read only and reported as
  registered; the amendment writes its own files (pressure_proportional.json, pressure_slopes_proportional.parquet, style_units.parquet,
  style_unit_matches.parquet, tactic_templates_a2.json, tactic_fit_a2.parquet, profiles_a2_summary.json; src/v6_amend2.py).
- **Pressure, proportional check.** Poisson mixed model on counts with offset log(minutes), random intercept and slope with free
  covariance, the registered cells (83,321), controls and odd/even halves; Laplace approximation (penalised IRLS, Nelder-Mead over the
  covariance), own numpy/scipy implementation, checked on synthetic data first (true slope SD 0.2 → 0.21; a pure volume effect → slope SD
  0.005, p 0.78). A list is shown only if slope variance p < 0.05, split-half reliability ≥ 0.4 and |intercept–slope correlation| ≤ 0.7.

  | Measure | Registered (corr.) | Proportional p | Reliability | Correlation | Final |
  |---|---|---|---|---|---|
  | Box touches | passed (+0.37) | 3.3e-7 | 0.06 | −0.08 | no list |
  | Shot-creating actions | passed (+1.00) | 2.8e-6 | 0.17 | +0.05 | no list |
  | Progressive actions | passed (+0.45) | 7.9e-6 | 0.43 | +0.35 | list: 7 players |

  npxG, xA and shots (not refitted): registered correlations −1.00, −1.00 and +1.00, so their high slope reliability (0.91, 0.81, 0.51)
  measured volume, not a separate slope; the variance test failed. Site: the Transfer Room lists progressive actions only and shows "Players do
  more in big moments roughly in proportion to their usual output; no player reliably rises above that." for box touches and shot-creating
  actions; /results keeps only the progressive-actions finding; the /models card and report show both results.
- **Tactic fit, style shape.** Twelve style measures from the pv-v1.1 action table and the event data (defensive height, share of defending in
  the attacking third, pass length, long-pass share, directness, cross share, carry share, aerial share, time on the ball, own-third /
  final-third / box shares), listed per position in the config; no output or quality measure. Fit = 50 × (1 + r), r = correlation with the
  role template's standardised profile; 90% range from 200 match-bootstrap resamples. Before → after (2025-26 best slot; high press / low
  block / counter): Haaland 17 → 63 / too few / 8 → 21; Saka 53 → 94 / too few / 15 → 10; Rice 74 → 64 / 27 → 59 / 39 → 53; Wharton
  30 → 31 / 34 → 87 / 24 → 86; Bruno Fernandes 44 → 37 / too few / 12 → 70; Saliba 77 → 65 / 80 → 30 / 82 → 35; Senesi 17 → 57 / 6 → 58 /
  9 → 76; Xhaka 72 → 20 / 75 → 93 / 67 → 93; Andersen 60 → 51 / 39 → 73 / 43 → 84. Observation (no tuning): goalkeepers are scored on four
  closely related passing measures, so their fits bunch near 0 or 100 (ten low-block keepers score 100); stated on the card.
- **Labels.** "Counter-attacking (style only)" with "Few teams played a 4-4-2 counter, so this is defined by style alone."; slots with too few
  template players (low-block wide midfielder, low-block striker, counter wide midfielder) show "Too few players in this role to build a
  profile". "Fits tactic" filter: fit 70+. Fixed while checking: the v6 panels used the older position file for a player's group, so 45 units
  (e.g. Saka 2025-26, a winger on the site) had their tactic fit hidden; the app now uses the v3.1 groups the rest of the site shows.

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 810 passed, 0 failed (30 min 15 s). New: tests/test_v61.py
  (10 tests: amendment config and hash, the proportional model on synthetic data with and without a slope variance and with a pure volume
  effect, the shape score including a scaled-up template, style measures from sums, the pressure rule, app pressure and tactic-fit data,
  no old counter label, no raw keys or empty values). No existing test was changed.
- **Hashes:** src/final_audit_hashes.py after v6.1: registered rules 30/30 (new: config/v6_amendment_2.json), amendments 5/5,
  registered outputs 1,307/1,307, references 21/21 (new: amendment 2's two references to the v6 pre-registration and definitions),
  input snapshots 48,598/48,615 (the same 17 as before). 0 frozen or model outputs changed; the registered v6 outputs are untouched.
- **Browser pass** (python app/screens_v6.py; reports/app_screens/v6/): Haaland, Saka, Rice, Wharton, Bruno Fernandes, Xhaka, Andersen and
  Saliba (Overview with Under pressure, Set pieces, At another club with Tactic fit), Wolves and Arsenal, the Players-table views and filters,
  Transfer Room and bargains with the tactic filter and pressure lists, /models pressure and tactic cards, /results, at 1440 and 390 px in
  Scout and Analyst: 152 loads, 0 problems, 0 console errors, 0 external requests.

## v6.2: Set Pieces section (teams and players), goalkeepers' tactic fit hidden, filter threshold recorded, borderline label

### Set Pieces page (/set-pieces; no new models)

- New main-menu item SET PIECES between TRANSFER ROOM and RESULTS; clean path /set-pieces with ?tab=teams|players, season (default 2025-26),
  board, sort and filters in the URL, so a direct link or reload opens the same view. Endpoint /api/v6/setpieces?season= (app/v6.py) reads
  app/data/v6/setpieces.json, built by app/build_data_v6.py from the saved v6 outputs only: setpiece_teams.parquet, setpiece_team_matches.parquet
  (defending npxG per corner and per free kick = opponents' set-piece xG over opponents' corners / free kicks in the team's matches),
  setpiece_players.parquet and setpiece_summary.json.
- Header: what counts as a set piece (corners, free kicks, throw-ins into the box; penalties excluded), the seasons and last match date
  (2026-11-08), and the headline read from setpiece_summary.json: "Bottom-half teams get 26.9% of their chance quality (npxG) from set pieces
  vs 23.5% for top-half teams (+3.5 points, 90% range 1.7 to 5.2)."
- Teams: league table (set-piece npxG and goals for and against, per 90 and season totals; npxG per corner and per free kick, attacking and
  defending; share of goals and npxG from set pieces; a league rank for every column, 1 = best), sortable, top and bottom half marked, each
  row linking to the club's set-piece section; chart of set-piece npxG share against league position with both group averages; best attack /
  best defence top-5 cards. 2025-26: best attack Arsenal 0.55, Newcastle 0.47, Brentford 0.43, Leeds 0.42, Tottenham 0.39 npxG per 90;
  best defence Arsenal 0.14, Man City 0.23, Newcastle 0.24, Brentford 0.26, Brighton 0.27 conceded per 90.
- Players: Takers, Targets and Defenders (CB, GK, DM/CM) leaderboards, sortable, filtered by position, club, age and minutes (900+ by
  default), top 50 with "Show all"; each column shows reliable / noisy / count; a player shows only measures relevant to his position ("n/a"
  otherwise); rows link to the player's Set pieces tab. Fixed while building: setpiece_players.parquet keeps a player's latest club in every
  scope, so the page takes each season's club from the v3.1 units (e.g. Emiliano Martinez: Aston Villa in 2024-25 and 2025-26).
- Links: player Set pieces tab and club set-piece section have "See all set pieces" (players: the board for his position; clubs: Teams);
  the /models set-piece card links to the page. src/export_static.py exports /v6/setpieces for each season; app/screens_static.py adds the page.

### Tidy-ups

- **Goalkeepers' tactic fit hidden** on the player page, the Players table, the Transfer Room / bargains filter and club best-fit lists, with
  "Tactic fit isn't available for goalkeepers: too few distinct style measures to build a reliable profile." The values stay in
  data/v6/tactic_fit_a2.parquet.
- **"Fits tactic" threshold recorded:** config/v6_amendment_2_settings.json (settings 95fa520b…), fits_tactic_threshold 70 (= style
  correlation 0.4), labelled a user setting with its reason (on the amended scale 50 = unrelated); app/build_data_v6.py reads it with a
  hash check. Not a model rule; no output changed.
- **Borderline label** on the progressive-actions pressure list (Transfer Room, player Under pressure panel, /models card, report):
  "Borderline: reliability 0.43, just above the 0.4 threshold; a confirmatory test is pending."
- Report: new section "Where these results appear in the app" (Set Pieces page, goalkeepers' fit, the threshold) and the borderline sentence.

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 823 passed, 0 failed (7 min 29 s). New: tests/test_v62.py (13 tests:
  threshold config and its use; team table, ranks, defending rates, group averages and top-5 recomputed from the parquet files; headline from
  the summary file; player boards against the source and position relevance; filters; no raw values; route, endpoint and nav; static export;
  links; goalkeepers' fit hidden; borderline label; the browser pass). Changed: tests/test_app_v31.py nav order now includes SET PIECES
  (intended). A first full run had 1 failure (tests/test_app_v3.py: a JavaScript helper named `url(` read as a CSS url); renamed, the test
  is unchanged.
- **Hashes:** src/final_audit_hashes.py: registered rules 31/31 (new: config/v6_amendment_2_settings.json), amendments 5/5, registered
  outputs 1,307/1,307, references 22/22 (new: its reference to amendment 2), input snapshots 48,598/48,615 (the same 17 as before).
  0 frozen or model outputs changed.
- **Browser pass** (python app/screens_v62.py; reports/app_screens/v6_2/): /set-pieces Teams (two seasons) and Players (each board, all
  rows, a filtered view), each by direct URL and reload; Pickford (a goalkeeper), Saka, Arsenal's set pieces, the Players table with a
  goalkeeper tactic filter, Transfer Room, bargains, /models; plus clicks (sort, filters, reload, links) at 1440 px Scout; 1440 and 390 px,
  Scout and Analyst: 101 loads, 0 problems, 0 console errors, 0 external requests, 72 screenshots.

## v6.3: season-club fix, goalkeeper set-piece board, chart labelling, interactive charts across the app

### Season's club (v6 derived outputs only; no model output changed)

Every v6 output and page that attaches a club to a player-season was audited against the match lineups (data/positions/units.parquet,
one row per season, player and club). A mid-season mover is shown under the club where he played most minutes, with
"Also played for X (n min) that season."

| Output / page | Club source before | Fixed? |
|---|---|---|
| data/v6/setpiece_players.parquet (model output) | player's latest club in every scope (141 rows name a club he did not play for that season) | file unchanged; the app no longer takes the club from it |
| /set-pieces leaderboards | season's club from the units (v6.2) | movers now get the most-minutes club and the note |
| Club set-piece section: Best takers / targets | `team_id` of the set-piece file (latest club) | yes: only players with minutes for that club that season; movers noted ("figures cover all his clubs that season") |
| Players table / Transfer Room set-piece values (lists.json) | attached under the latest club key | yes: attached to every club the player played for that season |
| Low-block profiles on the player page | per stint, but the panel could pick a non-main stint | yes: main club, with the note |
| Tactic fit on the player page | per stint, same issue | yes: main club, with the note |
| Tactic fit / best fits on club pages | per stint (season club) | already correct |
| Finishing, clutch, pressure panels | pooled, no club attached; pressure performers use the club of his latest pooled season | already correct |
| Player header, club squad lists, Players table | season's club (v3 units) | already correct |
| Transfer Room cards | current club (by design, "club now") | unchanged, by design |
| Team set-piece, finishing and tactic aggregates (1.2) | match-time team ids (shots, team matches) | already correct |

Checks: Emiliano Martinez 2025-26 = Aston Villa on the player page, Set pieces tab, /set-pieces and the club pages (not on
Chelsea's lists); 2026-27 = Chelsea. Jorgen Strand Larsen 2025-26 = Wolves, "Also played for Crystal Palace (991 min) that season."
31 player-seasons are mid-season moves.

### Set Pieces page

- **Goalkeepers board** (new): claims and punches at set pieces (total and per 90), set-piece aerials won in his own box and clearances per 90;
  sortable, with the same filters; 40 goalkeepers in 2025-26. Goalkeepers left the Defenders board (now CB and DM/CM).
- **Labelling:** the headline states its sample ("2024-25 and 2025-26 pooled"); the reliance chart follows the season selector, states the
  season, teams and matches in its subtitle, puts that season's group averages in its legend and notes "The headline figure pools both seasons".
- **Share of npxG from set pieces, by season** (sum of set-piece npxG over sum of npxG per group):

| Season | Top half | Bottom half |
|---|---|---|
| 2024-25 | 21.7% | 23.2% |
| 2025-26 | 25.3% | 30.7% |
| 2026-27 (rounds 1-10) | 27.2% | 24.4% |
| 2024-25 and 2025-26 pooled (recomputed) | 23.5% | 26.9% |

  The pooled recomputation equals the headline from setpiece_summary.json (23.5% vs 26.9%, +3.5 points, 90% range 1.7 to 5.2).

### Interactive charts

- **One shared layer**, app/web/js/chart_interact.js (plain ES module, no library): every mark carries its tooltip content (name, club and
  season or sample, each plotted value with label and unit, rank, 90% range; Analyst view adds the exact value and n). Tooltip on hover, on tap
  (tap again or elsewhere closes; an "Open" link) and on the keyboard (Tab to the chart, arrow keys between marks, Enter/Space shows, Enter again
  opens, Escape closes); kept inside the viewport and off the pointer. Hover dims the other marks; line charts show a vertical guide with every
  series' value; click opens the player or team page ("Click to open"); legend items toggle their series (one stays on; keyboard too);
  every mark has an aria-label and visible focus, every chart a text summary. Event delegation: one set of document listeners.
- **Inventory:** tests/chart_inventory.json, 69 charts (65 on the public site; the 4 single-match charts need the raw event stream and stay in
  the local app). The Hub simulator has no plotted charts (number tiles), so none were added there. Every chart states its season or sample.
- **Tables:** rows highlight on hover and focus; column headers that name a measure show its plain meaning (app/web/js/meanings.js, generated
  from app/content/metric_labels.json and the set-piece labels).
- The match replay now draws the chosen possession whole (every action has a tooltip); Play animates it from the start.
- Report: the app section mentions the goalkeepers board, the season-club rule and the interactive charts.

### Final audit

- **Tests:** `python -m pytest -q -p no:cacheprovider tests` from a fresh process: 833 passed, 0 failed, 1 skipped (7 min 40 s; the
  skipped test reads the static-export interactivity results, written after the final commit). New: tests/test_v63.py (11 tests: Martinez
  2025-26 on every page; Best takers / targets only players who played for the club that season; every player-season club = most-minutes club,
  with the note for movers; Strand Larsen's club and note; goalkeepers only on the Goalkeepers board; headline sample and pooled check; the
  chart inventory points at real code; the interaction layer is local and wired, meanings cover the label map; chart files use data-ci; the
  browser results, local and static) and tests/chart_inventory.json. Changed older tests: tests/test_v62.py (Defenders board groups now
  CB and DM/CM, a Goalkeepers board, its claims total), tests/test_static_export.py (the same-text check accepts any all-equal count of 40 or
  more: v6.2 added pages, 46/46). app/screens_v62.py gained the v6.3 pages and an --out option. The first full runs had failures in the new
  browser test's own harness (legend lookup, click step), fixed in app/screens_v63.py; no app test was weakened.
- **Hashes:** src/final_audit_hashes.py: registered rules 31/31, amendments 5/5, registered outputs 1,307/1,307, references 22/22,
  input snapshots 48,598/48,615 (the same 17 as before). No file under data/v6 changed. 0 frozen or model outputs changed.
- **Browser passes** (local app): app/screens_v63.py (reports/app_screens/v6_3/): every inventory chart at 1440 and 390 px, Scout and
  Analyst, hovered, focused, Escape, legend toggled (mouse and keyboard), clicked through and reached with Tab, tooltip compared with the source
  file or endpoint where it has one, plus a touch check at 390 px: 69/69 charts, 75 loads, 0 problems, 0 console errors, 0 external requests,
  74 screenshots with an open tooltip. app/screens_v62.py rerun with the goalkeepers board, the Hub, Martinez's pages and the Aston Villa and
  Chelsea club pages (reports/app_screens/v6_3_pages/): 129 loads, 0 problems, 0 console errors, 0 external requests.

---

## v6.4: budget-aware recommendations, Full shortlist with Signing Score, why-recommended section

### Configs (committed before any band, list or score was computed: bbb9195)

| File | sha256 |
|---|---|
| config/club_budgets_v1.json | 00526ac6050498bc6e6e1e64d9282c797ae845053807113531fe493747e88d05 |
| config/signing_score_v1.json | 8aaed4ecf23ce80bf58f86825166bc20311acc3f6d91dfd8234c9c6c2d258861 |

Both hashes are recorded in config/v6_4_config_hashes.json; app/build_data_v64.py stops if either file changes, and tests/test_v64.py checks them.
Neither is a model or a verification rule: no frozen file or model output was changed (PAR, club value, OVR v3, key measures, the bargains file
and the v6 outputs are read only).

### Spending bands (every current club)

No club needed the fallback (every club had at least 6 squad values and wages); no override file exists, so every band is derived. The
template with each club's derived values is data/market/club_budgets_override_template.csv. Burnley, West Ham and Wolves are not in the 2026-27
league: they have no current squad, band or club value, and their club pages say so instead of showing lists.

| Rank | Club | League position (2026-27, round 10) | Values / wages used | P90 value | Fee ceiling | P90 weekly wage | Wage ceiling | Fee floor | Method |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Man City | 3 | 14 / 14 | £95.4m | £143.1m | £391,000 | £488,750 | £14.3m | derived |
| 2 | Chelsea | 5 | 11 / 11 | £89.0m | £133.5m | £220,000 | £275,000 | £13.4m | derived |
| 3 | Arsenal | 1 | 9 / 9 | £82.5m | £123.8m | £260,000 | £325,000 | £12.4m | derived |
| 4 | Liverpool | 4 | 10 / 10 | £64.6m | £97.0m | £350,100 | £437,625 | £9.7m | derived |
| 5 | Man Utd | 18 | 13 / 13 | £60.8m | £91.2m | £200,000 | £250,000 | £9.1m | derived |
| 6 | Bournemouth | 7 | 13 / 13 | £59.0m | £88.6m | £86,400 | £108,000 | £8.9m | derived |
| 7 | Tottenham | 11 | 13 / 13 | £58.5m | £87.8m | £228,000 | £285,000 | £8.8m | derived |
| 8 | Newcastle | 12 | 13 / 13 | £51.8m | £77.7m | £147,000 | £183,750 | – | derived |
| 9 | Nottingham Forest | 16 | 10 / 10 | £51.8m | £77.6m | £114,000 | £142,500 | – | derived |
| 10 | Everton | 6 | 11 / 10 | £49.9m | £74.9m | £198,000 | £247,500 | – | derived |
| 11 | Brentford | 8 | 14 / 14 | £45.9m | £68.9m | £78,400 | £98,000 | – | derived |
| 12 | Crystal Palace | 20 | 11 / 11 | £42.8m | £64.3m | £120,000 | £150,000 | – | derived |
| 13 | Brighton | 2 | 10 / 10 | £42.8m | £64.2m | £107,500 | £134,375 | – | derived |
| 14 | Sunderland | 19 | 13 / 13 | £41.8m | £62.7m | £88,600 | £110,750 | – | derived |
| 15 | Aston Villa | 10 | 9 / 9 | £40.8m | £61.2m | £134,000 | £167,500 | – | derived |
| 16 | Leeds | 9 | 8 / 8 | £34.4m | £51.6m | £73,800 | £92,250 | – | derived |
| 17 | Fulham | 15 | 11 / 11 | £30.3m | £45.5m | £100,000 | £125,000 | – | derived |
| 18 | Ipswich | 14 | 12 / 12 | £23.0m | £34.5m | £64,700 | £80,875 | – | derived (promoted: whole squad) |
| 19 | Coventry | 17 | 13 / 13 | £18.6m | £27.8m | £44,400 | £55,500 | – | derived (promoted: whole squad) |
| 20 | Hull | 13 | 11 / 11 | £18.4m | £27.6m | £38,000 | £47,500 | – | derived (promoted: whole squad) |

### What changed in the app

- **Club page, "Where to strengthen"** (same heading, cards and line formats): the three lists for each weakest position are now computed within
  the club's band (bargains by points per £10m, hidden gems = under-25s outside the big six by points added, most points added), each chip links to
  the player page with `?for=<club>`, a small "stretch" badge where it applies, "No affordable option for this position." when a list is empty, one
  added sentence and a "Full shortlist →" button.
- **/club/<id>/shortlist** (new): band, main tactic, the Signing Score line; all 7 position groups (three weakest first, marked, then by gap),
  top 3 cards (score, four component bars with tooltips, points with range, role and whose minutes, fee + wages = total, affordability, contract,
  age, tactic fit, one-line reason) and the full sortable table with age, budget, starter and contract filters, top 50 and "Show all"; every
  filter, the sort and "Show all" live in the URL. Analyst view adds formulas, raw values and sources.
- **Player page with `?for=<club>`**: one section at the top of Overview, "Why he's recommended for <Club>" (rule-built summary, Signing Score and
  bars, what he adds, where he improves them vs the players he'd replace, style fit, cost, risks and the standing caveats); back link to the club or
  the shortlist. Without `?for=` the page is unchanged.
- /models: the club value card carries the budget rule and the Signing Score; glossary: spending band, within budget, stretch, Signing Score.
  Technical report: section 11.10.
- New code: app/build_data_v64.py (bands and scores, app/data/v64/), app/v64.py (endpoints /api/v64/shortlist and /api/v64/why),
  app/web/js/pages/shortlist.js, app/checks_v64.py (Part 4), app/screens_v64.py (browser pass), tests/test_v64.py.

### Sense checks (Part 4)

reports/v6_4_sense_checks.md lists the band, dashboard lists and shortlist top 3 for Brentford, Man City, Arsenal and Sunderland, and the four
"why" sections. Man City: 0 candidates are neither a starter nor above its £14.3m fee floor; Jacob Murphy is not on any Man City list.
Murphy → Brentford: "Jacob Murphy would add about 1.9 points a season at Brentford as a rotation winger, mainly through chance creation
(shot-creating actions, xA) ... (fit 73). At about £9.1m including a year's wages he is within Brentford's budget. Caveats: age 31; 6 months left
on his contract; the minutes estimate is uncertain." All 2,840 recommended player × club pairs produce a summary and a score in both views.
Not possible: Burnley's hidden gem (Burnley is not in the 2026-27 league).

### Checks

- tests/test_v64.py: 19 passed (bands recomputed from the inputs, override replaces and is labelled, within/stretch boundaries, fee floor,
  eligibility of every recommended player, five hand-checked Signing Scores incl. a goalkeeper, shortlist order, summaries vs sources, no raw values,
  /models and glossary, the dashboard source vs bbb9195, the browser checks).
- Full suite from a fresh process: 853 passed, 0 failed (reports/final_audit/pytest_v64.txt). One earlier full run stalled idle (no CPU use for
  over 20 minutes, around the test_context tests that use joblib's process pool) and was stopped; the rerun passed in full.
- Older test changed: tests/test_market.py::test_app_with_and_without_market_data (club bargains now follow the v6.4 budget-aware list when
  app/data/v64 exists; the v3.3 tier rule is still checked without it).
- Browser pass (app/screens_v64.py, local, 1440 and 390 px, Scout and Analyst): 128 page loads, 0 problems, 0 console errors, 0 external requests,
  16 tooltips checked; screenshots in reports/app_screens/v6_4/.
- Static export (after d12df65): dist/ 2,296 files, 65,639,876 bytes; every club's shortlist and the why-recommended section for all 2,840
  recommended player × club pairs in both views (5,680 responses) are in the player and club bundles. Static pass (app/screens_static.py):
  672 loads, 0 problems, same text 46/46, 0 computed or bundle mismatches; v6.4 pass on the static site: 128 loads, 0 problems, 16 tooltips.
- src/final_audit_hashes.py: registered rules 31/31, amendments 5/5, outputs 1307/1307, references 22/22; the same 17 known input-snapshot
  mismatches as before (files rewritten by earlier versions).

## v6.5: shot maps and shot zones for players and teams (for and against)

### Config (committed alone before any table was computed: 7d180e2)

| File | sha256 |
|---|---|
| config/shot_zones_v1.json | 00ade297eab7a7eb791dbe5833846adbf272d5d384101ab6f6a537022fed6117 |

Recorded in config/v6_5_config_hashes.json (hash of the file with LF line endings); app/build_data_v65.py stops if it changes and
tests/test_v65.py checks it. Coordinates: src/parse.py converts Opta 0-100 to metres, x × 1.05 and y × 0.68 on 105 × 68, shooting team attacking
toward x = 105; y > 34 is the shooter's left. Seven zones (six-yard box, central box, left box, right box, edge central up to 25 m, outside
central, outside wide), inclusive boundaries go to the inner zone. Situations: open play, counter (the source's fast-break tag: available, so
kept), set piece (corner, indirect free kick, throw-in into the box: the v6 set-piece labels), direct free kick. Penalties are counted
separately. xG is xg-v1.2, read only. No frozen file or model output was changed.

### Data (app/build_data_v65.py → app/data/v65/, git-ignored)

- 21,890 non-penalty shots (2024-25, 2025-26, 2026-27 rounds 1-10 = the 100 matches in the data), 196 penalties counted separately.
- Totals equal the existing totals exactly (largest difference < 1e-13): 1,267 player-seasons vs xg-v1.2 player_season_xg (npxG and goals);
  702 players vs v6 finishing (development seasons and 2026-27); 60 team-seasons vs v6 finishing (shots, goals, npxG) and vs xg-v1.2
  team_season_xg; 1,720 team-matches vs xg-v1.2 team_match_xg (npxG for and against). Shots against summed over teams = shots for = 21,890.
- Per player-season (all positions; league = same positions v2 group, same season) and per team-season for and against (league = all teams):
  zone, situation and zone × situation tables with shots, goals, npxG, npxG per shot, conversion raw and shrunk (k = 30), shares of shots and
  goals and the league values; team values carry 90% match-bootstrap ranges (2,000 resamples, league held fixed).
- Summary lines (rules from the config): 111 lines over 60 team-seasons; 2 team-seasons show "No zone stands out from the league average this
  season." By rule: defence by zone 49, set-piece reliance 28, most dangerous zone 19, goals source 15.

### What changed in the app

- Player page, Overview: a "Shots" panel for every player with 1+ non-penalty shot (all positions): pitch with every shot (area = xG, filled =
  goal, outline colour = body part), zone grid coloured by npxG per shot vs the league zone average (diverging, labelled scale), zone table,
  situation split, filters (season, situation, foot / header, game state), tooltips with exact xG, outcome, zone, situation, body part, match,
  opponent and minute; clicking a zone highlights its shots and opens its sortable shot-by-shot list. The AM/W/ST shot map left the "Maps: where
  he acts" drawer, which keeps its other maps.
- Team page (Teams & styles) and club page: a "Shots" section with "Shots for" and "Shots against" tabs (same panel, plus the zone × situation
  table and the rule-based summary lines at the top; Analyst view adds the 90% ranges).
- Teams & styles: league view "Shot zones" (sortable table of every team's zone profile for or against, share of shots or npxG per shot, box
  share, goals from set pieces, summary lines) and the chart "Where each team's goals come from" (stacked by zone or situation; tooltips; click
  opens the team's Shots section).
- Players table: optional "shot-zone columns" (Box shot share, npxG per shot in the central box) for AM, W and ST.
- /models: card "Shot maps and zones"; glossary: shot zone, npxG per shot, conversion (noisy), shots against. Technical report: section
  "Shot maps and shot zones".
- New code: app/build_data_v65.py, app/v65.py (endpoints /api/v65/player, /team, /league, /players-cols, /models), app/web/js/pages/shots.js,
  app/checks_v65.py (Part 4), app/screens_v65.py (browser pass), tests/test_v65.py; static export rules for /v65/player (p bundle) and
  /v65/team (c bundle).

### Sense checks (Part 4)

reports/v6_5_sense_checks.md: zone and situation tables for Haaland, Saka, Bruno Fernandes, Senesi and Rice; Arsenal (for and against), Man City
(for), West Ham and Burnley (18th and 19th, for and against) with their summary lines; league zone averages for each season; the share of
non-penalty goals from six-yard-box set pieces for top-half vs bottom-half teams (2024-25 8.6% vs 7.8%, 2025-26 13.0% vs 14.4%, 2026-27 10.7% vs
9.6%).

Worth a look (rules applied as written):
- The defence rule has no minimum count, and a team with no (or almost no) shots against in a rare zone has a bootstrap range that excludes zero,
  so it can be picked: Arsenal 2025-26 "Concedes few shots from the outside wide area: 0.0 per match vs league 0.1".
- Zones with one or two shots get degenerate ranges (e.g. Man City 2025-26 outside wide, 1 shot); the 10-shot minimum keeps them out of the
  "most dangerous zone" line, and the goals-source rule needs 3 goals.
- Outside-wide shots convert well above their xG in every season (10-17% against about 0.03 npxG per shot, about 1% of shots); a small sample,
  possibly including crosses that went in.

### Checks

- tests/test_v65.py: 50 passed (config hash; 27 hand-checked boundary coordinates; zone of every shot from its coordinates; 3 hand-checked
  situations with their source qualifiers: Semenyo's counter v Liverpool, Szoboszlai's direct free kick v Arsenal, Muniz after a corner v
  Brighton; no penalties and v6 situation labels; xG equals xg-v1.2 exactly; totals vs xg-v1.2 and v6 finishing; zone, situation and cell sums;
  for = against of the opponents match by match; league averages; shrinkage; the browser's own aggregation code run in node against pandas for 5
  filter combinations; every summary line recomputed from its rule and table; ranges; API text without raw keys or empty values; /models card and
  glossary; pages wired; static rules; the shot list in the static build; the browser checks).
- Full suite from a fresh process: 903 passed, 0 failed (reports/final_audit/pytest_v65.txt). A first full run had 1 failure,
  test_v63::test_static_interactivity_every_public_chart, because its saved static results predated the updated chart inventory; dist/ was
  exported from the working tree and app/screens_v63.py --dist rerun (67/67 public charts pass), then the suite was rerun in full.
- Older test data changed: tests/chart_inventory.json (the "map-shots" entry replaced by the v6.5 charts shot-map-player, shot-map-for and
  goals-source). No older test function changed.
- Browser pass (app/screens_v65.py, local, 1440 and 390 px, Scout and Analyst): 72 checks, 0 problems, 0 console errors, 0 external requests;
  44 tooltips, of which 40 on shots, all showing the exact xg-v1.2 value; zone tables equal the saved tables; filters give the counted subsets;
  zone clicks list exactly the zone's shots; direct load and reload; 48 screenshots in reports/app_screens/v6_5/. v6.3 chart pass (local): 71/71
  charts interactive, 0 problems.
- src/final_audit_hashes.py before and after v6.5: registered rules 31/31, amendments 5/5, outputs 1307/1307, references 22/22; the same 17 known
  input-snapshot mismatches (identical summaries).
- Static export (after 2fd2911, the report rebuild): dist/ 2,305 files, 74,547,337 bytes (33,499 responses); every player's shot list
  (/v65/player) is in his player bundle and every team-season's shots for and against (/v65/team) in its club bundle. Static pass
  (app/screens_static.py): 672 loads, 0 problems, same text 46/46, 0 computed or bundle mismatches. v6.5 pass on the static site: 72 checks,
  0 problems, 40/40 shot tooltips with exact xG. v6.3 chart pass on the static site: 67/67 public charts, 0 problems.

## v6.6: summary-line thresholds (amendment 1, post-hoc) and an outside-wide note

### Amendment (committed alone before the amended lines were computed: 69d5806)

| File | sha256 |
|---|---|
| config/shot_zones_amendment_1.json (file, LF) | 822dc780110a7ea003bb3a16fee5fddd594df6ac28fcdd4d4df17af4324b982a |
| config/shot_zones_amendment_1.json [amendment] (settings_sha256) | 72b3ba7470d9d08dade0ed0454d9cb5b7c5c01e9a59b6ae7e307ced284885c2d |

Recorded in config/v6_6_config_hashes.json; the amendment uses the registered-amendment layout, so src/final_audit_hashes.py checks it
(registered rules 31 -> 32). Labelled POST-HOC: written after the v6.5 lines were seen and published, because v6.5 produced trivial lines
(e.g. Arsenal 2025-26 "Concedes few shots from the outside wide area: 0.0 per match vs league 0.1"). config/shot_zones_v1.json is unchanged.

Rule: a candidate must pass the v6.5 rule AND (a) at least 30 shots behind it (team shots in the zone; in the zone x situation cell for
goals source; for "few shots conceded" lines, league rate x team matches; set pieces per part, on the team's set-piece shots or, when below the
league share, league set-piece shot share x team shots) AND (b) a meaningful difference: at least 20% relative and at least 0.02 npxG per shot
(attack zone), 0.3 shots per match (defence zone) or 5 percentage points (goals source, set pieces). The v6.5 pick, order and 4-line maximum
then apply among eligible candidates. Unrounded values.

### Results (app/build_data_v66.py -> app/data/v66/, git-ignored; records in reports/v6_6/)

- The v6.5 rules re-applied to the saved v6.5 tables reproduce all 111 v6.5 lines (checked by the builder and tests/test_v66.py).
- Amended: 71 lines over 60 team-seasons. 40 removed, 11 changed (same rule, different zone or set-piece part), 0 added.
  By rule, v6.5 -> v6.6: most dangerous zone 19 -> 2, goals source 15 -> 6, defence by zone 49 -> 37, set pieces 28 -> 26.
  Team-seasons with no line 2 -> 9. Smallest number of shots behind any line: 31.
- Both versions kept: reports/v6_6/summary_lines_v65.json (v6.5 lines), reports/v6_6/summary_lines_v66.json, reports/v6_6/summary_lines.md
  (side by side for every team-season, plus the outside-wide table). app/data/v65 is unchanged; the API serves the amended lines
  (summary_v65 kept in /v65/team), with a rules line under the summary box.
- 2025-26: Arsenal "Concedes few shots from the six-yard box: 0.7 per match vs league 1.3"; "Set pieces: 18% of the npxG it concedes comes
  from set pieces vs league 28%". Man City: goals-source (49% vs 34%), outside-central defence (0.8 vs 1.3) and set pieces for (19% vs 28%) kept;
  "most dangerous zone: central box 0.15 vs 0.14" removed (+0.018, 14%) and the set-pieces-against part removed (22.2% vs 27.7%: 19.9% relative).
  West Ham: only "Concedes many shots from the six-yard box: 1.9 per match vs league 1.3" (the outside-central goals line had 29 shots behind it).
  Burnley: both lines kept.

### Outside-wide check (descriptive; xG unchanged)

16 non-penalty goals from 127 outside-wide shots (12.6%; 0.033 npxG per shot). 4 straight from a corner (DirectCorner: a cross that went in);
4 more struck from deep near the byline (OutOfBoxDeepLeft/Right; possible crosses, not confirmed by the data); 8 shots from the wide channel.
9 assisted, 0 by a pass tagged Cross. The shot qualifier vocabulary has no deflection tag, so deflections cannot be counted. Body part: right
foot 11, left foot 5; situation: open play 10, set piece 4, direct free kick 2. The zone table now carries: "Goals from wide areas outside the
box are rare and include crosses or deflections that went in; their conversion is not a reliable skill signal." (player and team panels).

### Checks

- tests/test_v66.py: 11 tests (lines only when the amended rule holds, rechecked independently from the tables; no line with fewer than 30
  shots behind it; v6.5 lines kept; API, note, static build, browser). Full suite from a fresh process: 913 passed, 0 failed, 1 skipped
  (the v6.6 static test, before dist/ was rebuilt) (reports/final_audit/pytest_v66.txt).
- src/final_audit_hashes.py before and after: registered rules 31/31 -> 32/32 (the amendment), amendments 5/5, outputs 1307/1307, references
  22/22; input snapshots: the same 17 known mismatches.
- Browser (local): app/screens_v66.py, Arsenal, Man City and West Ham on the team and club pages, direct URL with #shots and reload, 1440 and 390 px,
  Scout and Analyst, plus Haaland's panel: 52 loads, 604/604 checks, 0 console errors, 0 external requests. app/screens_v65.py rerun
  (summary check now against the served lines): 72 loads, 0 problems, 40/40 exact-xG tooltips.
- Static export (after f30a831, the final commit): dist/ 2,305 files, 74,642,517 bytes, 33,499 responses. General static pass
  (app/screens_static.py): 672 loads, 0 problems, same text 46/46, 0 computed or bundle mismatches. v6.6 pass on the static site: 52 loads,
  604/604 checks. v6.5 pass on the static site: 72 loads, 0 problems, 40/40 exact-xG tooltips. tests/test_v66.py static test: passed.

## v6.7: at another club - what he would add at each club, how the club plays, club role fit (every player x club)

### Config (committed alone before any result: c9c14de)

| File | sha256 |
|---|---|
| config/club_role_fit_v1.json (file, LF) | c0854c270ab60ade483ff01d91d461ea61c27aa0e08962e85397f4280646fdde |
| config/club_role_fit_v1.json [rules] (settings_sha256) | 674e01450201ab51ee2b795b55265478860d53070987e55a6d6cd6f6494f8da2 |

Recorded in config/v6_7_config_hashes.json; the config uses the registered-rules layout, so src/final_audit_hashes.py checks it (registered
rules 32 -> 33). Descriptive, labelled "Describes style, not quality or future performance."; no score, list, budget or Signing Score uses it.
Club role profile = minutes-weighted mean of the v6.1 style z-scores (v6.1 reference, group measure lists) of the club's 2026-27 depth-chart
players in the position group, each from his most recent full season (2025-26, else 2024-25) with 450+ minutes in that group; fewer than 2 ->
the club's 2025-26 players are added and labelled; still fewer than 2 -> no profile. Fit = 50 x (1 + r) (v6.1 shape_fit), 90% range from 200
resamples of his matches (seed 67). Bands: 70+ Strong style match, 55-69 Partial match, < 55 Different style. Measure: "matches" if same sign
and |difference| < 0.75, else "he does more" / "he does less". Current club: profile = his team-mates in that role.

### Results (app/build_data_v67.py -> app/data/v67/, git-ignored; checks in reports/v6_7/)

- 7,120 player x club records (356 players with a club value x 20 clubs). The copied v6.4 per-player facts equal all 2,840 saved v6.4
  candidates; Signing Scores and affordability are read from app/data/v64 (unchanged). Shortlist reasons: candidate 2,840, no estimated value
  2,828, beyond budget 832, current club 306, formation gap 250, below the fee floor 59, already in the squad 5. v6.4 has no "not an upgrade"
  rule, so that reason never occurs.
- Club role fit shown for 5,391 records: Strong style match 1,221 (22.6%), Partial match 1,124 (20.8%), Different style 3,046 (56.5%).
  Not shown for goalkeepers (v6.2 message), formation gaps, too few players behind a profile, or players with no 450-minute style unit.
- Named checks (reports/v6_7/checks.md; reported, not tuned): Saka -> Tottenham +6.5 (starter), fit 58 Partial (45-72); Chelsea +3.4
  (rotation), fit 73 Strong (62-82); Brentford +5.9, fit 28 Different (18-39), beyond budget. Rice -> Sunderland +4.1, fit 84 Strong (77-88),
  beyond budget; Man City +1.3, fit 46 Different (39-55). Wharton -> Arsenal fit 45 Different (39-50). Haaland -> Brentford fit 56 Partial (44-71).
  Wingers' profiles: Tottenham (Savio, Tel, Kudus 2025-26; Marmoush 2024-25) carry, take time on the ball, cross; Chelsea (Estevao, Neto)
  take time, carry, defend high; Brentford (Ouattara, Anthony, Schade) aerial and direct, rarely carry, play quickly.

### App

- Player page, "At another club": each club row is a button (aria-expanded; Enter/Space) that expands an inline panel; the badge is no longer
  a link; "Club page ->" at the right of each row and in the panel; one row open at a time, kept in the URL (?club=<id>), restored and scrolled
  to on load and reload. Scout: summary, score or shortlist line, how the club plays, fit verdict with suits/different lines, headline numbers.
  Analyst: all blocks, paired bars (75 + 8 z), z-scores, ranges, formulas, sources. "Open as a full section" -> /player/<id>?for=<club>, which
  gains the same "How <Club> play" and "Would his style suit it?" blocks. Table order unchanged; the "Only clubs that could afford him"
  toggle named in the brief does not exist on this tab, so there was nothing to keep.
- /models: "Club role fit (v6.7)" block on the tactic fit card; glossary entry. Report section 11.13.

### Checks

- tests/test_v67.py: 14 tests. Full suite from a fresh process: 927 passed, 0 failed, 1 skipped (the v6.7 static test, before dist/ was
  rebuilt) (reports/final_audit/pytest_v67.txt). No older test was changed (three failures in the first run were fixed in the code:
  a helper named url( in player.js, the static JS path rule for /v67, and the v6.4 ?for= line kept verbatim).
- src/final_audit_hashes.py before and after: registered rules 32/32 -> 33/33 (the new config), amendments 5/5, outputs 1307/1307,
  references 22/22; input snapshots: the same 17 known mismatches.
- Browser (local): app/screens_v67.py, Saka, Rice, Haaland, Raya (GK) and Murphy, three rows each opened by click, reload with ?club=, Enter/Space
  toggle, "Club page ->", tooltip in the panel, 1440 and 390 px, Scout and Analyst: 140 loads, 1,710/1,710 checks, 0 console errors,
  0 external requests; 20 screenshots in reports/app_screens/v6_7/. The player header overflows 390 px by 13 px in Analyst view on every
  tab (present before v6.7; not changed).
- Static export (after f8ab599, the final commit): dist/ 2,306 files, 83,465,748 bytes (74,642,517 at v6.6), 42,415 responses; each player's
  bundle holds his 20 club panels (/v67/player/<id>) and the ?for= section for every club. v6.7 pass on the static site (direct load and reload
  with ?club=, clicks, keyboard, tooltips): 140 loads, 1,710/1,710 checks, 0 console errors, 0 external requests. General static pass
  (app/screens_static.py): 672 loads, 0 problems, same text 46/46, 0 computed or bundle mismatches. tests/test_v67.py static test: passed.

## v6.8: panel clarity (tactic fit vs club role fit, Signing Score context, "Not ranked" wording) and a mobile header fix

Wording and layout only: no config, model output, score, rank, list or fit value changed; no new config.

### What changed

- Tactic fit vs club role fit line (app/v67.py `divergence`): in the "What <Player> would add to <Club>" panel and the ?for= section,
  when the rounded tactic fit for the club's main tactic (X) and the rounded club role fit (Y) differ by 20 or more, one line is added
  under the style block: "He fits how <Club> aim to play (<tactic> fit X) better|worse than he matches their current <position plural>
  (Y): he <difference 1> and <difference 2>." The two differences are his two biggest |z difference| measures from the club role
  profile that do not match it, worded with the phrases in config/club_role_fit_v1.json (unchanged). The brief's example wording
  ("presses higher and carries the ball less") was illustrative; the shown words come from the frozen config, so Saka -> Tottenham reads
  "(high-press 4-3-3 fit 94) better than he matches their current wingers (58): he presses high more and defends higher up."
  Lines shown in 2,425 of 7,120 player x club records (better 1,203, worse 1,222); none where either fit is not shown (goalkeepers,
  formation gaps, no profile).
- Signing Score context (app/v64.py `score_context`): every Signing Score carries "Rank <n> of <N> options for <Club>. Compared within
  this club's options; don't compare scores between clubs." Scout view: an (i) tooltip next to the score; Analyst view: visible text
  under it (shortlist top three, why-recommended section, club panels). Full shortlist table: each score cell has the sentence as a
  hover title in both views, and Analyst view adds one visible line above the table (one line per table rather than one per row).
- "Not on shortlist" wording: "no estimated value" -> "Not ranked: no estimated value available for this player."; other reasons unchanged.
- Mobile header: in Analyst view every player tab scrolled sideways at 360 and 390 px (page width 403-407 px). Causes: the header's
  "Summary rule" numbers list (dl.nums) forced its min-content width through the single-column .phead grid, and the Overview game-state
  table was not inside a scroll wrapper. Fix: `.phead` uses minmax(0, 1fr) under 980 px, dl.nums columns use minmax(0, ...) with
  wrapping labels, and the game-state table sits in .tw (scrolls inside its box).

### Checks

- tests/test_v68.py: 6 tests (divergence line appears only when the gap is >= 20 and names the two biggest differences, on 60 sampled
  players plus Saka and Rice; the named examples; score context on shortlist, why and panels; "Not ranked" wording; page code; browser
  pass). Full suite from a fresh process: 934 passed, 0 failed, 0 skipped (reports/final_audit/pytest_v68.txt). No older test changed.
- src/final_audit_hashes.py after the changes: registered rules 33/33, amendments 5/5, outputs 1307/1307, references 22/22; input
  snapshots: the same 17 known mismatches.
- Named lines (reported, not tuned): Saka -> Tottenham 94 vs 58 (better), Chelsea 94 vs 73 (better: "presses high more and gets into the
  box more"), Brentford 10 vs 28 and Arsenal 94 vs 80 (no line); Rice -> Sunderland 52 vs 84 (worse), Man City 64 vs 46 (no line);
  Haaland -> Brentford 21 vs 56 (worse); Wharton -> Arsenal 31 vs 45 (no line).
- Browser (local): app/screens_v68.py, Saka, Rice, Haaland, Raya (GK) and Murphy x 7 tabs at 360 and 390 px, Scout and Analyst (no
  horizontal scroll), then Saka/Tottenham, Saka/Chelsea and Rice/Sunderland panels at 360, 390 and 1440 px by direct load and reload:
  176 loads, 338/338 checks, 0 console errors, 0 external requests; 22 screenshots in reports/app_screens/v6_8/.
- Static export (after e2fa3c8, the final commit): dist/ 2,306 files, 83,741,865 bytes, 42,415 responses. v6.8 pass on the static site
  (same pages, widths and checks): 176 loads, 338/338 checks, 0 console errors, 0 external requests. General static pass
  (app/screens_static.py): 672 loads, 0 problems, same text 46/46, 0 computed or bundle mismatches. tests/test_v67.py, test_v68.py and
  test_static_export.py: 34 passed.

## Known limitations

- **System fit is not proven.** The tests found no reliable sign that a team's tactical system changes how much value a player adds. The best reading is that quality travels with the player and his value depends on the squad he joins. The v3 results that passed were on a sample already used, and their fresh-data tests have not run.
- **The minutes model is only as good as its baseline.** On 52 past transfers, predicting a player's minutes at a new club was about as good as assuming his minutes stay the same. Treat club values as rough.
- **Six clubs have formation gaps.** For six clubs the formation leaves no clean slot for some positions, so their club values for those positions rest on an approximation (shown on the page).
- **FootballTransfers estimates favour young players.** They value young players highly, so young players are less likely to appear as bargains.
- **Value data cover only 190 players.** Bargains rank only the 190 players with an estimated value. 151 players in the forecast pool have none and are not ranked.
- **Centre-back defending value is noisy.** Several defending measures for centre-backs do not repeat reliably from one half-season to the next, so the app hides or flags them.
- **Two tests are still pending.** The xG challenger (v1.2) and the PSxG v2 test wait for 2026-27 round 11 onwards. Until then, the app uses xG v1.2 on the strength of v1's test, and the goalkeeper panels use the baselines.
- **Score adjustment did not improve prediction.** The pre-registered test failed, so score-adjusted ratings are exploratory and raw ratings are the default.
- **Trailing-team shot and xG effects depend on method.** The regression finds a rise in a losing team's shots and npxG; the simple same-team check does not.
- **No player clearly changes once game state is accounted for.** After the false-discovery-rate correction (post-hoc), no player's shift survives.
- **Single manager changes cannot be judged.** Once match-to-match noise and the ratings' own uncertainty are counted, no style change is clear; four changes have too few matches to judge.
- **OVR is a descriptive rating.** Its weights are a design choice set before results, not estimated; it is not a prediction of value. Amendment 1 (v4.3) is post-hoc: written after the OVR v2 results, adopted per group by a rule fixed before it was computed.
- **OVR v3 (v5) is descriptive too.** Key measures, equal weights and the 75-centred scale are design choices set before results. A missing key measure is left out (amendment 1, post-hoc). Event data cannot see a defender's positioning, recovery pace or the danger he prevents before it becomes an action, so centre-backs on dominant teams (e.g. Saliba, van de Ven) can rate lower than their reputation.
- **Goalkeepers: shot-stopping isn't included.** Over one season, differences between keepers are smaller than the noise (the between-keeper variance of goals prevented is no larger than its noise in 2024-25 and 2025-26), so the shrinkage sets shot-stopping to 50 for every keeper. The rating covers distribution, claiming and errors; goals prevented is shown separately with its 90% range and "noisy over one season". Goalkeepers keep OVR v2 (amendment 1's split-half reliability was not estimable).
- **Centre-back ratings and team context.** OVR v2's aerial and box defending counted actions per 90, which favours defenders in deep teams. Amendment 1 (post-hoc, v4.3) uses only context-free defending measures and was adopted for centre-backs, but Saliba still rates 35 (Senesi 86), so his low rating is not only a volume effect.
- **The striker rating tracks overall value only loosely; use it alongside npxG and points above replacement.** Its rank correlation with PAR per 90 is 0.32 (2025-26), and its split-half reliability (0.50) is no better than the old rating's. Strikers keep OVR v2 (amendment 1's reliability, 0.56, was below 0.60).
- **Pressure performers rest on one measure.** After the post-hoc proportional check (amendment 2) only progressive actions keeps a list (7 players, reliability 0.43, just above the 0.4 bar); the app labels it borderline until a confirmatory test runs.
- **No tactic fit for goalkeepers.** Their style profile has too few distinct measures, so the app hides it (v6.2).
- **Tactic fit describes style shape only.** Goalkeeper fits bunch near 0 or 100 because they rest on four related passing measures.
- **v6 results are on the development seasons only.** Finishing and pressure confirmatory reruns wait for fresh matches (src/v6_confirmatory_guard.py). Clutch value repeats poorly (reliability 0.19) and is descriptive. The shot-creating-actions pressure verdict reflects volume (intercept–slope correlation at +1). Tactic fit and low-block profiles describe style, not performance; the counter 4-4-2 template uses the style-only fallback.
