"""Market values, contracts and wages (Part 2): template rows, the checker catches broken rows (and never edits the file), scoring refuses
without the EUR->GBP rate, tiers follow config/bargains.json, the app renders with and without market data. Fake market data lives only in
pytest's temporary folders, never in data/market/."""
import csv
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import bargains  # noqa: E402
import market_check as mc  # noqa: E402

have_template = pytest.mark.skipif(not mc.TEMPLATE.exists(), reason="run python src/market_check.py template")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(p, rs):
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=mc.COLUMNS)
        w.writeheader()
        w.writerows(rs)


@have_template
def test_template_rows_follow_the_rule():
    T = rows(mc.TEMPLATE)
    assert mc.TEMPLATE.read_bytes()[:3] == b"\xef\xbb\xbf"                     # BOM: opens in Excel
    assert list(T[0].keys()) == mc.COLUMNS
    ids = [int(r["player_id"]) for r in T]
    assert len(ids) == len(set(ids))
    P = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet")
    gems = pd.read_parquet(ROOT / "data" / "par_v2" / "diamonds_2025_26_v2.parquet")
    p1 = set(gems[gems.eligible].player_id.astype(int))
    top50 = set(P[P.season == "2025-26"].groupby("player_id").PAR.max().sort_values(ascending=False).head(50).index.astype(int))
    cur = P[P.season == "2026-27"].sort_values("minutes", ascending=False)
    p3 = set(cur.groupby(["team_id", "group"]).head(2).player_id.astype(int))
    assert set(ids) == p1 | top50 | p3 and len(T) == len(p1 | top50 | p3)
    pr = {int(r["player_id"]): int(r["priority"]) for r in T}
    assert all(pr[p] == 1 for p in p1) and all(pr[p] == 2 for p in top50 - p1) and all(pr[p] == 3 for p in p3 - p1 - top50)
    keys = [(int(r["priority"]), r["club"], r["player_name"]) for r in T]
    assert keys == sorted(keys)
    for r in T:
        assert all(r[c] == "" for c in mc.COLUMNS[8:])                           # value columns blank


@have_template
def test_check_catches_broken_rows_and_never_edits(tmp_path):
    T = rows(mc.TEMPLATE)
    good, bad = dict(T[0]), dict(T[1])
    good.update({"market_value": "25000000", "currency": "GBP", "value_source": "Transfermarkt", "value_date": "2026-11-30",
                 "contract_expiry": "2029-06-30", "weekly_wage": "60000", "wage_currency": "GBP", "wage_source": "Capology estimate"})
    bad.update({"market_value": "-5", "currency": "USD", "value_source": "", "value_date": "2099-01-01", "contract_expiry": "2030-02-30",
                "weekly_wage": "abc", "wage_currency": "EUR", "wage_source": ""})
    dup = dict(T[0])
    unknown = dict(T[2], player_id="999999999")
    f = tmp_path / "filled.csv"
    write(f, [good, bad, dup, unknown] + T[3:])
    h0 = sha(f)
    r = mc.validate(f, today=dt.date(2026, 12, 6))
    assert sha(f) == h0                                                          # read-only
    msgs = {(row, col) for row, col, _ in r["errors"]}
    for col in ("market_value", "currency", "value_source", "value_date", "contract_expiry", "weekly_wage", "wage_source"):
        assert (3, col) in msgs, col
    assert (4, "player_id") in msgs and (5, "player_id") in msgs                # duplicate, unknown
    assert not any(row == 2 for row, _, _ in r["errors"])                        # the good row passes
    # expiry before value date
    bad2 = dict(T[0], market_value="1000000", currency="EUR", value_source="x", value_date="2026-10-01", contract_expiry="2026-09-01")
    write(f, [bad2])
    r2 = mc.validate(f, today=dt.date(2026, 12, 6))
    # v3.2 (D4): an expiry on or before the value date is "contract date out of date": a warning (treated as unknown), not an error
    assert not r2["errors"] and any(c == "contract_expiry" and "contract date out of date" in m for _, c, m in r2["warnings"])
    # command line: exit 1 and every error printed
    write(f, [good, bad])
    out = subprocess.run([sys.executable, str(ROOT / "src" / "market_check.py"), "check", str(f)], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 1 and "error(s)" in out.stdout and "row 3, currency" in out.stdout and "blank by priority" in out.stdout
    assert sha(f) == sha(f)


def test_config_hash_and_rate_placeholder():
    body = bargains.config()
    # v3.2 (D1): the user set the rate (0.835, 2026-12-01); the placeholder is still refused
    assert body["user_settings"]["eur_to_gbp"] == 0.835 and body["user_settings"]["rate_date"] == "2026-12-01"
    assert bargains.rate(body) == (0.835, "2026-12-01")
    with pytest.raises(bargains.Refused):
        bargains.rate({**body, "user_settings": {"eur_to_gbp": "[RATE]", "rate_date": "[RATE DATE]"}})
    with pytest.raises(bargains.Refused):
        bargains.rate({**body, "user_settings": {"eur_to_gbp": "0.85", "rate_date": "not a date"}})
    assert bargains.rate({**body, "user_settings": {"eur_to_gbp": "0.85", "rate_date": "2026-12-01"}}) == (0.85, "2026-12-01")


@have_template
def test_scoring_refuses_without_rate_or_file(tmp_path):
    f = tmp_path / "market_values.csv"
    with pytest.raises(bargains.Refused):
        bargains.run(file=f, out=tmp_path / "out", archive=tmp_path / "arch")          # no file
    shutil.copy(mc.TEMPLATE, f)
    cfg = json.loads(bargains.CFG.read_text(encoding="utf-8"))                       # v3.2: the shipped config has the user's rate,
    cfg["user_settings"].update({"eur_to_gbp": "[RATE]", "rate_date": "[RATE DATE]"})  # so the unset case uses a copy
    c = tmp_path / "bargains.json"
    c.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(bargains.Refused, match="RATE"):
        bargains.run(file=f, out=tmp_path / "out", archive=tmp_path / "arch", cfg=c)   # rate not set
    assert not (tmp_path / "out").exists()


def fake_market(tmp_path, n=40):
    """A filled copy in a temporary folder: made-up values for testing only."""
    T = rows(mc.TEMPLATE)
    pool = set(pd.read_parquet(ROOT / "data" / "par" / "diamonds_pool_2025_26.parquet").player_id.astype(int))
    k = 0
    for r in T:
        if int(r["player_id"]) in pool and k < n:
            r.update({"market_value": str(5_000_000 + 3_000_000 * k), "currency": "EUR" if k % 3 == 0 else "GBP", "value_source": "TEST ONLY",
                      "value_date": "2026-11-30", "contract_expiry": "2027-12-31" if k % 4 == 0 else "2030-06-30"})
            if k % 2 == 0:
                r.update({"weekly_wage": "50000", "wage_currency": "GBP", "wage_source": "TEST ONLY estimate"})
            k += 1
    f = tmp_path / "market_values.csv"
    write(f, T)
    cfg = json.loads(bargains.CFG.read_text(encoding="utf-8"))
    cfg["user_settings"].update({"eur_to_gbp": "0.85", "rate_date": "2026-12-01"})
    c = tmp_path / "bargains.json"
    c.write_text(json.dumps(cfg), encoding="utf-8")
    return f, c


@have_template
def test_tiers_follow_rules(tmp_path):
    f, c = fake_market(tmp_path)
    res = bargains.run(file=f, out=tmp_path / "out", archive=tmp_path / "arch", cfg=c, today=dt.date(2026, 12, 6))
    P = res["players"]
    q25, q75 = res["quartiles"]["q25"], res["quartiles"]["q75"]
    for e in P.values():
        if "market_value_gbp" not in e:
            continue
        assert e["market_value_gbp"] == pytest.approx(e["market_value"] * (0.85 if e["currency"] == "EUR" else 1))
        if "par38" not in e:
            assert "tier" not in e
            continue
        assert e["value_for_money"] == pytest.approx(e["par38"] / (e["market_value_gbp"] / 1e7))
        if e["par38"] <= 0:
            assert e["tier"] == "Not recommended on performance"
        elif e["value_for_money"] <= q25 or e["market_value_gbp"] > 80e6:
            assert e["tier"] == "Premium"
        elif e["value_for_money"] >= q75 and e["market_value_gbp"] <= 40e6:
            assert e["tier"] == "Bargain"
        else:
            assert e["tier"] == "Fair price"
        if "contract_months" in e:
            assert e["expiring"] == (e["contract_months"] <= 18)
        if "annual_wage_gbp" in e:
            assert e["annual_wage_gbp"] == pytest.approx(50000 * 52) and e["wage_label"] == "estimate"
    # a second run archives the previous copy with hashes
    bargains.run(file=f, out=tmp_path / "out", archive=tmp_path / "arch", cfg=c, today=dt.date(2026, 12, 6))
    arch = list((tmp_path / "arch").iterdir())
    assert len(arch) == 1 and json.loads((arch[0] / "hashes.json").read_text())["bargains.json"] == sha(arch[0] / "bargains.json")


@have_template
def test_app_with_and_without_market_data(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server
    import v3
    c = TestClient(server.app)
    monkeypatch.setattr(v3, "MARKET_DIR", tmp_path / "none")
    B = c.get("/api/v3/bargains").json()
    assert B["status"] == "waiting" and B["message"] == "Waiting for market values" and B["verdict"] == "DESCRIPTIVE"
    T = c.get("/api/v3/transfer").json()
    assert T["title"] == "Hidden gems (by performance)" and T["list_note"] == v3.GEMS_NOTE
    assert all(r["price_note"] == v3.GEMS_NOTE and r["market"]["status"] == "missing" for r in T["rows"])
    assert c.get("/api/v3/player/123761").json()["market"]["scout"] == "Value not available."      # v3.2 (D6) label
    # with (made-up, temporary) market data
    f, cfg = fake_market(tmp_path)
    out = tmp_path / "market"
    res = bargains.run(file=f, out=out, archive=tmp_path / "arch", cfg=cfg, today=dt.date(2026, 12, 6))
    monkeypatch.setattr(v3, "MARKET_DIR", out)
    B = c.get("/api/v3/bargains").json()
    assert B["status"] == "ready" and len(B["rows"]) > 0 and B["tiers"] == res["tiers_total"]       # v3.3: default = total cost (fee + wages)
    assert c.get("/api/v3/bargains?wages=0").json()["tiers"] == res["tiers"]                       # wages off = the registered fee-only tiers
    r0 = B["rows"][0]
    assert r0["market"]["value_source"] == "TEST ONLY" and "for every £10m" in r0["scout"]
    pid = r0["player_id"]
    X = c.get(f"/api/v3/player/{pid}").json()
    assert X["market"]["status"] == "entered" and "Estimated value (TEST ONLY): " in X["market"]["scout"] and "(2026-11-30)" in X["market"]["scout"]
    S = c.get("/api/v3/simulate", params={"player": pid, "club": 13 if X.get("team_id") != 13 else 15}).json()
    assert S["market"]["status"] == "entered"
    T = c.get("/api/v3/transfer").json()
    for r in T["rows"]:
        assert (r["price_note"] is None) == (str(r["player_id"]) in res["players"] and "market_value_gbp" in res["players"][str(r["player_id"])])
    import v64
    for tid in (13, 31, 167):
        C = c.get(f"/api/v3/club/{tid}").json()
        for w in C["strengthen"]:
            for b in w["bargains"]:
                assert b["team"] != C["team"]
                if v64.data() is None:                                        # v3.3 rule: the 'Bargain' tier of the market file
                    assert res["players"][str(b["player_id"])]["tier"] == "Bargain"
                else:                                                         # v6.4: the club's budget-aware list (app/data/v64), by points per £10m
                    sec = next(s for s in v64.club_data(tid)["sections"] if s["group"] == w["group"])
                    assert [x["player_id"] for x in w["bargains"]] == sec["lists"]["bargains"]
