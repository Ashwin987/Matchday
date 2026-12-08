"""Final audit (v3.4, M2): every registered hash re-checked against the files as they are now. Read-only; writes only
reports/final_audit/hashes.json and reports/final_audit/hashes.csv.

    python src/final_audit_hashes.py

1. config/*.json: settings_sha256 = sha256 of the canonical JSON of the hashed section (rules / registration / amendment);
   amendment_N_sha256 = sha256 of amendment_N; every other *_sha256 field must equal a known settings hash or the sha256 of a manifest file.
2. Hash manifests (frozen_hashes, output_hashes, export_hashes, *_file_hashes): every listed file re-hashed.
   frozen / output / export manifests are registered model outputs (must match). prior_*/v1_*/xg_file_hashes are snapshots of INPUTS taken
   before a step ran (a later, recorded rebuild can change them); they are reported separately.
3. Labelled updates (config/hash_updates/*.json, committed): a registered-output mismatch passes only if the record lists that manifest,
   the exact file path and the file's exact current sha256, with a reason and a date. Any other mismatch still fails.
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_audit"


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha_file(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifests():
    for p in sorted(ROOT.glob("data/**/*.json")):
        n = p.name
        if "hashes" in n and "app_screens" not in str(p):
            yield p


def kind(p: Path) -> str:
    n = p.name
    if n.startswith(("frozen_hashes", "output_hashes", "export_hashes")):
        return "registered output"
    return "input snapshot"


UPDATES = ROOT / "config" / "hash_updates"
HEX = set("0123456789abcdef")


def load_updates(folder: Path = UPDATES) -> dict:
    """Labelled hash updates (v4, tightened in v4.1). Each record in config/hash_updates/*.json (committed) lists files by exact path with
    their exact new sha256, a reason and a date, and names the manifest it updates. A malformed record raises ValueError: it never
    silently widens what is accepted."""
    upd = {}
    for p in sorted(Path(folder).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        man = d.get("updates_manifest")
        if not isinstance(man, str) or not man:
            raise ValueError(f"{p.name}: missing updates_manifest")
        files = d.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"{p.name}: files must be a non-empty list")
        for e in files:
            path, h, why, date = (e.get(k) if isinstance(e, dict) else None for k in ("path", "sha256", "reason", "date"))
            if not isinstance(path, str) or not path or "*" in path:
                raise ValueError(f"{p.name}: each entry needs an exact path")
            if not isinstance(h, str) or len(h) != 64 or not set(h) <= HEX:
                raise ValueError(f"{p.name}: {path}: sha256 must be 64 lower-case hex characters")
            if not isinstance(why, str) or not why.strip():
                raise ValueError(f"{p.name}: {path}: reason missing")
            if not isinstance(date, str) or len(date) != 10 or date[4] != "-" or date[7] != "-":
                raise ValueError(f"{p.name}: {path}: date must be YYYY-MM-DD")
            if (man, path) in upd:
                raise ValueError(f"{p.name}: {path} listed twice")
            upd[(man, path)] = {"sha256": h, "reason": why, "date": date, "record": p.name}
    return upd


def apply_updates(rows: list, upd: dict) -> list:
    """Accept a registered-output mismatch only when (manifest, exact path) is listed AND the file's current hash equals the listed
    sha256. Every other mismatch stays a failure. Accepted rows are kept and marked, never dropped."""
    for r in rows:
        e = upd.get((r.get("group"), r.get("file")))
        if not r["ok"] and r["kind"] == "registered output" and e and r["actual"] is not None and r["actual"] == e["sha256"]:
            r["ok"] = True
            r["note"] = f"labelled update config/hash_updates/{e['record']} ({e['date']}): {e['reason']}"
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    known = {}
    # configs
    for p in sorted((ROOT / "config").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "settings_sha256" in d:
            sec = next((k for k in ("rules", "registration", "amendment") if k in d), None)
            got = hashlib.sha256(canon(d[sec])).hexdigest() if sec else None
            rows.append({"group": "config settings", "file": f"{p.relative_to(ROOT).as_posix()} [{sec}]", "expected": d["settings_sha256"], "actual": got,
                         "ok": got == d["settings_sha256"], "kind": "registered rules"})
            known[d["settings_sha256"]] = p.name
        for k, v in d.items():
            if k.startswith("amendment_") and k.endswith("_sha256"):
                sec = k[: -len("_sha256")]
                got = hashlib.sha256(canon(d[sec])).hexdigest() if sec in d else None
                rows.append({"group": "config amendment", "file": f"{p.relative_to(ROOT).as_posix()} [{sec}]", "expected": v, "actual": got, "ok": got == v,
                             "kind": "registered amendment"})
                known[v] = f"{p.name}:{sec}"
    mani = {}
    for p in manifests():
        mani[sha_file(p)] = p.relative_to(ROOT).as_posix()
    for p in sorted(ROOT.glob("data/**/*.json")):                       # manifests record manifest_sha256 = sha256(json.dumps(files, sort_keys=True))
        if "app_screens" in str(p):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:                                                # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if isinstance(d.get("files"), dict):
            h = hashlib.sha256(json.dumps(d["files"], sort_keys=True).encode()).hexdigest()
            mani[h] = f"{rel} (files)"
            if "manifest_sha256" in d:
                rows.append({"group": "manifest self-hash", "file": rel, "expected": d["manifest_sha256"], "actual": h, "ok": h == d["manifest_sha256"],
                             "kind": "registered output"})
        if p.name == "settings.json":                                   # e.g. data/roles/settings.json -> settings.sha256 (json.dumps sort_keys)
            h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
            known.setdefault(h, f"{rel} (sorted JSON)")
            side = p.with_name("settings.sha256")
            if side.exists():
                exp = side.read_text(encoding="utf-8").strip()
                act = h if h == exp else sha_file(p)                        # two schemes in use: sorted JSON (roles) or the file's bytes
                rows.append({"group": "settings file", "file": rel, "expected": exp, "actual": act, "ok": act == exp, "kind": "registered rules"})
        if isinstance(d.get("settings_sha256"), str):
            known.setdefault(d["settings_sha256"], f"{rel} (settings_sha256)")
        mani.setdefault(sha_file(p), rel)
    # cross references inside configs (any nesting)
    def walk(o, path, cfg):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and k.endswith("_sha256") and k != "settings_sha256" and not (k.startswith("amendment_") and path == ""):
                    hit = known.get(v) or mani.get(v)
                    rows.append({"group": "config reference", "file": f"{cfg} [{path + k}]", "expected": v, "actual": v if hit else None, "ok": bool(hit),
                                 "kind": f"reference -> {hit or 'not found among config settings or manifest files'}"})
                else:
                    walk(v, f"{path}{k}/", cfg)
    for p in sorted((ROOT / "config").glob("*.json")):
        walk(json.loads(p.read_text(encoding="utf-8")), "", p.relative_to(ROOT).as_posix())
    # manifests
    for p in manifests():
        d = json.loads(p.read_text(encoding="utf-8"))
        files = d.get("files", d) if isinstance(d, dict) else {}
        for f, exp in files.items():
            if not isinstance(exp, str) or len(exp) != 64:
                continue
            got = sha_file(ROOT / f)
            rows.append({"group": p.relative_to(ROOT).as_posix(), "file": f, "expected": exp, "actual": got, "ok": got == exp, "kind": kind(p)})
    apply_updates(rows, load_updates())
    with open(OUT / "hashes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "file", "kind", "expected", "actual", "ok", "note"])
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for r in rows:
        s = summ.setdefault(r["kind"].split(" ->")[0], {"n": 0, "ok": 0})
        s["n"] += 1
        s["ok"] += r["ok"]
    bad = [r for r in rows if not r["ok"]]
    (OUT / "hashes.json").write_text(json.dumps({"summary": summ, "mismatches": bad}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summ, indent=1))
    for r in bad[:60]:
        print("MISMATCH", r["kind"], r["group"], r["file"], (r["expected"] or "")[:12], (r["actual"] or "missing")[:12])


if __name__ == "__main__":
    main()
