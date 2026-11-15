"""Polite, cached fetcher for a single WhoScored match page.

Rules (see README): one request at a time, >=5 s between requests, descriptive
User-Agent, every response cached to data/raw/, a cached page is never fetched
again, and any block (403, 429, captcha, login wall) stops the run.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

MATCH_URL = ("https://www.whoscored.com/matches/1983850/live/"
             "england-premier-league-2026-27-manchester-united-aston-villa")
ROBOTS_URL = "https://www.whoscored.com/robots.txt"

USER_AGENT = ("tactical-platform research collector/0.1 "
              "(private research under written permission; one match; "
              "contact: project owner)")
MIN_DELAY_S = 5.0

BLOCK_MARKERS = ("captcha", "cf-challenge", "challenge-platform", "are you a robot",
                 "access denied", "incapsula", "please log in", "sign in to continue")


class Blocked(RuntimeError):
    pass


_last_request = 0.0


def cache_path(url: str) -> Path:
    p = urlparse(url)
    slug = (p.netloc + p.path).strip("/").replace("/", "_")[:120]
    h = hashlib.sha1(url.encode()).hexdigest()[:10]
    return RAW / f"{slug}_{h}.html"


def fetch(url: str) -> tuple[str, dict]:
    """Return (body, meta). Uses the cache if present; never re-downloads."""
    global _last_request
    path = cache_path(url)
    meta_path = path.with_suffix(".meta.json")
    if path.exists():
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        print(f"[cache] {url} -> {path.name}")
        return path.read_text(encoding="utf-8"), meta

    # Delay is enforced across runs too, via a timestamp file.
    stamp = RAW / ".last_request"
    last = max(_last_request, float(stamp.read_text()) if stamp.exists() else 0.0)
    wait = MIN_DELAY_S - (time.time() - last)
    if wait > 0:
        time.sleep(wait)
    print(f"[fetch] {url}")
    resp = requests.get(url, headers={"User-Agent": USER_AGENT,
                                      "Accept-Language": "en-GB,en;q=0.9"}, timeout=30)
    _last_request = time.time()
    RAW.mkdir(parents=True, exist_ok=True)
    stamp.write_text(str(_last_request))

    body = resp.text
    meta = {"url": url, "status": resp.status_code, "final_url": resp.url,
            "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_agent": USER_AGENT, "bytes": len(resp.content)}
    RAW.mkdir(parents=True, exist_ok=True)
    # Cache every response, including failures, so we never hit the same URL twice.
    path.write_text(body, encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2))

    if resp.status_code in (403, 429):
        raise Blocked(f"HTTP {resp.status_code} for {url}")
    low = body[:20000].lower()
    hit = [m for m in BLOCK_MARKERS if m in low]
    if hit and "matchCentreData" not in body:
        raise Blocked(f"possible block page ({hit}) for {url}")
    resp.raise_for_status()
    return body, meta


def check_robots(url: str) -> bool:
    body, _ = fetch(ROBOTS_URL)
    print("----- robots.txt -----")
    print(body)
    print("----------------------")
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(body.splitlines())
    ok_ua = rp.can_fetch(USER_AGENT, url)
    ok_any = rp.can_fetch("*", url)
    print(f"can_fetch(our UA)={ok_ua}  can_fetch('*')={ok_any}  "
          f"crawl_delay={rp.crawl_delay('*')}")
    return ok_ua


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots-only", action="store_true")
    ap.add_argument("--url", default=MATCH_URL)
    args = ap.parse_args()
    try:
        allowed = check_robots(args.url)
        if args.robots_only:
            return 0
        if not allowed:
            print("robots.txt disallows this URL for our UA; stopping.")
            return 2
        body, meta = fetch(args.url)
        print(f"ok: {len(body):,} chars, status={meta.get('status')}")
    except Blocked as e:
        print(f"BLOCKED: {e}. Stopping as per data-use rules.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
