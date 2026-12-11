"""Serve dist/ (src/export_static.py) on 127.0.0.1 with the same rules as dist/vercel.json, for the local checks before a deploy.

    python src/serve_static.py [--dir dist] [--port 8790]

Rules (as on the host): an existing file is served as itself; /report -> report.html; any other path outside /api/, /web/ and /media/
-> index.html (the app routes it); a missing file under those three -> 404. Bound to 127.0.0.1 only. No network.
"""
import argparse
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
TYPES = {".gz": "application/gzip", ".json": "application/json; charset=utf-8", ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".pdf": "application/pdf", ".mp4": "video/mp4", ".md": "text/plain; charset=utf-8", ".png": "image/png",
         ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8"}
FILE_ONLY = ("/api/", "/web/", "/media/")


def resolve(dist: Path, path: str) -> Path | None:
    """the file the host would serve for this URL path, or None (404)"""
    p = unquote(path)
    f = (dist / p.lstrip("/")).resolve()
    if dist.resolve() not in f.parents and f != dist.resolve():
        return None
    if f.is_file():
        return f
    if p == "/report":
        return dist / "report.html"
    if p.startswith(FILE_ONLY):
        return None
    return dist / "index.html"


def handler(dist: Path):
    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            f = resolve(dist, urlsplit(self.path).path)
            if f is None:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"404")
                return
            b = f.read_bytes()
            ct = "text/plain; charset=utf-8" if "/api/model-cards/" in self.path else TYPES.get(f.suffix, "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(b)

        def do_HEAD(self):
            self.do_GET()
    return H


def serve(dist: Path, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), handler(dist))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "dist"))
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    s = serve(Path(a.dir), a.port)
    print(f"serving {a.dir} on http://127.0.0.1:{a.port}", file=sys.stderr, flush=True)
    s.serve_forever()
