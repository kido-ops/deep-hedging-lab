"""Serve site/ locally with caching disabled (handy while editing): python scripts/serve.py [port]"""
import functools
import http.server
import sys
from pathlib import Path


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 5217
site = Path(__file__).resolve().parents[1] / "site"
handler = functools.partial(NoCache, directory=str(site))
print(f"serving {site} at http://localhost:{port}", flush=True)
http.server.ThreadingHTTPServer(("", port), handler).serve_forever()
