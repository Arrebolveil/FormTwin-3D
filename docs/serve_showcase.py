#!/usr/bin/env python3
"""One-line local HTTP server for the FormTwin-3D Offline Interactive 3D Showcase."""
import functools
import http.server
import mimetypes
import socket
import webbrowser
from pathlib import Path

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/stl", ".stl")

ROOT = Path(__file__).resolve().parent

def pick_port(preferred: int = 8088) -> int:
    for port in (preferred, 8089, 8090, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8088

if __name__ == "__main__":
    port = pick_port(8088)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"FormTwin-3D Static 3D Showcase running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
