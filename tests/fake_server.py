"""
試験用のサーバー(ネットにつながなくても試験できるように)。
本物と同じ形式で返す:
  /std/... /pale/... /relief/...       背景地図(無地の画像)
  /seamlessphoto/z/x/y.jpg              写真(0.01度ごとに赤い線。位置のずれを確かめる用)
  /dem_png/z/x/y.png                    標高タイル(架空の地形 terrain())
  /dem5a_png/...                        5m の標高タイル(一部の範囲だけ)
  POST /api/interpreter                 山名(Overpass API と同じ JSON)
使い方: python3 fake_server.py ポート番号
"""
import http.server
import io
import json
import re
import sys

import numpy as np
from PIL import Image

from terrain import terrain

PEAKS = [("主峰", 34.70108, 135.09303, "994"), ("東峰", 34.72864, 135.19392, "747"),
         ("裏山", 34.70000, 135.13500, None), ("西の丘", 34.69331, 135.06992, "568")]


def lonlat_grid(z, x, y):
    n = 2 ** z
    px = (np.arange(256) + 0.5) / 256
    lon = (x + px) / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + px) / n))))
    return np.meshgrid(lat, lon, indexing="ij")


def png(rgb, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").save(b, fmt)
    return b.getvalue()


def dem_png(z, x, y, fine):
    LA, LO = lonlat_grid(z, x, y)
    h = terrain(LA, LO)
    v = np.round(h * 100).astype(np.int64)
    v = np.where(v < 0, v + 2 ** 24, v)
    v = np.where(h < 0, 2 ** 23, v)                    # 海はデータなし
    if fine:
        inside = (LO > 135.08) & (LO < 135.12) & (LA > 34.69) & (LA < 34.71)
        if not inside.any():
            return None
        v = np.where(inside, v, 2 ** 23)
    return png(np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1))


def photo(z, x, y):
    LA, LO = lonlat_grid(z, x, y)
    h = terrain(LA, LO)
    rgb = np.stack([60 + h * 0.15, 120 + h * 0.05, 50 + 0 * h], -1)
    rgb[((LO * 100) % 1 < 0.06) | ((LA * 100) % 1 < 0.06)] = (230, 40, 40)
    rgb[h < 0] = (40, 80, 150)
    return png(rgb, "JPEG")


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, data, ctype="image/png"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        m = re.match(r"/(\w+)/(\d+)/(\d+)/(\d+)\.(png|jpg)", self.path)
        if not m:
            return self.send_error(404)
        lid, z, x, y, ext = m.groups()
        z, x, y = int(z), int(x), int(y)
        if lid == "dem5b_png":
            return self.send_error(404)
        if lid.startswith("dem"):
            data = dem_png(z, x, y, lid != "dem_png")
            return self._send(data) if data else self.send_error(404)
        if lid == "seamlessphoto":
            return self._send(photo(z, x, y), "image/jpeg")
        return self._send(png(np.full((256, 256, 3), 235)))

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        els = []
        for i, (name, lat, lon, ele) in enumerate(PEAKS):
            tags = {"natural": "peak", "name": name}
            if ele:
                tags["ele"] = ele
            els.append({"type": "node", "id": i, "lat": lat, "lon": lon, "tags": tags})
        self._send(json.dumps({"elements": els}).encode(), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
