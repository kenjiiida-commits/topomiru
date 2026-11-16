"""
鳥瞰図の地面に貼る画像(航空写真・地図)を、地理院タイルから作る。
3D用の地形(緯度経度で等間隔のマス目)の各マスの色を、タイル画像から拾ってくる。
タイルは2D地図の背景と同じ場所(~/.cache/topomiru/tiles)に保存して使い回す。
"""

import math
import os
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import demtiles
import tiles as maptiles

# 地面の種類: (表示名, タイルID, 拡張子, 最大ズーム)。None は段彩
GROUNDS = [("段彩", None, None, None),
           ("写真", "seamlessphoto", "jpg", 18),
           ("標準地図", "std", "png", 18),
           ("淡色地図", "pale", "png", 18)]
GROUND_NAMES = [g[0] for g in GROUNDS]
CREDIT = "写真・地図：国土地理院（地理院タイル）"
MAX_TILES = 400

_lock = threading.Lock()
_memory = {}            # (lid, z, x, y) -> RGB配列 または None
MEMORY_KEEP = 500


def ground_info(name):
    return next((g for g in GROUNDS if g[0] == name), GROUNDS[0])


def _fetch_rgb(lid, ext, z, x, y, ua):
    key = (lid, z, x, y)
    with _lock:
        if key in _memory:
            return _memory[key]
    path = os.path.join(maptiles.CACHE_DIR, lid, str(z), str(x), f"{y}.{ext}")
    data = None
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
    else:
        req = urllib.request.Request(f"{maptiles.BASE_URL}/{lid}/{z}/{x}/{y}.{ext}",
                                     headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        except urllib.error.HTTPError:
            data = None
        except (urllib.error.URLError, OSError):
            data = None
    rgb = None
    if data:
        from PySide6.QtGui import QImage
        img = QImage.fromData(data)
        if not img.isNull():
            img = img.convertToFormat(QImage.Format_RGB888)
            w, h = img.width(), img.height()
            a = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.bytesPerLine() * h)
            rgb = a.reshape(h, img.bytesPerLine())[:, :w * 3].reshape(h, w, 3).copy()
    with _lock:
        _memory[key] = rgb
        while len(_memory) > MEMORY_KEEP:
            _memory.pop(next(iter(_memory)))
    return rgb


def ground_colors(mosaic, name, ua, fallback):
    """地形のマス目(mosaic)に合わせた地面の色(高さ×幅×3, uint8)を返す。
    取れなかった所は fallback(段彩の色)を使う。"""
    _label, lid, ext, zmax = ground_info(name)
    if lid is None:
        return fallback
    ny, nx = mosaic.elev.shape
    lat_c = (mosaic.lat_n + mosaic.lat_s) / 2
    cell = min(mosaic.cell_size_m())
    z = min(zmax, demtiles.zoom_for_cell(cell, lat_c, max_zoom=zmax))
    bbox = (mosaic.lon_w, mosaic.lat_s, mosaic.lon_e, mosaic.lat_n)
    while z > 5 and demtiles.tile_count(bbox, z) > MAX_TILES:
        z -= 1
    xs, ys = demtiles.tile_range(bbox, z)
    x0, y0 = xs.start, ys.start
    W, H = len(xs) * 256, len(ys) * 256
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    have = np.zeros((len(ys), len(xs)), dtype=bool)

    def work(xy):
        x, y = xy
        return x, y, _fetch_rgb(lid, ext, z, x, y, ua)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for x, y, rgb in pool.map(work, [(x, y) for y in ys for x in xs]):
            if rgb is not None and rgb.shape[:2] == (256, 256):
                canvas[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = rgb
                have[y - y0, x - x0] = True
    if not have.any():
        return fallback

    # 各マスの中心が、つなげたタイル画像のどのピクセルに当たるか(列は経度だけ、行は緯度だけで決まる)
    lons = mosaic.lon_w + (np.arange(nx) + 0.5) * mosaic.dlon
    lats = mosaic.lat_n - (np.arange(ny) + 0.5) * mosaic.dlat
    n = 2 ** z
    px = ((lons + 180.0) / 360.0 * n - x0) * 256
    s = np.sin(np.radians(lats))
    py = ((0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n - y0) * 256
    ci = np.clip(px.astype(int), 0, W - 1)
    ri = np.clip(py.astype(int), 0, H - 1)
    out = canvas[np.ix_(ri, ci)]
    ok = have[np.ix_(ri // 256, ci // 256)]
    out[~ok] = fallback[~ok]
    return out


def shade(colors, shade_map, strength=0.55):
    """写真に地形の陰影をうっすら重ねる"""
    flat = math.sin(math.radians(45.0))
    k = 1.0 + strength * (shade_map - flat)
    return np.clip(colors.astype(np.float32) * k[..., None], 0, 255).astype(np.uint8)
