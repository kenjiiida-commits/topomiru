"""
地理院の標高タイル(PNG形式)をネットから取得して、zipの標高データと同じ形(DemTile)にする。

標高タイル: 256×256 の画像に標高を色で記録したもの。
  x = R×65536 + G×256 + B
  x < 2^23  → 標高 = x × 0.01 m
  x = 2^23  → データなし
  x > 2^23  → 標高 = (x − 2^24) × 0.01 m
取得したタイルは ~/.cache/topomiru/demtiles に保存して再利用する。
"""

import math
import os
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import dem_reader
from dem_reader import DemTile, KIND_LAND, KIND_NODATA, KIND_SEA

BASE_URL = os.environ.get("TOPOMIRU_TILE_BASE", "https://cyberjapandata.gsi.go.jp/xyz")
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "topomiru", "demtiles")
CREDIT = "標高：国土地理院（標高タイル）"

# (ID, ズーム, 表示名)。10m は全国、5m はある所だけ
BASE_LAYER = ("dem_png", 14, "10mメッシュ（標高タイル）")
FINE_LAYERS = [("dem5a_png", 15, "5mメッシュ（標高タイル）"), ("dem5b_png", 15, "5mメッシュ（標高タイル）")]
MAX_TILES = 900                  # 一度に取得するタイルの上限

_memory = OrderedDict()          # 解読済みタイル (layer, z, x, y) -> DemTile / None
_memory_lock = threading.Lock()
MEMORY_KEEP = 700


class NotAvailable(Exception):
    pass


# ---------- タイル番号と緯度経度 ----------
def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(max(-85.0, min(85.0, lat))))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def tile_lat(y, z):
    n = math.pi * (1 - 2 * y / 2 ** z)
    return math.degrees(math.atan(math.sinh(n)))


def tile_range(bbox, z):
    w, s, e, n = bbox
    x0, y0 = lonlat_to_tile(w, n, z)
    x1, y1 = lonlat_to_tile(e, s, z)
    return range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)


def tile_count(bbox, z):
    xs, ys = tile_range(bbox, z)
    return len(xs) * len(ys)


def pixel_size_m(z, lat):
    """ズーム z の1ピクセルの大きさ(m)"""
    return 40075016.7 * math.cos(math.radians(lat)) / (256 * 2 ** z)


def zoom_for_cell(cell_m, lat, max_zoom=15):
    """1マス cell_m で足りる一番粗いズーム"""
    for z in range(8, max_zoom + 1):
        if pixel_size_m(z, lat) <= cell_m * 1.25:
            return z
    return max_zoom


# ---------- 取得と解読 ----------
def decode_png(data):
    """PNGの中身から標高(256×256, データなしは NaN)を作る"""
    from PySide6.QtGui import QImage
    img = QImage.fromData(data)
    if img.isNull():
        raise ValueError("画像として読めません")
    img = img.convertToFormat(QImage.Format_RGB888)
    w, h = img.width(), img.height()
    arr = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.bytesPerLine() * h)
    arr = arr.reshape(h, img.bytesPerLine())[:, :w * 3].reshape(h, w, 3).astype(np.int64)
    x = (arr[..., 0] << 16) | (arr[..., 1] << 8) | arr[..., 2]
    elev = np.where(x < 2 ** 23, x, x - 2 ** 24).astype(np.float64) * 0.01
    elev[x == 2 ** 23] = np.nan
    return elev.astype(np.float32)


def _fetch(layer, z, x, y, user_agent):
    """PNGを取ってくる(保存済みならそれ)。その場所にない(404)なら None"""
    path = os.path.join(CACHE_DIR, layer, str(z), str(x), f"{y}.png")
    miss = path + ".none"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    if os.path.exists(miss):
        return None
    url = f"{BASE_URL}/{layer}/{z}/{x}/{y}.png"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            try:
                os.makedirs(os.path.dirname(miss), exist_ok=True)
                open(miss, "w").close()
            except OSError:
                pass
            return None
        raise NotAvailable(f"HTTP {e.code}")
    except (urllib.error.URLError, OSError) as e:
        raise NotAvailable(str(getattr(e, "reason", e)))
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    except OSError:
        pass
    return data


def _to_demtile(elev, layer, z, x, y, label, sea_when_missing):
    """メルカトルのタイルを、緯度経度で等間隔の DemTile に直す"""
    lat_n, lat_s = tile_lat(y, z), tile_lat(y + 1, z)
    lon_w = x / 2 ** z * 360.0 - 180.0
    lon_e = (x + 1) / 2 ** z * 360.0 - 180.0
    h = elev.shape[0]
    lats = lat_n - (np.arange(h) + 0.5) * (lat_n - lat_s) / h
    _, ty = np.vectorize(lambda la: lonlat_to_tile(0.0, la, z))(lats)
    rows = np.clip(((ty - y) * h).astype(int), 0, h - 1)
    e = elev[rows]
    missing = np.isnan(e)
    kind = np.where(missing, KIND_SEA if sea_when_missing else KIND_NODATA, KIND_LAND).astype(np.int8)
    return DemTile(name=f"{layer}/{z}/{x}/{y}", dem_type=label,
                   lat_s=lat_s, lon_w=lon_w, lat_n=lat_n, lon_e=lon_e, elev=e, kind=kind)


def get_tile(layer, z, x, y, label, user_agent, sea_when_missing):
    key = (layer, z, x, y)
    with _memory_lock:
        if key in _memory:
            _memory.move_to_end(key)
            return _memory[key]
    data = _fetch(layer, z, x, y, user_agent)
    tile = None
    if data is not None:
        elev = decode_png(data)
        if np.isfinite(elev).any() or sea_when_missing:
            tile = _to_demtile(elev, layer, z, x, y, label, sea_when_missing)
    with _memory_lock:
        _memory[key] = tile
        while len(_memory) > MEMORY_KEEP:
            _memory.popitem(last=False)
    return tile


def plan(bbox, cell_m=None, with_5m=True, max_tiles=MAX_TILES):
    """取得するタイルの一覧 [(layer, z, x, y, 表示名, 海扱い)] を作る。
    cell_m を渡すと、その細かさで足りるズームにする。"""
    lat = (bbox[1] + bbox[3]) / 2
    lid, zmax, label = BASE_LAYER
    z = min(zmax, zoom_for_cell(cell_m, lat) if cell_m else zmax)
    while z > 6 and tile_count(bbox, z) > max_tiles:
        z -= 1
    xs, ys = tile_range(bbox, z)
    jobs = [(lid, z, x, y, label, True) for x in xs for y in ys]
    if with_5m and (cell_m is None or cell_m < 7.0):
        for flid, fz, flabel in FINE_LAYERS:
            if tile_count(bbox, fz) + len(jobs) <= max_tiles * 2:
                fx, fy = tile_range(bbox, fz)
                jobs += [(flid, fz, x, y, flabel, False) for x in fx for y in fy]
    return jobs


def get_area(bbox, user_agent, cell_m=None, with_5m=True, progress=None, cancelled=None,
             max_tiles=MAX_TILES):
    """範囲 (西, 南, 東, 北) の標高タイルを DemTile のリストで返す。
    ネットにつながらないときは NotAvailable。"""
    jobs = plan(bbox, cell_m, with_5m, max_tiles)
    tiles, errors = [], []
    done = [0]
    lock = threading.Lock()

    def work(job):
        if cancelled and cancelled():
            return None
        try:
            t = get_tile(*job[:5], user_agent, job[5])
        except NotAvailable as e:
            with lock:
                errors.append(str(e))
            t = None
        with lock:
            done[0] += 1
            if progress:
                progress(done[0] / len(jobs), f"標高タイル {done[0]}/{len(jobs)}")
        return t

    with ThreadPoolExecutor(max_workers=8) as pool:
        for t in pool.map(work, jobs):
            if t is not None:
                tiles.append(t)
    if cancelled and cancelled():
        raise dem_reader.LoadCancelled()
    if not tiles and errors:
        raise NotAvailable(f"標高タイルを取得できませんでした（{errors[0]}）")
    return tiles


def is_online_tile(t):
    return "（標高タイル）" in t.dem_type
