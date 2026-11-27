"""
山頂(山名)のデータ。OpenStreetMap の natural=peak を Overpass API で取得する。
取得したものは ~/.cache/topomiru/peaks に保存して、30日間は再利用する。
"""

import json
import math
import os
import time
import urllib.parse
import urllib.request

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "topomiru", "peaks")
CACHE_DAYS = 30
CREDIT = "山名：© OpenStreetMap contributors"

# 試験用に別のサーバーを使いたいときは環境変数で指定できる
ENDPOINTS = ([os.environ["TOPOMIRU_OVERPASS"]] if os.environ.get("TOPOMIRU_OVERPASS") else
             ["https://overpass-api.de/api/interpreter",
              "https://overpass.kumi.systems/api/interpreter"])


def _grid_bbox(bbox, step=0.1):
    """保存しやすいように 0.1度単位に広げる"""
    w, s, e, n = bbox
    return (math.floor(w / step) * step, math.floor(s / step) * step,
            math.ceil(e / step) * step, math.ceil(n / step) * step)


def _parse_ele(text):
    if not text:
        return None
    t = text.replace(",", ".").replace("m", "").replace("M", "").strip().split(";")[0]
    try:
        return float(t)
    except ValueError:
        return None


def parse_overpass(data):
    """Overpass の JSON から [{name, kana, lat, lon, ele}] を作る"""
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name:ja") or tags.get("name")
        if not name or "lat" not in el:
            continue
        out.append({"name": name, "kana": tags.get("name:ja-Hira") or tags.get("name:ja_kana") or "",
                    "lat": float(el["lat"]), "lon": float(el["lon"]),
                    "ele": _parse_ele(tags.get("ele"))})
    return out


def fetch_peaks(bbox, user_agent="TOPOMIRU", timeout=60):
    """範囲 (西, 南, 東, 北) の山頂を返す。保存済みならそれを使う。
    取得できないときは例外(RuntimeError)。"""
    gb = _grid_bbox(bbox)
    key = "_".join(f"{v:.1f}" for v in gb)
    path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < CACHE_DAYS * 86400:
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    w, s, e, n = gb
    query = (f'[out:json][timeout:50];node["natural"~"^(peak|volcano)$"]["name"]'
             f'({s:.4f},{w:.4f},{n:.4f},{e:.4f});out body;')
    body = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for url in ENDPOINTS:
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                peaks = parse_overpass(json.loads(r.read().decode("utf-8")))
            try:
                os.makedirs(CACHE_DIR, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(peaks, f, ensure_ascii=False)
            except OSError:
                pass
            return peaks
        except Exception as ex:      # 次のサーバーを試す
            last = ex
    raise RuntimeError(f"山名データを取得できませんでした（{last}）")


def in_bbox(peaks, bbox):
    w, s, e, n = bbox
    return [p for p in peaks if w <= p["lon"] <= e and s <= p["lat"] <= n]


# ---------- 地図を動かしたときに、見えている範囲の山名を少しずつ取る ----------
CELL = 0.5      # 0.5度四方ごとに区切って取得・保存する


def cells_for(bbox):
    """範囲にかかる区画の番号 (i, j) の一覧(中心に近い順)"""
    w, s, e, n = bbox
    i0, i1 = math.floor(w / CELL), math.floor(e / CELL)
    j0, j1 = math.floor(s / CELL), math.floor(n / CELL)
    cx, cy = (w + e) / 2 / CELL, (s + n) / 2 / CELL
    cells = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    return sorted(cells, key=lambda c: (c[0] + 0.5 - cx) ** 2 + (c[1] + 0.5 - cy) ** 2)


def fetch_cell(cell, user_agent="TOPOMIRU"):
    i, j = cell
    bbox = (i * CELL, j * CELL, (i + 1) * CELL, (j + 1) * CELL)
    return in_bbox(fetch_peaks(bbox, user_agent), bbox)


def peak_key(p):
    return (p["name"], round(p["lat"], 4), round(p["lon"], 4))
