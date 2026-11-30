"""
国土地理院「基盤地図情報 数値標高モデル」(JPGIS GML形式のXML) を読み込む部分。

・XMLファイル、zipファイル(zipの中にzipが入っていてもOK)、フォルダを読める
・複数のタイル(メッシュ)をつなぎ合わせて1枚の大きな標高データにする
"""

import io
import math
import os
import re
import zipfile
from dataclasses import dataclass

import numpy as np

# 地点の種類コード(海や湖を青く塗るために使う)
KIND_NODATA = 0   # データなし
KIND_LAND = 1     # 地表面など
KIND_SEA = 2      # 海水面
KIND_WATER = 3    # 内水面(湖・川)

MISSING = -9998.0  # これ以下の値(-9999)は「データなし」


@dataclass
class DemTile:
    """XMLファイル1つ分の標高データ"""
    name: str
    dem_type: str      # 例: "5mメッシュ（標高）"
    lat_s: float       # 南端の緯度
    lon_w: float       # 西端の経度
    lat_n: float       # 北端の緯度
    lon_e: float       # 東端の経度
    elev: np.ndarray   # 標高 (行=北→南, 列=西→東)、データなしは NaN
    kind: np.ndarray   # 地点の種類コード

    @property
    def dlat(self):
        return (self.lat_n - self.lat_s) / self.elev.shape[0]

    @property
    def dlon(self):
        return (self.lon_e - self.lon_w) / self.elev.shape[1]


@dataclass
class Mosaic:
    """つなぎ合わせた標高データ"""
    elev: np.ndarray
    kind: np.ndarray
    lat_n: float
    lon_w: float
    dlat: float
    dlon: float

    @property
    def lat_s(self):
        return self.lat_n - self.dlat * self.elev.shape[0]

    @property
    def lon_e(self):
        return self.lon_w + self.dlon * self.elev.shape[1]

    def cell_size_m(self):
        """1マスの大きさ(メートル)を (東西, 南北) で返す"""
        lat_c = math.radians((self.lat_n + self.lat_s) / 2)
        return (self.dlon * 111320.0 * math.cos(lat_c), self.dlat * 110940.0)


def _find(pattern, text):
    m = re.search(pattern, text, re.S)
    return m.group(1).strip() if m else None


def _encoding(raw: bytes) -> str:
    head = raw[:200].decode("ascii", errors="ignore")
    m = re.search(r'encoding="([^"]+)"', head)
    return m.group(1) if m else "utf-8"


# 地点の種類の言葉 → 種類コード
KIND_WORDS = {
    "地表面": KIND_LAND, "表層面": KIND_LAND, "その他": KIND_LAND,
    "海水面": KIND_SEA, "内水面": KIND_WATER, "データなし": KIND_NODATA,
}


def _parse_tuples_fast(block: bytes, enc: str):
    """「地表面,12.34」が並んだ部分を一気に数値にする(速い方法)。
    知らない言葉が混じっていたら None を返す。"""
    for word, code in KIND_WORDS.items():
        block = block.replace(word.encode(enc) + b",", f" {code} ".encode())
    if re.search(rb"[^\x00-\x7f]", block):
        return None
    arr = np.fromstring(block.decode("ascii"), dtype=np.float64, sep=" ")
    if arr.size % 2:
        return None
    pairs = arr.reshape(-1, 2)
    return pairs[:, 0].astype(np.int8), pairs[:, 1].astype(np.float32)


def _parse_tuples_slow(block: bytes, enc: str):
    """1行ずつ読む方法(知らない言葉があったときの予備)"""
    kinds, vals = [], []
    for ln in block.decode(enc, errors="replace").splitlines():
        if "," not in ln:
            continue
        k, v = ln.split(",", 1)
        k = k.strip()
        if k.startswith("海"):
            kinds.append(KIND_SEA)
        elif k.startswith("内水"):
            kinds.append(KIND_WATER)
        elif k.startswith("データなし"):
            kinds.append(KIND_NODATA)
        else:
            kinds.append(KIND_LAND)
        vals.append(v.strip())
    return np.array(kinds, dtype=np.int8), np.array(vals, dtype=np.float32)


def parse_dem_xml(raw: bytes, name: str = "") -> DemTile:
    """XMLの中身(bytes)から DemTile を作る。標高データでなければ ValueError。"""
    a = raw.find(b"<gml:tupleList>")
    b = raw.find(b"</gml:tupleList>")
    if a < 0 or b < 0 or b"gml:Grid" not in raw[:a]:
        raise ValueError(f"{name}: 標高データ(DEM)のXMLではありません")
    enc = _encoding(raw)
    head = raw[:a].decode(enc, errors="replace")
    tail = raw[b:].decode(enc, errors="replace")
    block = raw[a + len(b"<gml:tupleList>"):b]

    lower = _find(r"<gml:lowerCorner>(.*?)</gml:lowerCorner>", head).split()
    upper = _find(r"<gml:upperCorner>(.*?)</gml:upperCorner>", head).split()
    high = _find(r"<gml:high>(.*?)</gml:high>", head).split()
    start = (_find(r"<gml:startPoint>(.*?)</gml:startPoint>", tail) or "0 0").split()
    dem_type = _find(r"<type>(.*?)</type>", head) or "標高"

    lat_s, lon_w = float(lower[0]), float(lower[1])
    lat_n, lon_e = float(upper[0]), float(upper[1])
    nx, ny = int(high[0]) + 1, int(high[1]) + 1
    sx, sy = int(start[0]), int(start[1])

    elev = np.full(nx * ny, np.nan, dtype=np.float32)
    kind = np.zeros(nx * ny, dtype=np.int8)

    parsed = _parse_tuples_fast(block, enc)
    if parsed is None:
        parsed = _parse_tuples_slow(block, enc)
    k, v = parsed
    if v.size:
        v[v <= MISSING] = np.nan
        k[(k == KIND_LAND) & np.isnan(v)] = KIND_NODATA  # 標高が無い陸地は「データなし」
        first = sy * nx + sx           # データは startPoint から並んでいる
        n = max(0, min(v.size, nx * ny - first))
        elev[first:first + n] = v[:n]
        kind[first:first + n] = k[:n]

    return DemTile(
        name=name, dem_type=dem_type,
        lat_s=lat_s, lon_w=lon_w, lat_n=lat_n, lon_e=lon_e,
        elev=elev.reshape(ny, nx), kind=kind.reshape(ny, nx),
    )


class LoadCancelled(Exception):
    """読み込みが中止された"""


def _parse_safe(name, raw):
    """別のプロセスで動かす用。(タイル, エラー文) を返す"""
    try:
        return parse_dem_xml(raw, os.path.basename(name)), None
    except Exception as e:
        return None, f"{os.path.basename(name)}: {e}"


def _walk_zip(zf, weight_total, base_done, on_weight):
    """zipの中を順に見て (名前, 中身) を返す。zipの中のzipにも入る。"""
    infos = zf.infolist()
    zsum = sum(i.compress_size for i in infos) or 1
    for info in infos:
        low = info.filename.lower()
        if low.endswith(".xml"):
            yield info.filename, zf.read(info)
        elif low.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(zf.read(info))) as inner:
                yield from _walk_zip(inner, 0, 0, None)
        if on_weight:
            on_weight(weight_total * info.compress_size / zsum)


def _expand(paths):
    """フォルダは中のXML/zipに広げて、ファイルの一覧にする"""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                for n in sorted(names):
                    if n.lower().endswith((".xml", ".zip")):
                        files.append(os.path.join(root, n))
        else:
            files.append(p)
    return files


def _iter_sources(files, report, done_before=0.0, total=1.0):
    """読み込むXMLを1つずつ (元のファイル, 名前, 中身) で返す。report(進み具合0〜1, 名前)"""
    done = [done_before]

    def add(w):
        done[0] += w

    for f in files:
        size = max(1, os.path.getsize(f))
        if f.lower().endswith(".zip"):
            with zipfile.ZipFile(f) as zf:
                for name, raw in _walk_zip(zf, size, done[0], add):
                    report(done[0] / total, os.path.basename(name))
                    yield f, name, raw
        else:
            with open(f, "rb") as fh:
                raw = fh.read()
            report(done[0] / total, os.path.basename(f))
            yield f, f, raw
            add(size)


# ---------- 読み込み済みデータの保存(2回目から速く開くため) ----------
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "topomiru", "dem")
CACHE_VERSION = 2        # 2: 標高を .npy に分けて、必要な分だけ読む(メモリ節約)
CACHE_KEEP = 3          # 保存しておく数(古いものから消す)
_PARTS = (".meta.npz", ".elev.npy", ".kind.npy")


def _cache_file(path):
    """保存データの名前(拡張子なし)"""
    import hashlib
    st = os.stat(path)
    ap = os.path.abspath(path)
    key = f"{CACHE_VERSION}|{ap}|{st.st_size}|{st.st_mtime_ns}"
    # 前半はファイルの場所、後半は中身の版。同じファイルの古い保存は消せるように分けておく
    return os.path.join(CACHE_DIR, hashlib.sha1(ap.encode()).hexdigest()[:16] + "-"
                        + hashlib.sha1(key.encode()).hexdigest()[:16])


def load_cache(path):
    """保存済みならタイルのリストを返す。なければ None。
    標高はファイルから必要な分だけ読む形(メモリマップ)なので、大きなデータでもメモリを使いにくい"""
    try:
        base = _cache_file(path)
        if not all(os.path.exists(base + p) for p in _PARTS):
            return None
        with np.load(base + ".meta.npz", allow_pickle=False) as z:
            meta, shapes = z["meta"], z["shapes"]
            names, types = z["names"], z["types"]
        elev = np.load(base + ".elev.npy", mmap_mode="r")
        kind = np.load(base + ".kind.npy", mmap_mode="r")
        os.utime(base + ".meta.npz")          # 最近使った印
        tiles, pos = [], 0
        for i in range(len(meta)):
            ny, nx = (int(v) for v in shapes[i])
            n = ny * nx
            lat_s, lon_w, lat_n, lon_e = (float(v) for v in meta[i])
            tiles.append(DemTile(
                name=str(names[i]), dem_type=str(types[i]),
                lat_s=lat_s, lon_w=lon_w, lat_n=lat_n, lon_e=lon_e,
                elev=elev[pos:pos + n].reshape(ny, nx), kind=kind[pos:pos + n].reshape(ny, nx)))
            pos += n
        return tiles
    except Exception:
        return None


def _groups():
    """保存データを名前ごとにまとめる {名前: [ファイル...]}"""
    out = {}
    if os.path.isdir(CACHE_DIR):
        for f in os.listdir(CACHE_DIR):
            stem = f.split(".", 1)[0]
            out.setdefault(stem, []).append(os.path.join(CACHE_DIR, f))
    return out


def save_cache(path, tiles):
    """読み込んだタイルを保存する。成功したら True"""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        base = _cache_file(path)
        total = sum(t.elev.size for t in tiles)
        np.savez(base + ".meta.tmp.npz",
                 meta=np.array([[t.lat_s, t.lon_w, t.lat_n, t.lon_e] for t in tiles], dtype=np.float64),
                 shapes=np.array([t.elev.shape for t in tiles], dtype=np.int64),
                 names=np.array([t.name for t in tiles]),
                 types=np.array([t.dem_type for t in tiles]))
        # 大きな配列を一度に作らないよう、ファイルに直接少しずつ書く
        e = np.lib.format.open_memmap(base + ".elev.tmp.npy", mode="w+", dtype=np.float32, shape=(total,))
        k = np.lib.format.open_memmap(base + ".kind.tmp.npy", mode="w+", dtype=np.int8, shape=(total,))
        pos = 0
        for t in tiles:
            n = t.elev.size
            e[pos:pos + n] = t.elev.ravel()
            k[pos:pos + n] = t.kind.ravel()
            pos += n
        e.flush(); k.flush()
        del e, k
        for part in _PARTS:                       # 書き終えてから本来の名前にする
            name, ext = part.rsplit(".", 1)
            os.replace(f"{base}{name}.tmp.{ext}", base + part)
        stem = os.path.basename(base)
        prefix = stem.split("-")[0]
        groups = _groups()
        for g, files in groups.items():          # 同じファイルの古い保存・古い形式を消す
            if (g.startswith(prefix + "-") and g != stem) or any(f.endswith(".npz") and ".meta." not in f
                                                                 for f in files):
                for f in files:
                    os.remove(f)
        groups = _groups()
        order = sorted(groups, key=lambda g: max(os.path.getmtime(f) for f in groups[g]), reverse=True)
        for g in order[CACHE_KEEP:]:
            for f in groups[g]:
                os.remove(f)
        return True
    except Exception:
        return False


def cache_size():
    """保存済みデータの合計サイズ(バイト)"""
    if not os.path.isdir(CACHE_DIR):
        return 0
    return sum(os.path.getsize(os.path.join(CACHE_DIR, f)) for f in os.listdir(CACHE_DIR))


def clear_cache():
    if os.path.isdir(CACHE_DIR):
        for f in os.listdir(CACHE_DIR):
            os.remove(os.path.join(CACHE_DIR, f))


def load_paths(paths, progress=None, cancelled=None, use_cache=True):
    """ファイル・フォルダのリストを読み込んで (タイルのリスト, エラーのリスト) を返す。
    progress(進み具合0〜1, 文) が読み込み中に呼ばれる。
    cancelled() が True を返したら LoadCancelled を投げて止まる。
    CPUが複数あれば、同時にいくつも読む。
    zipファイルは読み込んだ結果を保存しておき、次からはそれを使う。"""
    import collections
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    tiles, errors = [], []
    state = {"frac": 0.0, "name": ""}
    files = _expand(paths)
    total = sum(max(1, os.path.getsize(f)) for f in files) or 1

    # 保存済みのものは先に読む
    todo, done_bytes = [], 0.0
    for f in files:
        cached = load_cache(f) if (use_cache and f.lower().endswith(".zip")) else None
        if cached is not None:
            tiles.extend(cached)
            done_bytes += max(1, os.path.getsize(f))
            if progress:
                progress(done_bytes / total, f"{len(tiles)} 件読み込み済み … {os.path.basename(f)}（保存済み）")
        else:
            todo.append(f)
    by_src = collections.defaultdict(list)

    def report(frac, name):
        state["frac"], state["name"] = frac, name

    def check():
        if cancelled and cancelled():
            raise LoadCancelled()

    def tell():
        if progress:
            progress(state["frac"], f"{len(tiles)} 件読み込み済み … {state['name']}")

    def collect(src, result):
        tile, err = result
        if tile is not None:
            tiles.append(tile)
            by_src[src].append(tile)
        elif err:
            errors.append(err)

    workers = max(1, min(6, (os.cpu_count() or 2) - 1))
    pool = None
    if workers > 1 and todo:
        try:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        except Exception:
            pool = None

    try:
        sources = _iter_sources(todo, report, done_bytes, total)
        if pool is None:                      # 1つずつ読む
            for src, name, raw in sources:
                check()
                collect(src, _parse_safe(name, raw))
                tell()
        else:                                 # 同時に読む
            queue = collections.deque()
            for src, name, raw in sources:
                check()
                queue.append((src, pool.submit(_parse_safe, name, raw)))
                while len(queue) >= workers * 2:
                    s_, fut = queue.popleft()
                    collect(s_, fut.result())
                    tell()
            while queue:
                check()
                s_, fut = queue.popleft()
                collect(s_, fut.result())
                tell()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    if use_cache:
        for src, ts in by_src.items():
            if src.lower().endswith(".zip") and ts:
                if progress:
                    progress(1.0, f"次から速く開けるように保存しています … {os.path.basename(src)}")
                if save_cache(src, ts):
                    # 読んだばかりの標高を、保存データ(必要な分だけ読む形)に入れ替えてメモリを空ける
                    cached = load_cache(src)
                    if cached is not None and len(cached) == len(ts):
                        ids = {id(t) for t in ts}
                        tiles[:] = [t for t in tiles if id(t) not in ids] + cached
    if progress:
        progress(1.0, f"{len(tiles)} 件読み込みました")
    return tiles, errors


def _box_mean(a, ky, kx):
    """ky×kx の範囲の平均(データなしは除く)。累積和で速く計算する"""
    valid = np.isfinite(a)
    v = np.where(valid, a, 0).astype(np.float64)
    w = valid.astype(np.float64)

    def smooth(arr, k, axis):
        if k <= 1:
            return arr
        n = arr.shape[axis]
        c = np.cumsum(arr, axis=axis)
        pad_shape = list(arr.shape)
        pad_shape[axis] = 1
        c = np.concatenate([np.zeros(pad_shape), c], axis=axis)
        lo = np.clip(np.arange(n) - k // 2, 0, n)
        hi = np.clip(np.arange(n) - k // 2 + k, 0, n)
        return np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)

    for k, axis in ((ky, 0), (kx, 1)):
        v = smooth(v, k, axis)
        w = smooth(w, k, axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (v / w).astype(np.float32)
    out[~valid] = np.nan
    return out


def tiles_in(tiles, bbox):
    """範囲 (西, 南, 東, 北) にかかるタイルだけを選ぶ"""
    w, s, e, n = bbox
    return [t for t in tiles if t.lon_e > w and t.lon_w < e and t.lat_n > s and t.lat_s < n]


def build_mosaic(tiles, max_cells=16_000_000, bbox=None) -> Mosaic:
    """複数のタイルを1枚につなぎ合わせる。
    一番細かいタイルの解像度に合わせ、大きくなりすぎるときは粗くする。
    細かいデータ(1m, 5m)が粗いデータ(10m)より優先される。
    bbox=(西, 南, 東, 北) を渡すと、その範囲だけを作る(拡大表示用)。"""
    if bbox is not None:
        tiles = tiles_in(tiles, bbox)
    if not tiles:
        raise ValueError("標高データがありません")

    lat_n = max(t.lat_n for t in tiles)
    lat_s = min(t.lat_s for t in tiles)
    lon_w = min(t.lon_w for t in tiles)
    lon_e = max(t.lon_e for t in tiles)
    if bbox is not None:
        lon_w, lat_s = max(lon_w, bbox[0]), max(lat_s, bbox[1])
        lon_e, lat_n = min(lon_e, bbox[2]), min(lat_n, bbox[3])
    dlat = min(t.dlat for t in tiles)
    dlon = min(t.dlon for t in tiles)

    cells = ((lat_n - lat_s) / dlat) * ((lon_e - lon_w) / dlon)
    factor = max(1.0, math.sqrt(cells / max_cells) * 1.001)
    dlat *= factor
    dlon *= factor
    ny = max(1, round((lat_n - lat_s) / dlat))
    nx = max(1, round((lon_e - lon_w) / dlon))

    elev = np.full((ny, nx), np.nan, dtype=np.float32)
    kind = np.zeros((ny, nx), dtype=np.int8)

    # 粗いタイルから順に描き、細かいタイルで上書きする
    for t in sorted(tiles, key=lambda t: -(t.dlat * t.dlon)):
        r0 = max(0, int(math.floor((lat_n - t.lat_n) / dlat + 1e-6)))
        r1 = min(ny, int(math.ceil((lat_n - t.lat_s) / dlat - 1e-6)))
        c0 = max(0, int(math.floor((t.lon_w - lon_w) / dlon + 1e-6)))
        c1 = min(nx, int(math.ceil((t.lon_e - lon_w) / dlon - 1e-6)))
        if r1 <= r0 or c1 <= c0:
            continue
        # 出力マスの中心がタイルのどのマスに当たるか(最近傍)
        lat_c = lat_n - (np.arange(r0, r1) + 0.5) * dlat
        lon_c = lon_w + (np.arange(c0, c1) + 0.5) * dlon
        ti = np.floor((t.lat_n - lat_c) / t.dlat).astype(int)
        tj = np.floor((lon_c - t.lon_w) / t.dlon).astype(int)
        ok_i = (ti >= 0) & (ti < t.elev.shape[0])
        ok_j = (tj >= 0) & (tj < t.elev.shape[1])
        rows = np.arange(r0, r1)[ok_i]
        cols = np.arange(c0, c1)[ok_j]
        # 粗くするときは、間引く前に周りの値をならす(行や列を飛ばした所に段差ができないように)
        ky = int(round(dlat / t.dlat))
        kx = int(round(dlon / t.dlon))
        src = _box_mean(t.elev, ky, kx) if (ky > 1 or kx > 1) else t.elev
        sub_e = src[np.ix_(ti[ok_i], tj[ok_j])]
        sub_k = t.kind[np.ix_(ti[ok_i], tj[ok_j])]
        has = sub_k != KIND_NODATA
        dst_e = elev[np.ix_(rows, cols)]
        dst_k = kind[np.ix_(rows, cols)]
        dst_e[has] = sub_e[has]
        dst_k[has] = sub_k[has]
        elev[np.ix_(rows, cols)] = dst_e
        kind[np.ix_(rows, cols)] = dst_k

    return Mosaic(elev=elev, kind=kind, lat_n=lat_n, lon_w=lon_w, dlat=dlat, dlon=dlon)
