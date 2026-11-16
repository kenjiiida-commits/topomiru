"""
地理院タイル(背景地図)を表示する部分。

座標の考え方:
  画面の中の座標(シーン座標)は「ズームレベル18のときのWebメルカトルのピクセル位置」。
  こうしておくと、地図タイルも標高図も同じ物差しで重ねられる。
"""

import math
import os
import time

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem

Z_REF = 18                      # シーン座標の基準ズーム
TILE = 256
WORLD = TILE * 2 ** Z_REF       # 世界全体の大きさ(シーン座標)
MAX_LAT = 85.05112878

# 試験用に別のタイル置き場を使いたいときは環境変数で指定できる
BASE_URL = os.environ.get("TOPOMIRU_TILE_BASE", "https://cyberjapandata.gsi.go.jp/xyz")

# (表示名, ID, 拡張子, 最小ズーム, 最大ズーム)
LAYERS = [
    ("標準地図", "std", "png", 5, 18),
    ("淡色地図", "pale", "png", 5, 18),
    ("写真", "seamlessphoto", "jpg", 2, 18),
    ("色別標高図", "relief", "png", 5, 15),
]
LAYER_NONE = "なし"
CREDIT = "出典：国土地理院（地理院タイル）"

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "topomiru", "tiles")
CACHE_DAYS = 30


# ---------- 緯度経度 ⇔ シーン座標 ----------
def lonlat_to_scene(lon, lat):
    lat = max(-MAX_LAT, min(MAX_LAT, lat))
    x = (lon + 180.0) / 360.0 * WORLD
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * WORLD
    return x, y


def scene_to_lonlat(x, y):
    lon = x / WORLD * 360.0 - 180.0
    n = math.pi * (1 - 2 * y / WORLD)
    lat = math.degrees(math.atan(math.sinh(n)))
    return lon, lat


def lat_to_scene_y(lat):
    return lonlat_to_scene(0, lat)[1]


def scene_y_to_lat(y):
    return scene_to_lonlat(0, y)[1]


class FetchError(Exception):
    pass


def fetch(url, user_agent, timeout=15):
    """URLからデータを取ってくる(Python標準の仕組みを使う)。
    失敗したら FetchError。404(その場所に地図がない)のときは None を返す。"""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise FetchError(f"サーバーがエラーを返しました (HTTP {e.code})")
    except urllib.error.URLError as e:
        raise FetchError(f"接続できません ({e.reason})")
    except OSError as e:
        raise FetchError(f"通信エラー ({e})")


def test_connection(user_agent):
    """接続テスト。(成功したか, 説明文) を返す"""
    lid, ext = "std", "png"
    url = f"{BASE_URL}/{lid}/5/28/12.{ext}"
    try:
        data = fetch(url, user_agent, timeout=10)
    except FetchError as e:
        return False, f"{url}\n\n{e}"
    if data is None:
        return False, f"{url}\n\n地図が見つかりませんでした (HTTP 404)"
    pm = QPixmap()
    if not pm.loadFromData(data):
        return False, f"{url}\n\nデータは届きましたが画像として読めませんでした ({len(data)} バイト)"
    return True, f"{url}\n\n正常に読み込めました ({len(data):,} バイト, {pm.width()}×{pm.height()})"


class TileLayer(QObject):
    """見えている範囲の地図タイルを読み込んでシーンに並べる"""
    status = Signal(str)
    _arrived = Signal(object, object, object)    # (key, data, error) ← 別スレッドから届く

    def __init__(self, view, user_agent="TOPOMIRU"):
        super().__init__(view)
        self.view = view
        self.scene = view.scene()
        self.layer = None               # (表示名, ID, 拡張子, 最小, 最大)
        self.items = {}                 # (id, z, x, y) -> QGraphicsPixmapItem
        self.pending = {}               # (id, z, x, y) -> Future
        self.failed = set()
        self.current_z = None
        self.last_error = None
        self.user_agent = user_agent
        self.pool = ThreadPoolExecutor(max_workers=6)
        self._arrived.connect(self._done, Qt.QueuedConnection)
        self.timer = QTimer(self, singleShot=True, interval=120)
        self.timer.timeout.connect(self.update_tiles)

    def set_layer(self, name):
        new = next((l for l in LAYERS if l[0] == name), None)
        if new == self.layer:
            return
        self.clear()
        self.layer = new
        self.request_update()

    def clear(self):
        for fut in self.pending.values():
            fut.cancel()
        self.pending.clear()
        for item in self.items.values():
            self.scene.removeItem(item)
        self.items.clear()
        self.failed.clear()

    def request_update(self):
        self.timer.start()

    # ---------- どのタイルが必要か ----------
    def _wanted(self):
        if self.layer is None:
            return None, set()
        _name, lid, _ext, zmin, zmax = self.layer
        scale = self.view.transform().m11()          # 画面1ピクセル = シーン 1/scale
        z = round(Z_REF + math.log2(max(scale, 1e-12)))
        z = max(zmin, min(zmax, z))
        rect = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        size = TILE * 2 ** (Z_REF - z)               # このズームのタイル1枚のシーン上の大きさ
        n = 2 ** z
        x0 = max(0, int(rect.left() // size))
        x1 = min(n - 1, int(rect.right() // size))
        y0 = max(0, int(rect.top() // size))
        y1 = min(n - 1, int(rect.bottom() // size))
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 400:      # 念のため上限
            return z, set()
        return z, {(lid, z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}

    def update_tiles(self):
        z, wanted = self._wanted()
        if z is None:
            return
        self.current_z = z
        # もう見えないタイルの読み込みは取りやめ(まだ始まっていなければ)
        for key in [k for k in self.pending if k not in wanted]:
            if self.pending[key].cancel():
                del self.pending[key]
        for key in wanted:
            if key not in self.items and key not in self.pending and key not in self.failed:
                self._load(key)
        self._cleanup(wanted)

    def _cleanup(self, wanted):
        """今のズームのタイルがそろったら、古いズームや見えないタイルを消す"""
        ready = all(k in self.items or k in self.failed for k in wanted)
        for key in list(self.items):
            other_zoom = key[1] != self.current_z
            if key not in wanted and (ready or not other_zoom):
                self.scene.removeItem(self.items.pop(key))

    # ---------- 読み込み(キャッシュ → ネット) ----------
    def _cache_path(self, key):
        lid, z, x, y = key
        return os.path.join(CACHE_DIR, lid, str(z), str(x), f"{y}.{self.layer[2]}")

    def _load(self, key):
        path = self._cache_path(key)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < CACHE_DAYS * 86400:
            pm = QPixmap(path)
            if not pm.isNull():
                self._place(key, pm)
                return
        lid, z, x, y = key
        url = f"{BASE_URL}/{lid}/{z}/{x}/{y}.{self.layer[2]}"

        def job():
            try:
                self._arrived.emit(key, fetch(url, self.user_agent), None)
            except FetchError as e:
                self._arrived.emit(key, None, str(e))
            except Exception as e:  # 想定外のエラーも画面に出す
                self._arrived.emit(key, None, f"{type(e).__name__}: {e}")

        self.pending[key] = self.pool.submit(job)

    def _done(self, key, data, error):
        if key not in self.pending:
            return                      # 背景地図を切り替えた後に届いたもの
        del self.pending[key]
        if error or data is None:
            self.failed.add(key)
            if error:
                self.last_error = error
                self.status.emit(f"地図タイルを読めませんでした: {error}")
            self._cleanup(self._wanted()[1])
            return
        pm = QPixmap()
        if not pm.loadFromData(data):
            self.failed.add(key)
            return
        try:
            path = self._cache_path(key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        except OSError:
            pass
        self._place(key, pm)
        self._cleanup(self._wanted()[1])

    def retry(self):
        """失敗したタイルをもう一度読みにいく"""
        self.failed.clear()
        self.request_update()

    def _place(self, key, pm):
        _lid, z, x, y = key
        k = 2 ** (Z_REF - z)
        item = QGraphicsPixmapItem(pm)
        item.setTransformationMode(Qt.SmoothTransformation)
        item.setPos(x * TILE * k, y * TILE * k)
        item.setScale(k)
        # 新しいズームのタイルほど上に重ねる(標高図より下)
        item.setZValue(-100 + z)
        self.scene.addItem(item)
        self.items[key] = item
