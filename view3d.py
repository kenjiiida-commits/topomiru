"""
3D鳥瞰図。
地形の上空にカメラを置き、画面の縦の列ごとに視線を奥へ伸ばして
地面の高さと色を拾っていく方法(ハイトマップ描画)で景色を描く。
すべて numpy で計算するので、特別なグラフィック部品は要らない。
"""

import math
from dataclasses import dataclass

import numpy as np

import dem_reader
import demtiles
import peaks as peakdata
import photo
import sun
import render

EARTH_R = 6371000.0
REFRACTION = 0.13          # 大気の屈折で地球の丸みが少し小さく見える分
SKY_TOP = np.array([110, 160, 220], dtype=np.float32)
SKY_HORIZON = np.array([215, 230, 245], dtype=np.float32)
HAZE = np.array([200, 215, 232], dtype=np.float32)


@dataclass
class Camera:
    lon: float
    lat: float
    yaw: float = 0.0          # 向き(北=0, 東=90 の方位角、度)
    pitch: float = -10.0      # 見下ろす角度(度、下向きがマイナス)
    agl: float = 300.0        # 地面からの高さ(m)
    fov: float = 60.0         # 横の画角(度)
    distance: float = 15000.0  # 見える距離(m)
    exaggeration: float = 1.0
    haze: bool = True


class Terrain:
    """3D表示用の標高と色。メートル単位の平面(東向きx・南向きy)で扱う"""

    def __init__(self, mosaic, colors, base=None, photo_ground=False):
        """colors: 光を当てた色。base: 光を当てる前の色(あとで光を当て直すため)"""
        self.base = base
        self.photo_ground = photo_ground
        self.light_key = None
        self.lon_w, self.lat_n = mosaic.lon_w, mosaic.lat_n
        self.dlon, self.dlat = mosaic.dlon, mosaic.dlat
        self.cx, self.cy = mosaic.cell_size_m()
        self.mx = self.cx / self.dlon       # 経度1度あたりのm
        self.my = self.cy / self.dlat
        elev = np.nan_to_num(mosaic.elev, nan=0.0).astype(np.float32)
        self.ny, self.nx = elev.shape
        # 遠くは粗いデータを使う(ちらつき防止)。2倍ずつ粗くした段を作る
        self.levels = self._pyramid(elev, colors)

    @staticmethod
    def _pyramid(elev, colors):
        levels = [(elev, colors.astype(np.uint8))]
        e, c = elev, colors.astype(np.float32)
        while min(e.shape) > 16 and len(levels) < 8:
            h, w = (e.shape[0] // 2) * 2, (e.shape[1] // 2) * 2
            e = e[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
            c = c[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
            levels.append((e.astype(np.float32), np.round(c).astype(np.uint8)))
        return levels

    def lit_levels(self, light):
        """光 light を当て直した段の一覧を作る(裏で計算して、あとで levels に入れる)"""
        elev = self.levels[0][0]
        shade = render.hillshade(elev, self.cx, self.cy, azimuth=light.az, altitude=max(light.alt, 0.5))
        colors = sun.apply_light(self.base, shade, light, photo=self.photo_ground)
        return self._pyramid(elev, colors)

    def contains(self, lon, lat):
        return (self.lon_w <= lon <= self.lon_w + self.nx * self.dlon
                and self.lat_n - self.ny * self.dlat <= lat <= self.lat_n)

    def to_xy(self, lon, lat):
        return (lon - self.lon_w) * self.mx, (self.lat_n - lat) * self.my

    def to_lonlat(self, x, y):
        return self.lon_w + x / self.mx, self.lat_n - y / self.my

    def max_height_near(self, lon, lat, radius_m):
        """半径 radius_m の中で一番高い所の標高(山名の位置が少しずれていても山頂に合わせるため)"""
        x, y = self.to_xy(lon, lat)
        e = self.levels[0][0]
        i, j = int(y / self.cy), int(x / self.cx)
        ri = max(1, int(radius_m / self.cy))
        rj = max(1, int(radius_m / self.cx))
        if not (0 <= i < self.ny and 0 <= j < self.nx):
            return None
        win = e[max(0, i - ri):i + ri + 1, max(0, j - rj):j + rj + 1]
        return float(win.max()) if win.size else None

    def height_at(self, lon, lat):
        x, y = self.to_xy(lon, lat)
        e = self.levels[0][0]
        i, j = int(y / self.cy), int(x / self.cx)
        if 0 <= i < self.ny and 0 <= j < self.nx:
            return float(e[i, j])
        return 0.0


def build_terrain(tiles, lon, lat, radius_m, max_cells=6_000_000, mode=render.MODE_COLOR_SHADE,
                  value_range=None, ground="段彩", ua=None, light=None):
    """視点のまわり radius_m の範囲で3D用のデータを作る"""
    dlat = radius_m / 110940.0
    dlon = radius_m / (111320.0 * math.cos(math.radians(lat)))
    bbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    mosaic = dem_reader.build_mosaic(tiles, max_cells=max_cells, bbox=bbox)
    vr = value_range or render.elevation_range(mosaic.elev)
    light = light or sun.FIXED
    # 光を当てる前の色(段彩、または航空写真・地図)
    rgba, _ = render.render(mosaic, render.MODE_COLOR, 1.0, vr)
    base = rgba[..., :3].copy()
    if ground != "段彩":                     # 航空写真・地図を貼る
        base = photo.ground_colors(mosaic, ground, ua or "TOPOMIRU", base)
    cx, cy = mosaic.cell_size_m()
    shade = render.hillshade(mosaic.elev, cx, cy, azimuth=light.az, altitude=max(light.alt, 0.5))
    colors = sun.apply_light(base, shade, light, photo=(ground != "段彩"))
    ter = Terrain(mosaic, colors, base=base, photo_ground=(ground != "段彩"))
    ter.light_key = light.key
    ter.value_range = vr
    ter.ground = ground
    ter.radius = radius_m
    return ter


FINE_CELLS = 4_000_000        # 細かいデータ1段あたりのマス数(約2000×2000)


def gather_tiles(tiles, lon, lat, radius_m, cell_m, online_ua):
    """手元の標高データに、ネットの標高タイルを足す(online_ua が None なら足さない)"""
    if not online_ua:
        return tiles
    dlat = radius_m / 110940.0
    dlon = radius_m / (111320.0 * math.cos(math.radians(lat)))
    bbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    try:
        extra = demtiles.get_area(bbox, online_ua, cell_m=cell_m, with_5m=cell_m < 7.0, max_tiles=600)
    except demtiles.NotAvailable:
        extra = []
    return extra + list(tiles)


def fine_radii(tiles, lon, lat, coarse_radius, online=False):
    """視点の近くに重ねる細かいデータの半径のリスト(細かい順)。
    一番細かい段は元データの細かさ、そこから4倍ずつ広く粗くする。"""
    probe = 0.01
    near = dem_reader.tiles_in(tiles, (lon - probe, lat - probe, lon + probe, lat + probe))
    if near:
        t0 = min(near, key=lambda t: t.dlat * t.dlon)        # 一番細かいデータ
        cy = t0.dlat * 110940.0                               # 元データの細かさ(m)
        cx = t0.dlon * 111320.0 * math.cos(math.radians(lat))
    elif online:
        cx = cy = demtiles.pixel_size_m(15, lat)              # 標高タイルの5m(ズーム15)
    else:
        return []
    # 元の細かさのまま FINE_CELLS に収まる半径
    r = math.sqrt(FINE_CELLS * cx * cy) / 2 * 0.97
    radii = []
    while r < coarse_radius * 0.5 and len(radii) < 3:
        radii.append(max(r, 300.0))
        r *= 4
    return radii


def _sample(ter, level, X, Y, bilinear):
    """地形 ter の粗さの段 level で、位置 (X, Y)[m](1次元の配列)の高さと色を拾う"""
    e, c = ter.levels[level]
    ny, nx = e.shape
    ef = e.reshape(-1)
    cf = c.reshape(-1, 3)
    f = 2 ** level
    u = X / (ter.cx * f)
    v = Y / (ter.cy * f)
    if bilinear:
        u = np.clip(u - 0.5, 0, nx - 1.001)
        v = np.clip(v - 0.5, 0, ny - 1.001)
        j0 = u.astype(np.int64)
        i0 = v.astype(np.int64)
        fu = (u - j0).astype(np.float32)
        fv = (v - i0).astype(np.float32)
        k00 = i0 * nx + j0
        k01 = k00 + (j0 < nx - 1)
        k10 = k00 + nx * (i0 < ny - 1)
        k11 = k10 + (j0 < nx - 1)
        top = ef[k00] + (ef[k01] - ef[k00]) * fu
        bot = ef[k10] + (ef[k11] - ef[k10]) * fu
        h = top + (bot - top) * fv
        c00, c01 = cf[k00].astype(np.float32), cf[k01].astype(np.float32)
        c10, c11 = cf[k10].astype(np.float32), cf[k11].astype(np.float32)
        fu3, fv3 = fu[:, None], fv[:, None]
        ctop = c00 + (c01 - c00) * fu3
        cbot = c10 + (c11 - c10) * fu3
        col = ctop + (cbot - ctop) * fv3
    else:
        k = np.clip(v.astype(np.int64), 0, ny - 1) * nx + np.clip(u.astype(np.int64), 0, nx - 1)
        h = ef[k]
        col = cf[k].astype(np.float32)
    return h, col


def render_view(terrain, cam, width, height, steps=None, near=None, with_depth=False, light=None):
    """カメラから見た景色を RGB(高さ×幅×3, uint8) で返す。
    near に細かい地形のリストを渡すと、視点の近くはそれで描く。
    with_depth=True なら、山名の表示に使う奥行きの情報も一緒に返す。"""
    fines = near
    W, H = int(width), int(height)
    fov = math.radians(cam.fov)
    focal = (W / 2) / math.tan(fov / 2)
    horizon = H / 2 + math.tan(math.radians(cam.pitch)) * focal   # 下を向く(マイナス)と地平線が上がる

    cxm, cym = terrain.to_xy(cam.lon, cam.lat)
    ground = terrain.height_at(cam.lon, cam.lat)
    ex = cam.exaggeration
    cam_h = ground * ex + cam.agl

    a = math.radians(cam.yaw)
    fwd = np.array([math.sin(a), -math.cos(a)])        # (東, 南) 向きの成分
    right = np.array([math.cos(a), math.sin(a)])

    cell = min(terrain.cx, terrain.cy)
    finest = min([cell] + [min(t.cx, t.cy) for t in (fines or [])])
    znear = max(finest * 0.5, 0.5)
    far = max(cam.distance, znear * 4)
    D = steps or int(min(900, max(250, 220 * math.log(far / znear))))
    z = znear * (far / znear) ** (np.arange(D, dtype=np.float64) / (D - 1))     # 奥行き(m)
    t = (np.arange(W, dtype=np.float64) + 0.5 - W / 2) / focal               # 列ごとの横のずれ

    X = cxm + fwd[0] * z[:, None] + right[0] * z[:, None] * t[None, :]
    Y = cym + fwd[1] * z[:, None] + right[1] * z[:, None] * t[None, :]

    # 細かいデータから順に、その場所を受け持つデータを1つ決めて高さと色を拾う
    P = D * W
    Xf, Yf = X.reshape(-1), Y.reshape(-1)
    fp = np.repeat(z / focal, W)                     # 1ピクセルが地面で何mにあたるか
    heights = np.full(P, -1e9, dtype=np.float32)
    colors = np.zeros((P, 3), dtype=np.float32)
    remaining = np.arange(P)
    for ter in sorted(fines or [], key=lambda t: min(t.cx, t.cy)) + [terrain]:
        if remaining.size == 0:
            break
        ox = (ter.lon_w - terrain.lon_w) * terrain.mx
        oy = (terrain.lat_n - ter.lat_n) * terrain.my
        x = Xf[remaining] - ox
        y = Yf[remaining] - oy
        inside = (x >= 0) & (x < ter.nx * ter.cx) & (y >= 0) & (y < ter.ny * ter.cy)
        idx = remaining[inside]
        x, y = x[inside], y[inside]
        remaining = remaining[~inside]
        tcell = min(ter.cx, ter.cy)
        lvl = np.clip(np.floor(np.log2(np.maximum(fp[idx] / tcell, 1.0))),
                      0, len(ter.levels) - 1).astype(np.int8)
        for L in np.unique(lvl):
            sel = lvl == L
            # マスの間をなめらかにつなぐ(補間)。粗い段でも補間すると、もようのちらつきが消える
            h, col = _sample(ter, int(L), x[sel], y[sel], bilinear=True)
            heights[idx[sel]] = h
            colors[idx[sel]] = col
    heights = heights.reshape(D, W)
    colors = colors.reshape(D, W, 3)

    # 地球の丸み
    drop = (z ** 2 / (2 * EARTH_R) * (1 - REFRACTION))[:, None]
    ys = horizon - (heights * ex - drop - cam_h) / z[:, None] * focal
    ys = np.where(heights < -1e8, np.inf, ys)

    # 手前から奥へ: ある行の点は「その行より上まで届いた一番手前の地面」の色になる
    m = np.minimum.accumulate(np.clip(ys, -1, H + 1), axis=0)
    k = np.clip(np.ceil(m), 0, H).astype(np.int64)
    A = np.zeros((H + 2, W), dtype=np.int32)
    np.add.at(A, (k, np.broadcast_to(np.arange(W), k.shape)), 1)
    B = np.cumsum(A[::-1], axis=0)[::-1]          # B[r] = k>=r の数
    first = B[1:H + 1]                             # 行 r を描く奥行きの番号(D なら空)

    light = light or sun.FIXED
    sky_top, sky_hor, haze = sun.sky_colors(light)

    # 霞
    if cam.haze:
        fog = 1 - np.exp(-z / (far * 0.55))
        colors = colors * (1 - fog)[:, None, None] + haze.astype(np.float32) * fog[:, None, None]

    # 空
    rows = np.arange(H, dtype=np.float32)[:, None]
    sky_t = np.clip((horizon - rows) / max(H * 0.6, 1), 0, 1)
    sky = sky_hor + (sky_top - sky_hor) * sky_t[..., None]
    sky = np.broadcast_to(sky, (H, W, 3))
    if light.sun and light.alt > -3:
        # 太陽とそのまわりの明るさ(地形に隠れる所は描かない)
        col_az = cam.yaw + np.degrees(np.arctan(t))                       # 各列の方位
        row_el = np.degrees(np.arctan((horizon - np.arange(H)) / focal))  # 各行の高さ
        daz = ((col_az[None, :] - light.az + 180) % 360 - 180) * np.cos(np.radians(row_el))[:, None]
        d = np.sqrt(daz ** 2 + (row_el[:, None] - light.alt) ** 2)       # 太陽からの角度
        low = float(np.clip(1 - light.alt / 25, 0.2, 1))
        glow = (np.exp(-d / 9.0) * 0.45 * low + np.exp(-d / 2.0) * 0.5)[..., None]
        glow_col = np.array([255, 200, 140.]) if light.alt < 10 else np.array([255, 245, 220.])
        sky = sky * (1 - glow) + glow_col * glow
        sky = np.where((d < 0.6)[..., None], np.array([255, 250, 225.]), sky)

    is_sky = first >= D
    idx = np.minimum(first, D - 1)
    img = colors[idx, np.arange(W)[None, :]]
    img = np.where(is_sky[..., None], sky, img)
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    if not with_depth:
        return img
    info = {"m": m, "z": z, "horizon": horizon, "focal": focal, "cam_h": cam_h, "ex": ex,
            "cx": cxm, "cy": cym, "fwd": fwd, "right": right, "W": W, "H": H, "far": far}
    return img, info


def peak_labels(terrain, cam, peaks, info, fines=None):
    """見えている山頂の画面上の位置を返す: [(x, y, 山名, 標高, 距離)]。
    手前の地形に隠れている山は入れない。"""
    out = []
    if not peaks:
        return out
    W, H, focal, horizon = info["W"], info["H"], info["focal"], info["horizon"]
    m, z = info["m"], info["z"]
    fwd, right = info["fwd"], info["right"]
    for p in peaks:
        x, y = terrain.to_xy(p["lon"], p["lat"])
        dx, dy = x - info["cx"], y - info["cy"]
        depth = dx * fwd[0] + dy * fwd[1]
        if depth < 30 or depth > info["far"]:
            continue
        side = dx * right[0] + dy * right[1]
        sx = W / 2 + side / depth * focal
        if not (0 <= sx < W):
            continue
        # 山名の位置が少しずれていても山頂に合わせる(まわりで一番高い所)
        radius = max(40.0, depth * 0.006)
        h = None
        for t in sorted(fines or [], key=lambda t: min(t.cx, t.cy)):
            if t.contains(p["lon"], p["lat"]):
                h = t.max_height_near(p["lon"], p["lat"], radius)
                break
        if h is None:
            h = terrain.max_height_near(p["lon"], p["lat"], radius)
        if h is None:
            continue
        drop = depth ** 2 / (2 * EARTH_R) * (1 - REFRACTION)
        sy = horizon - (h * info["ex"] - drop - info["cam_h"]) / depth * focal
        if not (0 <= sy < H):
            continue
        # 山頂のまわりより手前の地形が、山頂より上まで届いていたら隠れている
        d = int(np.searchsorted(z, depth - radius * 2.5)) - 1
        if d >= 0 and sy > m[d, int(sx)] + max(3.0, H * 0.006):
            continue
        ele = p["ele"] if p.get("ele") is not None else h
        out.append((float(sx), float(sy), p["name"], float(ele), float(depth)))
    return out


def direction_name(yaw):
    names = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
             "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
    return names[int(((yaw % 360) + 11.25) // 22.5) % 16]


def bearing(lon1, lat1, lon2, lat2):
    """地点1から地点2への方位角(度)"""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


# ======================================================================
#  鳥瞰図の窓
# ======================================================================
import threading

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)


def _to_qimage(rgb):
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()


class Canvas(QWidget):
    """景色を表示し、マウスとキーの操作を受け取る"""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.image = None
        self.message = ""
        self.labels = []            # [(x, y, 山名, 標高, 距離)] 画像の座標
        self.vertical = True        # 山名を縦書きにする
        self.credit = ""
        self._last = None
        self.setMinimumSize(480, 270)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(200, 215, 232))
        if self.image is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(QRectF(self.rect()), self.image)
        if self.image is not None and self.labels:
            self._draw_labels(p)
        if self.credit:
            f = QFont()
            f.setPointSize(8)
            p.setFont(f)
            w = p.fontMetrics().horizontalAdvance(self.credit) + 10
            r = QRectF(self.width() - w - 4, self.height() - 18, w, 16)
            p.fillRect(r, QColor(255, 255, 255, 170))
            p.setPen(QColor(60, 60, 60))
            p.drawText(r, Qt.AlignCenter, self.credit)
        if self.message:
            f = QFont()
            f.setPointSize(11)
            p.setFont(f)
            r = QRectF(0, self.height() / 2 - 20, self.width(), 40)
            p.fillRect(r, QColor(255, 255, 255, 200))
            p.setPen(QColor(40, 40, 40))
            p.drawText(r, Qt.AlignCenter, self.message)
        # 画面中央の印
        p.setPen(QColor(255, 255, 255, 160))
        c = QPointF(self.width() / 2, self.height() / 2)
        p.drawLine(c + QPointF(-8, 0), c + QPointF(8, 0))
        p.drawLine(c + QPointF(0, -8), c + QPointF(0, 8))

    # 縦書きのとき向きを90度回して描く文字
    ROTATE_CHARS = set("ー－-—〜~～（）()「」[]［］…=＝")

    def _draw_labels(self, p):
        if self.vertical:
            self._draw_labels_vertical(p)
        else:
            self._draw_labels_horizontal(p)

    def _draw_vertical_text(self, p, text, cx, top, fm):
        """1文字ずつ縦に並べて描く。描いた高さを返す"""
        ch = fm.height() * 0.92
        y = top
        for c in text:
            if c in self.ROTATE_CHARS:
                p.save()
                p.translate(cx, y + ch / 2)
                p.rotate(90)
                p.drawText(QRectF(-ch / 2, -ch / 2, ch, ch), Qt.AlignCenter, c)
                p.restore()
            else:
                p.drawText(QRectF(cx - ch / 2, y, ch, ch), Qt.AlignCenter, c)
            y += ch
        return y - top

    def _draw_labels_vertical(self, p):
        """カシミール展望図のような縦書きの山名。上にそろえて並べ、山頂と線で結ぶ。
        混んでいる所は左右に振り分ける。"""
        sx = self.width() / self.image.width()
        sy = self.height() / self.image.height()
        name_font = QFont()
        name_font.setPointSize(10)
        name_font.setBold(True)
        ele_font = QFont()
        ele_font.setPointSize(8)
        p.setFont(name_font)
        fm_name = p.fontMetrics()
        p.setFont(ele_font)
        fm_ele = p.fontMetrics()
        col_w = fm_name.height() + 4             # 1列の幅
        top = 8.0

        # 高い山から、画面の幅に入る数だけ選ぶ
        cand = sorted(self.labels, key=lambda l: -l[3])
        cand = cand[:max(1, int(self.width() / (col_w + 2)))]
        items, side = [], []
        for x, y, name, ele, dist in cand:
            x, y = x * sx, y * sy
            ele_text = f"{ele:.0f}"
            h = (len(name) * fm_name.height() * 0.92 + 4 + len(ele_text) * fm_ele.height() * 0.92 + 6)
            if top + h > y - 10:        # 山頂が高すぎて上に置けない → 山頂の横に小さく横書き
                side.append((x, y, f"{name} {ele:,.0f}m"))
                continue
            items.append({"px": x, "py": y, "name": name, "ele": ele_text, "h": h, "x": x})
        if not items:
            self._draw_side_labels(p, side, ele_font, fm_ele)
            return

        # 横に並べ直す: 重なったら右へずらし、はみ出した分は全体を左へ戻す
        items.sort(key=lambda it: it["px"])
        gap = col_w + 2
        for _ in range(3):
            for i in range(1, len(items)):
                items[i]["x"] = max(items[i]["x"], items[i - 1]["x"] + gap)
            over = items[-1]["x"] - (self.width() - col_w / 2 - 2)
            if over > 0:
                items[-1]["x"] -= over
                for i in range(len(items) - 2, -1, -1):
                    items[i]["x"] = min(items[i]["x"], items[i + 1]["x"] - gap)
            # 群れごとに、もとの位置の真ん中へ寄せる
            i = 0
            while i < len(items):
                j = i
                while j + 1 < len(items) and items[j + 1]["x"] - items[j]["x"] <= gap + 0.5:
                    j += 1
                want = sum(it["px"] for it in items[i:j + 1]) / (j - i + 1)
                have = sum(it["x"] for it in items[i:j + 1]) / (j - i + 1)
                shift = want - have
                lo = col_w / 2 + 2 - items[i]["x"]
                hi = self.width() - col_w / 2 - 2 - items[j]["x"]
                shift = max(lo, min(hi, shift))
                if i > 0:
                    shift = max(shift, items[i - 1]["x"] + gap - items[i]["x"])
                for it in items[i:j + 1]:
                    it["x"] += shift
                i = j + 1

        p.setRenderHint(QPainter.Antialiasing)
        for it in items:
            x, bottom = it["x"], top + it["h"]
            # 山頂から名前まで(ずらした所は斜めに)
            p.setPen(QPen(QColor(255, 255, 255, 230), 1.2))
            mid = bottom + 6
            p.drawLine(QPointF(it["px"], it["py"] - 3), QPointF(it["px"], max(mid + 4, it["py"] - 14)))
            p.drawLine(QPointF(it["px"], max(mid + 4, it["py"] - 14)), QPointF(x, mid))
            p.drawLine(QPointF(x, mid), QPointF(x, bottom))
            # 名前の札
            r = QRectF(x - col_w / 2, top, col_w, it["h"])
            p.fillRect(r, QColor(255, 255, 255, 200))
            p.setPen(QColor(35, 35, 35))
            p.setFont(name_font)
            used = self._draw_vertical_text(p, it["name"], x, top + 2, fm_name)
            p.setFont(ele_font)
            p.setPen(QColor(150, 40, 30))
            self._draw_vertical_text(p, it["ele"], x, top + 2 + used + 4, fm_ele)
            # 山頂の点
            p.setBrush(QColor(200, 40, 40))
            p.setPen(QColor(255, 255, 255))
            p.drawEllipse(QPointF(it["px"], it["py"]), 3, 3)
        self._draw_side_labels(p, side, ele_font, fm_ele)

    def _draw_side_labels(self, p, side, ele_font, fm_ele):
        """上に置けなかった山名を、山頂の横に小さく横書きで描く(縦書きの札より手前に)"""
        if not side:
            return
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(ele_font)
        placed = []
        for x, y, text in side:
            w, h = fm_ele.horizontalAdvance(text) + 6, fm_ele.height() + 2
            r = QRectF(x + 6, y - h / 2, w, h)
            if r.right() > self.width():
                r.moveRight(x - 6)
            if any(r.intersects(o) for o in placed):
                continue
            placed.append(r)
            p.fillRect(r, QColor(255, 255, 255, 200))
            p.setPen(QColor(35, 35, 35))
            p.drawText(r, Qt.AlignCenter, text)
            p.setBrush(QColor(200, 40, 40))
            p.setPen(QColor(255, 255, 255))
            p.drawEllipse(QPointF(x, y), 3, 3)

    def _draw_labels_horizontal(self, p):
        """山名を、重ならないように高さをずらして描く"""
        sx = self.width() / self.image.width()
        sy = self.height() / self.image.height()
        f = QFont()
        f.setPointSize(10)
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        placed = []
        p.setRenderHint(QPainter.Antialiasing)
        # 高い山を優先して場所を取る
        for x, y, name, ele, dist in sorted(self.labels, key=lambda l: -l[3])[:60]:
            x, y = x * sx, y * sy
            text = f"{name} {ele:,.0f}m"
            w, h = fm.horizontalAdvance(text) + 8, fm.height() + 2
            for k in range(8):
                top = y - 26 - h - k * (h + 2)
                if top < 2:
                    break
                r = QRectF(x - w / 2, top, w, h)
                if not any(r.intersects(o) for o in placed):
                    break
            else:
                continue
            if top < 2:
                continue
            placed.append(r)
            p.setPen(QColor(255, 255, 255, 220))
            p.drawLine(QPointF(x, y - 2), QPointF(x, r.bottom()))
            p.fillRect(r, QColor(255, 255, 255, 190))
            p.setPen(QColor(40, 40, 40))
            p.drawText(r, Qt.AlignCenter, text)
            p.setBrush(QColor(200, 40, 40))
            p.setPen(QColor(255, 255, 255))
            p.drawEllipse(QPointF(x, y), 3, 3)

    def mousePressEvent(self, e):
        self._last = e.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.position() - self._last
        self._last = e.position()
        # ふつうは「景色をつかんで動かす」向き(マウスを右へ動かすと景色も右へ動く)。
        # 反転するとゲームの視点操作と同じ向き(右へ動かすと右を向く)
        k = -1.0 if self.owner.invert_drag else 1.0
        if e.buttons() & Qt.LeftButton:
            self.owner.turn(-d.x() * 0.25 * k, d.y() * 0.2 * k)
        elif e.buttons() & (Qt.RightButton | Qt.MiddleButton):
            self.owner.move(d.y() * 0.004 * k, -d.x() * 0.004 * k)

    def mouseReleaseEvent(self, e):
        self._last = None
        self.setCursor(Qt.OpenHandCursor)
        self.owner.request_full()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120
        if e.modifiers() & Qt.ShiftModifier:
            self.owner.climb(1.15 ** steps)
        else:
            self.owner.move(steps * 0.03, 0)

    def keyPressEvent(self, e):
        k = e.key()
        o = self.owner
        moves = {Qt.Key_W: (0.03, 0), Qt.Key_S: (-0.03, 0), Qt.Key_A: (0, -0.03), Qt.Key_D: (0, 0.03)}
        if k in moves:
            o.move(*moves[k])
        elif k == Qt.Key_Q:
            o.climb(1.15)
        elif k == Qt.Key_E:
            o.climb(1 / 1.15)
        elif k == Qt.Key_Left:
            o.turn(-5, 0)
        elif k == Qt.Key_Right:
            o.turn(5, 0)
        elif k == Qt.Key_Up:
            o.turn(0, 3)
        elif k == Qt.Key_Down:
            o.turn(0, -3)
        else:
            return super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self.owner.request_full()


class BirdWindow(QWidget):
    """鳥瞰図の窓。カメラが変わると camera_changed で知らせる"""
    camera_changed = Signal(object)
    closed = Signal()
    _terrain_ready = Signal(int, object)
    _near_ready = Signal(int, object)
    _frame_ready = Signal(int, object)
    _light_ready = Signal(int, object)
    _peaks_ready = Signal(int, object)

    FOVS = [30, 45, 60, 75, 90]
    EXAGS = ["1倍", "1.5倍", "2倍", "3倍", "5倍", "10倍"]
    DISTS = ["5 km", "10 km", "20 km", "40 km"]

    def __init__(self, parent, tiles, cam, title="鳥瞰図", online_ua=None):
        super().__init__(parent, Qt.Window)
        self.online_ua = online_ua          # ネットの標高タイルで補うとき、通信に使う名前
        self.setWindowTitle(title)
        self.resize(1000, 640)
        self.tiles = tiles
        self.cam = cam
        self.terrain = None
        self.terrain_gen = 0
        self.building = False
        self._terrain_ready.connect(self._apply_terrain, Qt.QueuedConnection)
        self.near = []                  # 視点の近くの細かいデータ(何段か)
        self.near_gen = 0
        self.near_building = False
        self._near_again = False
        self._near_ready.connect(self._apply_near, Qt.QueuedConnection)
        self.frame_gen = 0
        self._frame_ready.connect(self._apply_frame, Qt.QueuedConnection)
        self.extra_peaks = []           # 視点のまわりで取得した山名
        self.peak_center = None
        self.peak_gen = 0
        self.peak_credit = ""
        self._peaks_ready.connect(self._apply_peaks, Qt.QueuedConnection)

        self.canvas = Canvas(self)
        self.info = QLabel("")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.alt = QSlider(Qt.Horizontal)
        self.alt.setRange(0, 1000)        # 対数目盛り 2m〜8000m
        self.alt.setFixedWidth(160)
        self.alt_label = QLabel()
        self.alt.valueChanged.connect(self._alt_changed)
        self.fov_box = QComboBox()
        self.fov_box.addItems([f"{v}°" for v in self.FOVS])
        self.ex_box = QComboBox()
        self.ex_box.addItems(self.EXAGS)
        self.dist_box = QComboBox()
        self.dist_box.addItems(self.DISTS)
        self.haze_box = QCheckBox("霞")
        self.ground_box = QComboBox()
        self.ground_box.addItems(photo.GROUND_NAMES)
        self.ground_box.setToolTip("地面に貼るもの（写真・地図はネットから取得します）")
        self.ground = "段彩"
        self._ground_dirty = False
        self.peak_box = QCheckBox("山名")
        self.peak_box.setChecked(True)
        self.peak_box.toggled.connect(lambda _on: (self.ensure_peaks(), self.redraw(full=True)))
        self.peaks = []
        self.vertical_box = QCheckBox("縦書き")
        self.vertical_box.setChecked(True)
        self.vertical_box.setToolTip("山名を縦書きにして上にそろえる（カシミール展望図風）")
        self.vertical_box.toggled.connect(self._vertical_changed)
        from PySide6.QtCore import QSettings
        self.settings = QSettings("topomiru", "topomiru")
        self.invert_drag = self.settings.value("bird_invert_drag", False, type=bool)
        self.invert_box = QCheckBox("ドラッグを反転")
        self.invert_box.setChecked(self.invert_drag)
        self.invert_box.setToolTip("オフ：景色をつかんで動かす（マウスを右へ動かすと景色も右へ）\n"
                                   "オン：視点を動かす（マウスを右へ動かすと右を向く）")
        self.invert_box.toggled.connect(self._invert_changed)
        save = QPushButton("画像で保存")
        save.clicked.connect(self.save_image)

        row = QHBoxLayout()
        for w in (QLabel("高度(地面から)"), self.alt, self.alt_label, QLabel("  画角"), self.fov_box,
                  QLabel("  高さの強調"), self.ex_box, QLabel("  見える距離"), self.dist_box,
                  self.haze_box, self.peak_box, self.vertical_box, QLabel("  地面"), self.ground_box):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.invert_box)
        row.addWidget(save)
        # ---------- 光(太陽) ----------
        from PySide6.QtCore import QDate
        from PySide6.QtWidgets import QDateEdit
        self.light = sun.FIXED
        self.light_gen = 0
        self._light_ready.connect(self._apply_light, Qt.QueuedConnection)
        self.light_box = QComboBox()
        self.light_box.addItems(["北西から（固定）", "太陽（日時）"])
        self.date_edit = QDateEdit(QDate.currentDate())
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy/MM/dd")
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 24 * 6 - 1)          # 10分きざみ
        from datetime import datetime as _dt
        now = _dt.now(sun.JST)
        self.time_slider.setValue((now.hour * 60 + now.minute) // 10)
        self.time_slider.setFixedWidth(220)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(42)
        rise_btn = QPushButton("日の出")
        set_btn = QPushButton("日の入り")
        rise_btn.clicked.connect(lambda: self._jump_sun(True))
        set_btn.clicked.connect(lambda: self._jump_sun(False))
        self.sun_label = QLabel()
        self.sun_widgets = [self.date_edit, self.time_slider, self.time_label, rise_btn, set_btn]
        self.light_timer = QTimer(self, singleShot=True, interval=180)
        self.light_timer.timeout.connect(self.relight)
        self.light_box.currentIndexChanged.connect(self._light_changed)
        self.date_edit.dateChanged.connect(self._light_changed)
        self.time_slider.valueChanged.connect(self._light_changed)
        row2 = QHBoxLayout()
        for w in [QLabel("光"), self.light_box] + self.sun_widgets + [self.sun_label]:
            row2.addWidget(w)
        row2.addStretch(1)
        help_ = QLabel("ドラッグ：景色をつかんで向きを変える　右ドラッグ：景色をつかんで移動　ホイール：前進・後退（Shift+ホイール：上昇・下降）"
                       "　W/A/S/D：移動　Q/E：上昇・下降　矢印：向き")
        help_.setStyleSheet("color: #666;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(row)
        lay.addLayout(row2)
        lay.addWidget(self.info)
        lay.addWidget(help_)

        self._set_controls()
        self._update_light(apply=False)
        self.fov_box.currentIndexChanged.connect(self._controls_changed)
        self.ex_box.currentIndexChanged.connect(self._controls_changed)
        self.dist_box.currentIndexChanged.connect(self._controls_changed)
        self.haze_box.toggled.connect(self._controls_changed)
        self.ground_box.currentTextChanged.connect(self._ground_changed)

        self.full_timer = QTimer(self, singleShot=True, interval=160)
        self.full_timer.timeout.connect(lambda: self.redraw(full=True))
        self.ensure_terrain()
        self.ensure_peaks()

    # ---------- 調整欄 ----------
    @staticmethod
    def _alt_from_slider(v):
        return 2.0 * (4000 ** (v / 1000))

    @staticmethod
    def _slider_from_alt(a):
        return int(round(math.log(max(a, 2.0) / 2.0) / math.log(4000) * 1000))

    def _set_controls(self):
        c = self.cam
        self.alt.blockSignals(True)
        self.alt.setValue(self._slider_from_alt(c.agl))
        self.alt.blockSignals(False)
        self.alt_label.setText(f"{c.agl:,.0f} m")
        self.fov_box.setCurrentIndex(min(range(len(self.FOVS)), key=lambda i: abs(self.FOVS[i] - c.fov)))
        exs = [float(s.replace("倍", "")) for s in self.EXAGS]
        self.ex_box.setCurrentIndex(min(range(len(exs)), key=lambda i: abs(exs[i] - c.exaggeration)))
        ds = [float(s.split()[0]) * 1000 for s in self.DISTS]
        self.dist_box.setCurrentIndex(min(range(len(ds)), key=lambda i: abs(ds[i] - c.distance)))
        self.haze_box.setChecked(c.haze)

    def _alt_changed(self, v):
        self.cam.agl = self._alt_from_slider(v)
        self.alt_label.setText(f"{self.cam.agl:,.0f} m")
        self.ensure_near()
        self.changed()

    def _controls_changed(self, *_):
        c = self.cam
        c.fov = float(self.FOVS[self.fov_box.currentIndex()])
        c.exaggeration = float(self.ex_box.currentText().replace("倍", ""))
        c.distance = float(self.dist_box.currentText().split()[0]) * 1000
        c.haze = self.haze_box.isChecked()
        self.ensure_terrain()
        self.ensure_near()
        self.changed(full=True)

    # ---------- 光(太陽) ----------
    def _selected_datetime(self):
        from datetime import datetime as _dt
        d = self.date_edit.date()
        m = self.time_slider.value() * 10
        return _dt(d.year(), d.month(), d.day(), m // 60, m % 60, tzinfo=sun.JST)

    def _update_light(self, apply=True):
        on = self.light_box.currentIndex() == 1
        for w in self.sun_widgets:
            w.setVisible(on)
        dt = self._selected_datetime()
        self.time_label.setText(dt.strftime("%H:%M"))
        if on:
            az, alt = sun.sun_position(dt, self.cam.lat, self.cam.lon)
            self.light = sun.Light(az, alt, sun=True)
        else:
            self.light = sun.FIXED
        self.sun_label.setText(sun.describe(self.light))
        if apply:
            self.light_timer.start()

    def _light_changed(self, *_):
        self._update_light()

    def _jump_sun(self, rise):
        """その日・その場所の日の出(日の入り)の少しあと(前)に時刻を合わせる"""
        r, s_ = sun.sunrise_sunset(self._selected_datetime().date(), self.cam.lat, self.cam.lon)
        t = r if rise else s_
        if t is None:
            return
        minutes = t.hour * 60 + t.minute + (10 if rise else -10)
        self.time_slider.setValue(max(0, min(24 * 6 - 1, round(minutes / 10))))

    def relight(self):
        """地形を作り直さずに、光だけ当て直す(裏で計算)"""
        if self.terrain is None or self.terrain.base is None:
            return
        self.light_gen += 1
        gen = self.light_gen
        light = self.light
        ters = [self.terrain] + list(self.near)

        def job():
            try:
                self._light_ready.emit(gen, [(t, t.lit_levels(light)) for t in ters] + [light])
            except Exception as e:
                self._light_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_light(self, gen, result):
        if gen != self.light_gen or isinstance(result, Exception):
            return
        light = result[-1]
        for ter, levels in result[:-1]:
            ter.levels = levels
            ter.light_key = light.key
        self.redraw(full=True)

    def _invert_changed(self, on):
        self.invert_drag = on
        self.settings.setValue("bird_invert_drag", on)

    def _vertical_changed(self, on):
        self.canvas.vertical = on
        self.canvas.update()

    def _ground_changed(self, name):
        self.ground = name
        self._ground_dirty = True
        self.ensure_terrain()
        self._update_credit()

    # ---------- カメラ操作 ----------
    def turn(self, dyaw, dpitch):
        self.cam.yaw = (self.cam.yaw + dyaw) % 360
        self.cam.pitch = max(-80.0, min(30.0, self.cam.pitch + dpitch))
        self.changed()

    def move(self, forward, side):
        """forward, side は見える距離に対する割合"""
        c = self.cam
        step = max(30.0, min(c.distance, c.agl * 8 + 200))
        a = math.radians(c.yaw)
        de = (math.sin(a) * forward + math.cos(a) * side) * step
        dn = (math.cos(a) * forward - math.sin(a) * side) * step
        c.lat += dn / 110940.0
        c.lon += de / (111320.0 * math.cos(math.radians(c.lat)))
        self.ensure_terrain()
        self.ensure_near()
        self.ensure_peaks()
        if self.light.sun:
            self._update_light(apply=False)    # 場所が変わると太陽の位置もわずかに変わる(当て直しは大きく動いたときの作り直しで)
        self.changed()

    def climb(self, factor):
        self.cam.agl = max(2.0, min(8000.0, self.cam.agl * factor))
        self._set_controls()
        self.ensure_near()
        self.changed()

    def set_camera(self, cam):
        self.cam = cam
        self._set_controls()
        self.ensure_terrain()
        self.ensure_near()
        self.ensure_peaks()
        self.changed(full=True)

    # ---------- 地形データ ----------
    def ensure_terrain(self):
        """視点のまわりのデータが足りなければ、裏で作り直す"""
        c = self.cam
        need = c.distance * 1.1
        t = self.terrain
        if t is not None and not self.building and not self._ground_dirty:
            x, y = t.to_xy(c.lon, c.lat)
            margin = min(x, y, t.nx * t.cx - x, t.ny * t.cy - y)
            if margin >= need * 0.75 or getattr(t, "radius", 0) >= need * 1.6:
                return
        if self.building:
            self._rebuild_again = True
            return
        fail = getattr(self, "_fail_at", None)      # データがない場所で何度も作り直さない
        if fail is not None and abs(fail[0] - c.lon) * 111320 * math.cos(math.radians(c.lat)) \
                + abs(fail[1] - c.lat) * 110940 < need * 0.5:
            return
        self.building = True
        self._rebuild_again = False
        self.terrain_gen += 1
        gen = self.terrain_gen
        lon, lat, radius = c.lon, c.lat, need * 1.4
        tiles, ua = self.tiles, self.online_ua
        ground = self.ground
        light = self.light
        self._ground_dirty = False
        if t is None:
            self.canvas.message = ("地形データを準備しています…（標高タイルを取得中）" if self.online_ua
                                   else "地形データを準備しています…")
            self.canvas.update()

        def job():
            try:
                cell = 2 * radius / math.sqrt(6_000_000)
                ter = build_terrain(gather_tiles(tiles, lon, lat, radius, cell, ua), lon, lat, radius,
                                    ground=ground, ua=ua, light=light)
                ter.radius = radius
                self._terrain_ready.emit(gen, ter)
            except Exception as e:
                self._terrain_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_terrain(self, gen, result):
        self.building = False
        if isinstance(result, Exception):
            self._fail_at = (self.cam.lon, self.cam.lat)
            if self.terrain is None:
                self.canvas.message = "このあたりには標高データがありません"
                self.canvas.update()
        else:
            self._fail_at = None
            colors_changed = (self.terrain is None
                              or self.terrain.value_range != result.value_range
                              or getattr(self.terrain, "ground", None) != result.ground)
            self.terrain = result
            if colors_changed:          # 色の基準が変わったら近くのデータも作り直す
                self.near = []
            self.ensure_near()
            self.canvas.message = ""
            self.redraw(full=True)
            if result.light_key != self.light.key:
                self.relight()
        if getattr(self, "_rebuild_again", False):
            self.ensure_terrain()

    def ensure_near(self):
        """視点の近くの細かいデータ(何段か)を、必要なら裏で作り直す"""
        if self.terrain is None:
            return
        c = self.cam
        if self.near:
            n = min(self.near, key=lambda t: t.radius)      # 一番細かい段
            x, y = n.to_xy(c.lon, c.lat)
            margin = min(x, y, n.nx * n.cx - x, n.ny * n.cy - y)
            if margin >= n.radius * 0.45:
                return
        if self.near_building:
            self._near_again = True
            return
        self.near_building = True
        self._near_again = False
        self.near_gen += 1
        gen = self.near_gen
        lon, lat = c.lon, c.lat
        tiles, vr, coarse_r = self.tiles, self.terrain.value_range, self.terrain.radius
        ua = self.online_ua
        ground = self.terrain.ground
        light = self.light

        def job():
            try:
                fines = []
                radii = fine_radii(tiles, lon, lat, coarse_r, online=bool(ua))
                for r in reversed(radii):           # 広い段から作って、できた段から使う
                    src = gather_tiles(tiles, lon, lat, r, 2 * r / math.sqrt(FINE_CELLS), ua)
                    fines.append(build_terrain(src, lon, lat, r, max_cells=FINE_CELLS, value_range=vr,
                                               ground=ground, ua=ua, light=light))
                    self._near_ready.emit(gen, (list(fines), len(fines) == len(radii)))
                if not radii:
                    self._near_ready.emit(gen, ([], True))
            except Exception as e:
                self._near_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_near(self, gen, result):
        if gen != self.near_gen:
            return
        if isinstance(result, Exception):
            self.near_building = False
        else:
            fines, finished = result
            self.near = fines
            self.redraw(full=True)
            if any(f.light_key != self.light.key for f in fines):
                self.relight()
            if finished:
                self.near_building = False
        if not self.near_building and self._near_again:
            self.ensure_near()

    # ---------- 描画 ----------
    def changed(self, full=False):
        self.camera_changed.emit(self.cam)
        self.redraw(full=full)
        if not full:
            self.full_timer.start()

    def request_full(self):
        self.full_timer.start(60)

    def redraw(self, full=True):
        """full=False は操作中の下書き(半分の解像度ですぐ描く)、
        full=True はきれいな絵(裏で描いて、できたら差し替える)"""
        self._update_info()
        if self.terrain is None:
            return
        w, h = self.canvas.width(), self.canvas.height()
        self.frame_gen += 1
        gen = self.frame_gen
        peaks = self.all_peaks() if self.peak_box.isChecked() else []
        if not full:
            img, info = render_view(self.terrain, self.cam, max(64, w // 2), max(36, h // 2),
                                    steps=420, near=self.near, with_depth=True, light=self.light)
            self.canvas.image = _to_qimage(img)
            self.canvas.labels = peak_labels(self.terrain, self.cam, peaks, info, self.near)
            self.canvas.update()
            return
        import copy
        ter, cam, near, light = self.terrain, copy.copy(self.cam), list(self.near), self.light

        def job():
            try:
                img, info = render_view(ter, cam, max(64, w), max(36, h), near=near, with_depth=True,
                                        light=light)
                self._frame_ready.emit(gen, (img, peak_labels(ter, cam, peaks, info, near)))
            except Exception as e:
                self._frame_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_frame(self, gen, result):
        if gen != self.frame_gen or isinstance(result, Exception):
            return                  # その間にカメラが動いた
        img, labels = result
        self.canvas.image = _to_qimage(img)
        self.canvas.labels = labels
        self.canvas.update()

    def set_peaks(self, peaks, credit=""):
        self.peaks = peaks or []
        self.peak_credit = credit or peakdata.CREDIT
        self._update_credit()
        self.ensure_peaks()
        self.redraw(full=True)

    def all_peaks(self):
        """もらった山名と、視点のまわりで取得した山名を合わせる(重複は除く)"""
        seen, out = set(), []
        for p in list(self.peaks) + list(self.extra_peaks):
            key = (p["name"], round(p["lat"], 3), round(p["lon"], 3))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def _update_credit(self):
        parts = []
        if self.online_ua:
            parts.append(demtiles.CREDIT)
        if getattr(self, "ground", "段彩") != "段彩":
            parts.append(photo.CREDIT)
        if self.all_peaks():
            parts.append(self.peak_credit or peakdata.CREDIT)
        self.canvas.credit = "　".join(parts)

    def ensure_peaks(self):
        """視点のまわりの山名がなければ取得する(15km 以上動いたら取り直す)"""
        if not self.peak_box.isChecked():
            return
        c = self.cam
        if self.peak_center is not None:
            lon0, lat0 = self.peak_center
            moved = math.hypot((c.lon - lon0) * 111320 * math.cos(math.radians(c.lat)),
                               (c.lat - lat0) * 110940)
            if moved < 15000:
                return
        self.peak_center = (c.lon, c.lat)
        self.peak_gen += 1
        gen = self.peak_gen
        r = max(c.distance, 20000) * 1.3
        dlat = r / 110940.0
        dlon = r / (111320.0 * math.cos(math.radians(c.lat)))
        bbox = (c.lon - dlon, c.lat - dlat, c.lon + dlon, c.lat + dlat)
        ua = self.online_ua or "TOPOMIRU"

        def job():
            try:
                self._peaks_ready.emit(gen, peakdata.in_bbox(peakdata.fetch_peaks(bbox, ua), bbox))
            except Exception as e:
                self._peaks_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_peaks(self, gen, result):
        if gen != self.peak_gen:
            return
        if isinstance(result, Exception):
            self.peak_center = None         # 次に動いたときにもう一度試す
            return
        self.extra_peaks = result
        self._update_credit()
        self.redraw(full=True)

    def _update_info(self):
        c = self.cam
        g = self.terrain.height_at(c.lon, c.lat) if self.terrain else 0.0
        self.info.setText(
            f"視点 {c.lat:.5f}, {c.lon:.5f}　地面の標高 {g:,.0f} m　視点の標高 {g + c.agl:,.0f} m　｜　"
            f"向き {direction_name(c.yaw)}（{c.yaw:.0f}°）　"
            + (f"見下ろし {-c.pitch:.0f}°" if c.pitch < 0 else f"見上げ {c.pitch:.0f}°" if c.pitch > 0 else "水平"))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.full_timer.start()

    def showEvent(self, e):
        super().showEvent(e)
        self.canvas.setFocus()

    def save_image(self):
        if self.terrain is None:
            return
        import os
        path, _ = QFileDialog.getSaveFileName(self, "鳥瞰図を画像で保存",
                                              os.path.expanduser("~/鳥瞰図.png"), "PNG画像 (*.png)")
        if path:
            self.canvas.grab().save(path)       # 山名も含めて今の画面を保存

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)
