"""
断面図(高低グラフ)の計算と表示。
"""

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

import dem_reader

EARTH_R = 6371008.8
MAX_SAMPLES = 4000


@dataclass
class Profile:
    dist: np.ndarray     # 始点からの距離(m)
    elev: np.ndarray     # 標高(m)、データなしは NaN
    lons: np.ndarray
    lats: np.ndarray
    kind: np.ndarray
    vertex_dist: list    # 折れ曲がり点の距離(m)

    @property
    def total(self):
        return float(self.dist[-1]) if self.dist.size else 0.0

    def stats(self):
        v = np.isfinite(self.elev)
        if not v.any():
            return None
        e = self.elev
        i_max = int(np.nanargmax(e))
        i_min = int(np.nanargmin(e))
        up, down = climb(self.dist, e)
        first = e[v][0]
        last = e[v][-1]
        return {
            "total": self.total,
            "max": float(e[i_max]), "max_at": float(self.dist[i_max]),
            "min": float(e[i_min]), "min_at": float(self.dist[i_min]),
            "up": up, "down": down,
            "start": float(first), "end": float(last),
        }


SMOOTH_M = 20.0       # この距離の範囲で標高をならす
THRESHOLD_M = 1.0     # これより小さな上り下りは数えない


def climb(dist, elev, smooth_m=SMOOTH_M, threshold=THRESHOLD_M):
    """累積標高(上り・下り)。細かい凸凹(データの細かさや誤差)まで足し算しないように、
    距離 smooth_m の範囲でならしてから、threshold より小さな上下を無視して数える。
    データのない所で区切って、区間ごとに数える。"""
    up = down = 0.0
    valid = np.isfinite(elev)
    n = len(elev)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        d, e = dist[i:j], elev[i:j].astype(np.float64)
        if len(e) >= 2:
            step = max(float(np.median(np.diff(d))), 1e-6)
            k = max(1, int(round(smooth_m / step)))
            if k > 1 and len(e) > k:
                pad = np.pad(e, (k // 2, k - 1 - k // 2), mode="edge")
                e = np.convolve(pad, np.ones(k) / k, mode="valid")
            ref = e[0]                      # ここから threshold 以上動いたら数える
            for x in e[1:]:
                if x - ref >= threshold:
                    up += x - ref
                    ref = x
                elif ref - x >= threshold:
                    down += ref - x
                    ref = x
        i = j
    return float(up), float(down)


def haversine(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.minimum(1.0, a)))


def sample_elevation(tiles, lons, lats):
    """各地点の標高を、その場所で一番細かいデータから取り出す(最近傍)"""
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    elev = np.full(lons.shape, np.nan, dtype=np.float32)
    kind = np.zeros(lons.shape, dtype=np.int8)
    bbox = (lons.min(), lats.min(), lons.max(), lats.max())
    for t in sorted(dem_reader.tiles_in(tiles, bbox), key=lambda t: -(t.dlat * t.dlon)):
        inside = (lons >= t.lon_w) & (lons < t.lon_e) & (lats > t.lat_s) & (lats <= t.lat_n)
        if not inside.any():
            continue
        r = np.clip(((t.lat_n - lats[inside]) / t.dlat).astype(int), 0, t.elev.shape[0] - 1)
        c = np.clip(((lons[inside] - t.lon_w) / t.dlon).astype(int), 0, t.elev.shape[1] - 1)
        k = t.kind[r, c]
        e = t.elev[r, c]
        has = k != dem_reader.KIND_NODATA
        idx = np.nonzero(inside)[0][has]
        elev[idx] = e[has]
        kind[idx] = k[has]
    elev[kind == dem_reader.KIND_SEA] = 0.0     # 海は標高0m
    return elev, kind


def compute_profile(tiles, points):
    """points=[(経度, 緯度), ...] の折れ線に沿った断面を計算する"""
    pts = np.array(points, dtype=np.float64)
    seg = haversine(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
    total = float(seg.sum())
    near = dem_reader.tiles_in(tiles, (pts[:, 0].min(), pts[:, 1].min(),
                                       pts[:, 0].max(), pts[:, 1].max()))
    cell = min((t.dlat * 110940.0 for t in near), default=10.0)   # 一番細かいマスの大きさ(m)
    step = max(cell * 0.7, total / MAX_SAMPLES, 0.5)

    lons, lats, dist, vdist = [], [], [], [0.0]
    done = 0.0
    for i, length in enumerate(seg):
        n = max(1, int(math.ceil(length / step)))
        t = np.linspace(0, 1, n, endpoint=False)
        lons.append(pts[i, 0] + (pts[i + 1, 0] - pts[i, 0]) * t)
        lats.append(pts[i, 1] + (pts[i + 1, 1] - pts[i, 1]) * t)
        dist.append(done + length * t)
        done += length
        vdist.append(done)
    lons.append([pts[-1, 0]])
    lats.append([pts[-1, 1]])
    dist.append([done])
    lons, lats, dist = np.concatenate(lons), np.concatenate(lats), np.concatenate(dist)
    elev, kind = sample_elevation(tiles, lons, lats)
    return Profile(dist=dist, elev=elev, lons=lons, lats=lats, kind=kind, vertex_dist=vdist)


def format_dist(m):
    return f"{m / 1000:.2f} km" if m >= 1000 else f"{m:.0f} m"


def nice_step(span, count=6):
    """目盛りの間隔を 1, 2, 5 × 10^n から選ぶ"""
    if span <= 0:
        return 1.0
    raw = span / count
    p = 10 ** math.floor(math.log10(raw))
    for k in (1, 2, 5, 10):
        if k * p >= raw:
            return k * p
    return 10 * p


class ProfileGraph(QWidget):
    """高低グラフ。マウスを当てた位置を hovered(経度, 緯度) で知らせる"""
    hovered = Signal(float, float)
    left = Signal()

    def __init__(self):
        super().__init__()
        self.profile = None
        self.hover_i = None
        self.setMouseTracking(True)
        self.setMinimumHeight(170)

    def set_profile(self, profile):
        self.profile = profile
        self.hover_i = None
        self.update()

    # ---------- 座標変換 ----------
    def _plot_rect(self):
        return QRectF(64, 14, max(10, self.width() - 64 - 18), max(10, self.height() - 14 - 34))

    def _ranges(self):
        p = self.profile
        e = p.elev[np.isfinite(p.elev)]
        lo, hi = float(e.min()), float(e.max())
        pad = max(2.0, (hi - lo) * 0.08)
        lo, hi = lo - pad, hi + pad
        if lo < 0 <= float(e.min()):
            lo = 0.0
        return 0.0, max(p.total, 1.0), lo, hi

    # ---------- 描画 ----------
    def paintEvent(self, _e):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(255, 255, 255))
        f = QFont()
        f.setPointSize(9)
        qp.setFont(f)
        p = self.profile
        if p is None or not np.isfinite(p.elev).any():
            qp.setPen(QColor(110, 110, 110))
            qp.drawText(self.rect(), Qt.AlignCenter,
                        "ツールバーの「断面図」を押して、地図上をクリックしてください\n"
                        "（ダブルクリックまたは右クリックで完成）" if p is None else
                        "この線の上には標高データがありません")
            return
        r = self._plot_rect()
        x0, x1, y0, y1 = self._ranges()

        def X(d):
            return r.left() + (d - x0) / (x1 - x0) * r.width()

        def Y(e):
            return r.bottom() - (e - y0) / (y1 - y0) * r.height()

        # 目盛り
        grid = QPen(QColor(225, 225, 225), 1)
        text = QColor(80, 80, 80)
        ys = nice_step(y1 - y0, 5)
        v = math.ceil(y0 / ys) * ys
        while v <= y1:
            qp.setPen(grid)
            qp.drawLine(QPointF(r.left(), Y(v)), QPointF(r.right(), Y(v)))
            qp.setPen(text)
            qp.drawText(QRectF(0, Y(v) - 8, r.left() - 6, 16), Qt.AlignRight | Qt.AlignVCenter,
                        f"{v:,.0f} m" if ys >= 1 else f"{v:,.1f} m")
            v += ys
        xs = nice_step(x1 - x0, max(2, int(r.width() / 90)))
        v = 0.0
        while v <= x1 + 1e-9:
            qp.setPen(grid)
            qp.drawLine(QPointF(X(v), r.top()), QPointF(X(v), r.bottom()))
            qp.setPen(text)
            label = f"{v / 1000:g} km" if xs >= 1000 or x1 >= 2000 else f"{v:g} m"
            qp.drawText(QRectF(X(v) - 40, r.bottom() + 4, 80, 16), Qt.AlignCenter, label)
            v += xs

        # 折れ曲がり点
        qp.setPen(QPen(QColor(200, 80, 80, 120), 1, Qt.DashLine))
        for d in p.vertex_dist[1:-1]:
            qp.drawLine(QPointF(X(d), r.top()), QPointF(X(d), r.bottom()))

        # 断面(データがない所で線を切る)
        grad = QLinearGradient(0, r.top(), 0, r.bottom())
        grad.setColorAt(0, QColor(190, 140, 90, 200))
        grad.setColorAt(1, QColor(120, 175, 100, 200))
        valid = np.isfinite(p.elev)
        i = 0
        n = len(p.elev)
        while i < n:
            if not valid[i]:
                i += 1
                continue
            j = i
            while j < n and valid[j]:
                j += 1
            line = QPainterPath()
            line.moveTo(X(p.dist[i]), Y(p.elev[i]))
            for k in range(i + 1, j):
                line.lineTo(X(p.dist[k]), Y(p.elev[k]))
            area = QPainterPath(line)
            area.lineTo(X(p.dist[j - 1]), r.bottom())
            area.lineTo(X(p.dist[i]), r.bottom())
            area.closeSubpath()
            qp.fillPath(area, QBrush(grad))
            qp.setPen(QPen(QColor(90, 60, 30), 1.6))
            qp.drawPath(line)
            i = j
        # 海・湖を青く
        qp.setPen(Qt.NoPen)
        for k_code, col in ((dem_reader.KIND_SEA, QColor(120, 175, 225, 160)),
                            (dem_reader.KIND_WATER, QColor(90, 150, 220, 160))):
            idx = np.nonzero(p.kind == k_code)[0]
            for k in idx:
                qp.fillRect(QRectF(X(p.dist[k]) - 1, r.bottom() - 4, 2, 4), col)

        qp.setPen(QPen(QColor(120, 120, 120), 1))
        qp.drawRect(r)

        # マウスの位置
        if self.hover_i is not None:
            k = self.hover_i
            x = X(p.dist[k])
            qp.setPen(QPen(QColor(220, 40, 40), 1))
            qp.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            e = p.elev[k]
            label = f"{format_dist(p.dist[k])}   " + ("データなし" if not np.isfinite(e) else f"{e:,.1f} m")
            if np.isfinite(e):
                qp.setBrush(QColor(220, 40, 40))
                qp.drawEllipse(QPointF(x, Y(e)), 4, 4)
            w = qp.fontMetrics().horizontalAdvance(label) + 12
            bx = min(max(x + 8, r.left()), r.right() - w)
            box = QRectF(bx, r.top() + 4, w, 20)
            qp.fillRect(box, QColor(255, 255, 255, 230))
            qp.setPen(QColor(40, 40, 40))
            qp.drawText(box, Qt.AlignCenter, label)

    # ---------- マウス ----------
    def mouseMoveEvent(self, e):
        p = self.profile
        if p is None or not np.isfinite(p.elev).any():
            return
        r = self._plot_rect()
        x0, x1, _y0, _y1 = self._ranges()
        d = x0 + (e.position().x() - r.left()) / r.width() * (x1 - x0)
        d = min(max(d, 0.0), p.total)
        k = int(np.clip(np.searchsorted(p.dist, d), 0, len(p.dist) - 1))
        self.hover_i = k
        self.update()
        self.hovered.emit(float(p.lons[k]), float(p.lats[k]))

    def leaveEvent(self, e):
        self.hover_i = None
        self.update()
        self.left.emit()
        super().leaveEvent(e)

    def show_at(self, lon, lat):
        """地図側でマウスを動かしたとき、線の近くならグラフにも印を出す"""
        p = self.profile
        if p is None:
            return
        d = haversine(lon, lat, p.lons, p.lats)
        k = int(np.argmin(d))
        mpp = self.property("meters_per_pixel") or 0
        new = k if d[k] < max(30.0, 8 * mpp) else None
        if new != self.hover_i:
            self.hover_i = new
            self.update()


def stats_text(profile):
    s = profile.stats() if profile else None
    if not s:
        return "断面図"
    return (f"総距離 {format_dist(s['total'])}　｜　最高 {s['max']:,.1f} m　最低 {s['min']:,.1f} m　"
            f"標高差 {s['max'] - s['min']:,.1f} m　｜　累積標高 上り {s['up']:,.0f} m・下り {s['down']:,.0f} m（ならし後）")


def write_csv(profile, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("距離(m),緯度,経度,標高(m)\n")
        for d, la, lo, e in zip(profile.dist, profile.lats, profile.lons, profile.elev):
            f.write(f"{d:.1f},{la:.7f},{lo:.7f},{'' if not np.isfinite(e) else f'{e:.2f}'}\n")
