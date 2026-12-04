"""
TOPOMIRU の地図表示部分。
地図(背景タイル・標高図・断面図の線・鳥瞰図の視野・山名・縮尺・出典)を描く MapView と、
凡例、標高図の画像づくり。
"""

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QWidget

import demtiles
import peaks as peakdata
import render
import tiles

JAPAN = (128.0, 30.0, 146.5, 46.0)   # 起動時に見せる範囲(西, 南, 東, 北)


def to_qimage(rgba: np.ndarray) -> QImage:
    h, w, _ = rgba.shape
    img = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888)
    return img.copy()  # numpy の配列が消えても大丈夫なようにコピー


def format_dms(value, pos, neg):
    """35.6812 → 北緯 35°40'52.3" のような表記"""
    head = pos if value >= 0 else neg
    tenths = round(abs(value) * 36000)        # 0.1秒単位に丸めてから分ける
    d, rest = divmod(tenths, 36000)
    m, s10 = divmod(rest, 600)
    return f"{head}{d}°{m:02d}'{s10 / 10:04.1f}\""


def nice_length(meters):
    """縮尺バー用に 1, 2, 5 × 10^n のきりのいい長さにする"""
    p = 10 ** math.floor(math.log10(meters))
    for k in (5, 2, 1):
        if k * p <= meters:
            return k * p
    return p


def make_dem_image(m, mode, exaggeration, value_range=None):
    """標高データから地図に重ねる画像を作る(裏で動かせるように画面の部品は使わない)。
    戻り値: (RGBA配列, シーン上の位置(x, y, 幅, 高さ), (色分けの最低, 最高))"""
    rgba, lohi = render.render(m, mode, exaggeration, value_range)
    # 標高データは緯度経度で等間隔、地図はメルカトル。行を並べ替えて合わせる
    h = rgba.shape[0]
    y_n, y_s = tiles.lat_to_scene_y(m.lat_n), tiles.lat_to_scene_y(m.lat_s)
    ys = y_n + (np.arange(h) + 0.5) * (y_s - y_n) / h
    lats = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys / tiles.WORLD))))
    rows = np.clip(((m.lat_n - lats) / m.dlat).astype(int), 0, h - 1)
    rgba = np.ascontiguousarray(rgba[rows])
    x_w, _ = tiles.lonlat_to_scene(m.lon_w, 0)
    x_e, _ = tiles.lonlat_to_scene(m.lon_e, 0)
    return rgba, (x_w, y_n, x_e - x_w, y_s - y_n), lohi


class MapView(QGraphicsView):
    """地図を表示する部分。ホイールで拡大縮小、ドラッグで移動。"""
    mouse_moved = Signal(float, float)   # (経度, 緯度)
    mouse_left = Signal()
    view_changed = Signal()
    files_dropped = Signal(list)
    section_point = Signal(float, float)   # 断面図の点が打たれた (経度, 緯度)
    section_finish = Signal()
    bird_point = Signal(float, float)      # 鳥瞰図の視点・方向がクリックされた
    sky_point = Signal(float, float)       # 「ここから夜空を見る」の地点がクリックされた

    MIN_SCALE = 2.0 ** (3 - tiles.Z_REF)    # ズームレベル3くらいまで引ける
    MAX_SCALE = 2.0 ** (21 - tiles.Z_REF)   # ズームレベル21くらいまで寄れる

    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.scene_.setSceneRect(0, 0, tiles.WORLD, tiles.WORLD)
        self.setScene(self.scene_)
        self.dem_item = QGraphicsPixmapItem()
        self.dem_item.setTransformationMode(Qt.SmoothTransformation)
        self.dem_item.setZValue(10)        # 背景地図より上
        self.scene_.addItem(self.dem_item)
        self.dem_rect = None
        # 拡大したときに見えている範囲だけを細かく描いた絵
        self.detail_item = QGraphicsPixmapItem()
        self.detail_item.setTransformationMode(Qt.SmoothTransformation)
        self.detail_item.setZValue(11)
        self.scene_.addItem(self.detail_item)
        self.detail_rect = None
        self.setAcceptDrops(True)
        # 断面図の線(画面の上に描く)
        self.section_mode = False
        self.section_points = []        # [(経度, 緯度), ...]
        self.section_preview = None     # 描いている途中のマウス位置
        self.section_marker = None      # グラフでマウスを当てている地点
        self._press = None
        self._last = None
        self._panning = False
        self._skip_release = False
        # 鳥瞰図
        self.bird_mode = False
        self.bird_points = []           # 視点を選んでいる途中の点
        self.bird_camera = None         # 開いている鳥瞰図のカメラ
        self.sky_mode = False           # 「夜空」：クリックした地点から、そらみ窓で空を見る
        self.peaks = []                 # 山頂 [{name, lat, lon, ele}]
        self.show_peaks = True
        self.online_dem = False         # 標高タイルを使っているか(出典表示用)
        self.show_credit = True
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(232, 238, 242))
        self.setMouseTracking(True)

    # ---------- 標高図 ----------
    def set_dem_image(self, img: QImage, rect: QRectF):
        self.dem_item.setPixmap(QPixmap.fromImage(img))
        self.dem_item.setPos(rect.topLeft())
        self.dem_item.setTransform(QTransform.fromScale(rect.width() / img.width(),
                                                        rect.height() / img.height()))
        self.dem_rect = rect

    def set_detail_image(self, img: QImage, rect: QRectF):
        self.detail_item.setPixmap(QPixmap.fromImage(img))
        self.detail_item.setPos(rect.topLeft())
        self.detail_item.setTransform(QTransform.fromScale(rect.width() / img.width(),
                                                           rect.height() / img.height()))
        self.detail_item.setVisible(True)
        self.detail_rect = rect
        self.update_base_visibility()

    def clear_detail(self):
        self.detail_item.setPixmap(QPixmap())
        self.detail_item.setVisible(False)
        self.detail_rect = None
        self.dem_item.setVisible(True)

    def visible_scene_rect(self):
        return self.mapToScene(self.viewport().rect()).boundingRect()

    def update_base_visibility(self):
        """詳細な絵が画面全体を覆っているときは、粗い絵を隠す(半透明が二重にならないように)"""
        covered = (self.detail_rect is not None and self.detail_item.isVisible()
                   and self.detail_rect.adjusted(-2, -2, 2, 2).contains(self.visible_scene_rect()
                                                 .intersected(self.dem_rect or QRectF())))
        self.dem_item.setVisible(not covered)

    def set_dem_opacity(self, value):
        self.dem_item.setOpacity(value)
        self.detail_item.setOpacity(value)

    # ---------- ドラッグ＆ドロップ ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            e.acceptProposedAction()
            self.files_dropped.emit(paths)
        else:
            super().dropEvent(e)

    # ---------- 表示範囲 ----------
    def show_area(self, lon_w, lat_s, lon_e, lat_n):
        x0, y0 = tiles.lonlat_to_scene(lon_w, lat_n)
        x1, y1 = tiles.lonlat_to_scene(lon_e, lat_s)
        self.fitInView(QRectF(x0, y0, x1 - x0, y1 - y0), Qt.KeepAspectRatio)
        self._clamp_scale()
        self.view_changed.emit()

    def fit(self):
        if self.dem_rect is not None:
            self.fitInView(self.dem_rect, Qt.KeepAspectRatio)
            self._clamp_scale()
            self.view_changed.emit()
        else:
            self.show_area(*JAPAN)

    def _clamp_scale(self):
        s = self.transform().m11()
        target = min(self.MAX_SCALE, max(self.MIN_SCALE, s))
        if target != s:
            self.scale(target / s, target / s)

    def zoom(self, factor):
        s = self.transform().m11()
        if self.MIN_SCALE <= s * factor <= self.MAX_SCALE:
            self.scale(factor, factor)
            self.update_base_visibility()
            self.view_changed.emit()

    def wheelEvent(self, event):
        self.zoom(1.25 if event.angleDelta().y() > 0 else 0.8)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.update_base_visibility()
        self.view_changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.view_changed.emit()

    # ---------- 断面図モード ----------
    def set_section_mode(self, on):
        self.section_mode = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        if on:
            self.viewport().setCursor(Qt.CrossCursor)
        else:
            self.viewport().setCursor(Qt.OpenHandCursor)
        self.section_preview = None
        self.viewport().update()

    def _lonlat(self, pos):
        p = self.mapToScene(pos.toPoint())
        return tiles.scene_to_lonlat(p.x(), p.y())

    @property
    def picking(self):
        return self.section_mode or self.bird_mode or self.sky_mode

    def set_bird_mode(self, on):
        self.bird_mode = on
        self.bird_points = []
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if on else Qt.OpenHandCursor)
        self.section_preview = None
        self.viewport().update()

    def set_sky_mode(self, on):
        self.sky_mode = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if on else Qt.OpenHandCursor)
        self.viewport().update()

    def contextMenuEvent(self, event):
        """右クリック：その地点から、そらみ窓で夜空を見る。"""
        if self.picking:
            return
        from PySide6.QtWidgets import QMenu
        lon, lat = self._lonlat(QPointF(event.pos()))
        menu = QMenu(self)
        a = menu.addAction("ここから夜空を見る（そらみ窓）")
        if menu.exec(event.globalPos()) is a:
            self.sky_point.emit(lon, lat)

    def mousePressEvent(self, event):
        if not self.picking:
            return super().mousePressEvent(event)
        if event.button() == Qt.LeftButton:
            self._press = event.position()
            self._last = event.position()
            self._panning = False
        elif event.button() == Qt.RightButton:
            self.section_finish.emit()

    def mouseReleaseEvent(self, event):
        if not self.picking:
            return super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self._press is not None:
            if not self._panning and not self._skip_release:
                sig = (self.section_point if self.section_mode else
                       self.sky_point if self.sky_mode else self.bird_point)
                sig.emit(*self._lonlat(event.position()))
            self._press = None
            self._skip_release = False
            if self.picking:
                self.viewport().setCursor(Qt.CrossCursor)

    def mouseDoubleClickEvent(self, event):
        if not self.picking:
            return super().mouseDoubleClickEvent(event)
        if self.bird_mode:                  # 鳥瞰図ではダブルクリックも普通のクリック扱い
            self._press = event.position()
            self._panning = False
            return
        if event.button() == Qt.LeftButton:
            self._skip_release = True       # 2回目のクリックで点を増やさない
            self._press = event.position()
            self.section_finish.emit()

    # ---------- マウス ----------
    def mouseMoveEvent(self, event):
        if self.picking:
            if self._press is not None and event.buttons() & Qt.LeftButton:
                # クリックしたままドラッグしたら地図を動かす
                if (event.position() - self._press).manhattanLength() > 6:
                    self._panning = True
                    self.viewport().setCursor(Qt.ClosedHandCursor)
                if self._panning:
                    d = event.position() - self._last
                    self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
                    self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
                self._last = event.position()
            if self.section_points or self.bird_points:
                self.section_preview = self._lonlat(event.position())
                self.viewport().update()
        else:
            super().mouseMoveEvent(event)
        lon, lat = self._lonlat(event.position())
        self.mouse_moved.emit(lon, lat)

    def leaveEvent(self, event):
        self.mouse_left.emit()
        super().leaveEvent(event)

    def _to_view(self, lon, lat):
        x, y = tiles.lonlat_to_scene(lon, lat)
        return QPointF(self.mapFromScene(QPointF(x, y)))

    def _draw_section(self, painter):
        pts = [self._to_view(*p) for p in self.section_points]
        if pts:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPolyline(pts)
            painter.setPen(QPen(QColor(220, 30, 30), 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPolyline(pts)
            if self.section_mode and self.section_preview is not None:
                painter.setPen(QPen(QColor(220, 30, 30), 2, Qt.DashLine))
                painter.drawLine(pts[-1], self._to_view(*self.section_preview))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            for i, p in enumerate(pts):
                painter.setBrush(QColor(30, 90, 200) if i == 0 else QColor(220, 30, 30))
                painter.drawEllipse(p, 5, 5)
        self._draw_bird(painter)
        if self.section_marker is not None:
            p = self._to_view(*self.section_marker)
            painter.setPen(QPen(QColor(60, 60, 60), 2))
            painter.setBrush(QColor(255, 200, 0))
            painter.drawEllipse(p, 7, 7)

    def _draw_peaks(self, painter):
        if not (self.show_peaks and self.peaks):
            return
        vp = self.viewport().rect()
        r = self.visible_scene_rect()
        w_, n_ = tiles.scene_to_lonlat(r.left(), r.top())
        e_, s_ = tiles.scene_to_lonlat(r.right(), r.bottom())
        vis = [p for p in self.peaks if w_ <= p["lon"] <= e_ and s_ <= p["lat"] <= n_]
        if not vis:
            return
        painter.setRenderHint(QPainter.Antialiasing)
        f = QFont()
        f.setPointSize(9)
        painter.setFont(f)
        fm = painter.fontMetrics()
        placed = []
        for p in sorted(vis, key=lambda p: -(p["ele"] or 0))[:300]:
            pt = self._to_view(p["lon"], p["lat"])
            label = p["name"] + (f" {p['ele']:,.0f}" if p["ele"] is not None else "")
            w, h = fm.horizontalAdvance(label) + 6, fm.height()
            box = QRectF(pt.x() + 7, pt.y() - h / 2, w, h)
            if any(box.intersects(o) for o in placed) or not vp.contains(pt.toPoint()):
                continue
            placed.append(box.adjusted(-12, -2, 2, 2))
            tri = [QPointF(pt.x(), pt.y() - 6), QPointF(pt.x() - 5, pt.y() + 4), QPointF(pt.x() + 5, pt.y() + 4)]
            painter.setPen(QPen(QColor(255, 255, 255), 1.5))
            painter.setBrush(QColor(150, 60, 30))
            painter.drawPolygon(tri)
            painter.fillRect(box, QColor(255, 255, 255, 170))
            painter.setPen(QColor(90, 40, 20))
            painter.drawText(box, Qt.AlignCenter, label)
        painter.setBrush(Qt.NoBrush)

    def credit_text(self):
        parts = []
        if self.show_credit:
            parts.append(tiles.CREDIT)
        if self.online_dem:
            parts.append(demtiles.CREDIT)
        if self.show_peaks and self.peaks:
            parts.append(peakdata.CREDIT)
        return "　".join(parts)

    def _draw_bird(self, painter):
        painter.setRenderHint(QPainter.Antialiasing)
        cam = self.bird_camera
        if cam is not None:
            # 見えている範囲を扇形で
            c = self._to_view(cam.lon, cam.lat)
            pts = [c]
            for k in range(13):
                a = math.radians(cam.yaw - cam.fov / 2 + cam.fov * k / 12)
                dn, de = math.cos(a) * cam.distance, math.sin(a) * cam.distance
                lat = cam.lat + dn / 110940.0
                lon = cam.lon + de / (111320.0 * math.cos(math.radians(cam.lat)))
                pts.append(self._to_view(lon, lat))
            painter.setPen(QPen(QColor(30, 90, 200), 2))
            painter.setBrush(QColor(30, 90, 200, 45))
            painter.drawPolygon(pts)
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.setBrush(QColor(30, 90, 200))
            painter.drawEllipse(c, 7, 7)
        if self.bird_mode and self.bird_points:
            p0 = self._to_view(*self.bird_points[0])
            if self.section_preview is not None:
                painter.setPen(QPen(QColor(30, 90, 200), 2, Qt.DashLine))
                painter.drawLine(p0, self._to_view(*self.section_preview))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.setBrush(QColor(30, 90, 200))
            painter.drawEllipse(p0, 7, 7)
        painter.setBrush(Qt.NoBrush)

    def meters_per_pixel(self):
        c = self.mapToScene(self.viewport().rect().center())
        _lon, lat = tiles.scene_to_lonlat(c.x(), c.y())
        return (2 * math.pi * 6378137 * math.cos(math.radians(lat))
                / tiles.WORLD / self.transform().m11())

    # ---------- 縮尺バーと出典(画面の上に描く) ----------
    def drawForeground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        self._draw_peaks(painter)
        self._draw_section(painter)
        painter.setBrush(Qt.NoBrush)
        vp = self.viewport().rect()
        f = QFont()
        f.setPointSize(9)
        painter.setFont(f)

        # 縮尺バー(画面中央の緯度で計算)
        c = self.mapToScene(vp.center())
        _lon, lat = tiles.scene_to_lonlat(c.x(), c.y())
        m_per_px = (2 * math.pi * 6378137 * math.cos(math.radians(lat))
                    / tiles.WORLD / self.transform().m11())
        length = nice_length(m_per_px * 120)
        px = length / m_per_px
        x0, y0 = 14, vp.height() - 18
        label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
        painter.fillRect(QRectF(x0 - 6, y0 - 22, px + 12, 30), QColor(255, 255, 255, 190))
        painter.setPen(QPen(QColor(40, 40, 40), 2))
        painter.drawLine(x0, y0, x0 + px, y0)
        painter.drawLine(x0, y0 - 5, x0, y0)
        painter.drawLine(x0 + px, y0 - 5, x0 + px, y0)
        painter.drawText(x0, y0 - 8, label)

        # 出典
        text = self.credit_text()
        if text:
            w = painter.fontMetrics().horizontalAdvance(text) + 12
            r = QRectF(vp.width() - w - 4, vp.height() - 22, w, 18)
            painter.fillRect(r, QColor(255, 255, 255, 200))
            painter.setPen(QColor(40, 40, 40))
            painter.drawText(r, Qt.AlignCenter, text)
        painter.restore()


class LegendWidget(QWidget):
    """標高の凡例"""

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(130)
        self.lo, self.hi = None, None
        self.img = None
        self.mode = render.MODE_COLOR_SHADE

    def set_range(self, lo, hi, mode):
        self.lo, self.hi, self.mode = lo, hi, mode
        self.img = to_qimage(render.legend_image(lo, hi, 24, 256))
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.img is None:
            p.drawText(10, 20, "標高データ未読込")
            return
        top, left = 16, 12
        height = max(80, min(320, self.height() - 120))
        if self.mode == render.MODE_SHADE:
            p.drawText(left, top + 12, "陰影のみ表示中")
            return
        p.drawImage(left, top, self.img.scaled(24, height))
        p.setPen(QColor(60, 60, 60))
        f = QFont()
        f.setPointSize(9)
        p.setFont(f)
        for i in range(5):
            frac = i / 4
            y = top + frac * height
            value = self.hi - frac * (self.hi - self.lo)
            p.drawLine(left + 24, int(y), left + 30, int(y))
            p.drawText(left + 34, int(y) + 4, f"{value:,.0f} m")
        y = top + height + 24
        for color, label in ((render.SEA_COLOR, "海"), (render.WATER_COLOR, "湖・川"),
                             (render.NODATA_COLOR, "データなし（透明）")):
            p.fillRect(left, y - 10, 24, 12, QColor(*color))
            p.drawRect(left, y - 10, 24, 12)
            p.drawText(left + 34, y, label)
            y += 20
