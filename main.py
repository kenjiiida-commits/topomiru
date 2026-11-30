"""
TOPOMIRU(トポミル) - 国土地理院の標高データを見る地図ソフト
起動: python3 main.py  (ファイルを引数に渡してもOK)
"""

import math
import os
import sys
import json
import threading

import numpy as np
from PySide6.QtCore import QEventLoop, QPointF, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QPushButton, QVBoxLayout, QDockWidget, QFileDialog, QGraphicsPixmapItem, QGraphicsScene,
    QGraphicsView, QLabel, QMainWindow, QMessageBox, QProgressDialog, QSlider, QToolBar, QWidget,
)

import dem_reader
import render
import section
import view3d
import peaks as peakdata
import demtiles
import tiles

APP_NAME = "TOPOMIRU"
APP_VERSION = "0.9.0"   # 新しい版を出すときはここを書き換える
APP_DATE = "2026-11-30"

APP_AUTHOR = "飯田顕治"
APP_LICENSE = "MIT License"


def _homepage():
    """packaging/maintainer.conf かインストール先の設定からホームページを読む"""
    for path in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "packaging", "maintainer.conf"),
                 "/usr/share/topomiru/homepage"):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("HOMEPAGE="):
                        url = line.split("=", 1)[1].strip().strip('"')
                        return "" if "GITHUB_USER" in url else url
                    if line.startswith("http"):
                        return "" if "GITHUB_USER" in line else line.strip()
        except OSError:
            pass
    return ""


# 版ごとの変更点(新しいものを上に書く)
HISTORY = [
    ("0.9.0", "鳥瞰図に太陽の光：日付と時刻から太陽の位置を計算して陰影・光の色・空の色を変える。日の出・日の入りボタン、太陽の描画"),
    ("0.8.4", "zipを開いたとき、データのない所（5mメッシュの空白など）を標高タイルの10mで自動的に埋める。残った「データなし」は透明にして背景地図を見せる"),
    ("0.8.3", "鳥瞰図のドラッグを、景色をつかんで動かす向きに変更（「ドラッグを反転」で前の向きにも戻せる）"),
    ("0.8.2", "鳥瞰図の山名を縦書きに（上にそろえて並べ、混んでいる所は左右に振り分けて斜めの線で結ぶ）"),
    ("0.8.1", "地図を動かすと、見えている範囲の山名を自動で取得して表示。パッケージの説明を英語に（アプリセンターの文字化け対策）"),
    ("0.8.0", "鳥瞰図の地面に航空写真・標準地図・淡色地図を貼れるように（地面の切り替え）"),
    ("0.7.2", "公開の準備：MITライセンス、作者情報、説明書"),
    ("0.7.1", "鳥瞰図で視点のまわりの山名も取得(標高データの範囲外でも山名が出る)"),
    ("0.7.0", "地理院の標高タイルに対応：ネットから標高を取得、鳥瞰図はデータの外も描く・zipなしでもどこでも表示"),
    ("0.6.0", "山名の表示(鳥瞰図・地図)。山名データは OpenStreetMap から取得して保存"),
    ("0.5.1", "鳥瞰図の手前をなめらかに(視点の近くは細かいデータ＋補間)、見上げ角の表示"),
    ("0.5.0", "3D鳥瞰図(視点と方向をクリックで指定、マウス・キーで移動、高さ強調・霞・地球の丸み)、地図に視野を表示、ステータスバーの重なり修正"),
    ("0.4.1", "起動時に前回のデータを自動で開く、最近開いたデータ、2回目から速く開ける保存機能、表示設定を覚える"),
    ("0.4.0", "断面図(高低グラフ)：折れ線で描ける、総距離・最高/最低・累積標高、グラフと地図の連動、画像・CSV保存"),
    ("0.3.0", "拡大すると見えている範囲を元の細かさ(1m/5m)で描き直す詳細表示、色分けを表示範囲に合わせる機能、地図へのドラッグ＆ドロップ、陰影の強さ10倍・20倍"),
    ("0.2.2", "大きな標高データ(数百MB)の読み込みに対応：裏で読み込み、進み具合と中止ボタン、複数CPUで高速化。凡例欄の幅を修正"),
    ("0.2.1", "地図の通信方法を変更(本物の地図が出ない問題の修正)、接続テスト、地図の再読み込み"),
    ("0.2.0", "地理院タイルの背景地図(標準・淡色・写真・色別標高図)、標高図の濃さ調整、縮尺バー"),
    ("0.1.1", "バージョン情報を追加"),
    ("0.1.0", "最初の版。標高データの段彩図・陰影図表示、DEBファイル化"),
]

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
        return self.section_mode or self.bird_mode

    def set_bird_mode(self, on):
        self.bird_mode = on
        self.bird_points = []
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if on else Qt.OpenHandCursor)
        self.section_preview = None
        self.viewport().update()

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
                sig = self.section_point if self.section_mode else self.bird_point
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


class MainWindow(QMainWindow):
    _detail_ready = Signal(int, object)     # 裏で作った詳細表示の絵が届いた
    _peaks_ready = Signal(int, object)      # 山名データが届いた
    _cell_ready = Signal(object, object)    # 地図を動かして取った区画の山名が届いた

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1100, 780)
        self.setAcceptDrops(True)

        self.dem_tiles = []
        self.mosaic = None
        self.mode = render.MODE_COLOR_SHADE
        self.exaggeration = 1.0
        self.base_range = None          # 全体の色分け範囲
        self.detail_mosaic = None       # 詳細表示に使っている標高データ
        self.detail_gen = 0
        self.detail_timer = QTimer(self, singleShot=True, interval=300)
        self.detail_timer.timeout.connect(self.start_detail)
        self._detail_ready.connect(self.apply_detail, Qt.QueuedConnection)
        self.peaks = []
        self.peaks_gen = 0
        self._peaks_ready.connect(self._apply_peaks, Qt.QueuedConnection)
        self.peak_store = {}            # これまでに取った山名(重複なし)
        self.peak_cells_done = set()    # 取得済みの区画
        self.peak_cells_busy = set()    # 取得中の区画
        self.peak_fail_shown = False
        self.peak_timer = QTimer(self, singleShot=True, interval=700)
        self.peak_timer.timeout.connect(self.fetch_visible_peaks)
        self._cell_ready.connect(self._apply_cell, Qt.QueuedConnection)

        self.view = MapView()
        self.setCentralWidget(self.view)
        self.view.mouse_moved.connect(self.show_position)
        self.view.mouse_left.connect(lambda: self.pos_label.setText(""))

        self.tile_layer = tiles.TileLayer(self.view, f"{APP_NAME}/{APP_VERSION}")
        self.view.view_changed.connect(self.tile_layer.request_update)
        self.view.view_changed.connect(self.request_detail)
        self.view.view_changed.connect(lambda: self.peak_timer.start())
        self.view.files_dropped.connect(self.load)
        self.tile_layer.status.connect(lambda msg: self.statusBar().showMessage(msg, 15000))

        self.legend = LegendWidget()
        dock = QDockWidget("凡例", self)
        dock.setWidget(self.legend)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

        self._build_section_dock()

        self.pos_label = QLabel("")
        self.data_label = QLabel("")
        self.statusBar().addPermanentWidget(self.data_label)
        self.statusBar().addPermanentWidget(self.pos_label)
        self.statusBar().showMessage("標高データ(XML か zip)を開くか、この画面にドラッグしてください")

        self._build_menu(dock)
        self.settings = QSettings("topomiru", "topomiru")
        self.restore_settings()

    # ---------- メニュー ----------
    def _build_menu(self, dock):
        mb = self.menuBar()
        m_file = mb.addMenu("ファイル(&F)")
        self._add(m_file, "標高データを開く...", self.open_files, "Ctrl+O")
        self._add(m_file, "フォルダを開く...", self.open_folder, "Ctrl+Shift+O")
        self._add(m_file, "データを追加...", lambda: self.open_files(add=True))
        self._add(m_file, "表示範囲の標高をネットから取得", self.fetch_online_view)
        self._add(m_file, "標高データを閉じる", self.close_dem)
        m_file.addSeparator()
        self.recent_menu = m_file.addMenu("最近開いたデータ")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.auto_open_action = QAction("起動時に前回のデータを開く", self, checkable=True)
        self.auto_open_action.toggled.connect(lambda on: self.settings.setValue("auto_open", on))
        m_file.addAction(self.auto_open_action)
        self._add(m_file, "保存済みデータを削除...", self.clear_dem_cache)
        m_file.addSeparator()
        self._add(m_file, "表示中の地図を画像として保存...", self.save_image, "Ctrl+S")
        m_file.addSeparator()
        self._add(m_file, "終了", self.close, "Ctrl+Q")

        m_view = mb.addMenu("表示(&V)")
        m_bg = m_view.addMenu("背景地図")
        self.bg_group = QActionGroup(self)
        for name in [l[0] for l in tiles.LAYERS] + [tiles.LAYER_NONE]:
            a = QAction(name, self, checkable=True)
            a.triggered.connect(lambda _c, n=name: self.set_background(n))
            self.bg_group.addAction(a)
            m_bg.addAction(a)
        m_dem = m_view.addMenu("標高図の表示")
        self.mode_group = QActionGroup(self)
        for mode in render.MODES:
            a = QAction(mode, self, checkable=True)
            a.setChecked(mode == self.mode)
            a.triggered.connect(lambda _c, m=mode: self.set_mode(m))
            self.mode_group.addAction(a)
            m_dem.addAction(a)
        m_view.addSeparator()
        self.fill_action = QAction("zipを開くとき、データのない所を標高タイルで埋める", self, checkable=True)
        self.fill_action.setChecked(True)
        m_view.addAction(self.fill_action)
        self.online_action = QAction("鳥瞰図でデータの外を標高タイルで補う", self, checkable=True)
        self.online_action.setChecked(True)
        m_view.addAction(self.online_action)
        self.peak_action = QAction("山名を表示", self, checkable=True)
        self.peak_action.setChecked(True)
        self.peak_action.toggled.connect(self._toggle_peaks)
        m_view.addAction(self.peak_action)
        self._add(m_view, "地図を再読み込み", self.tile_layer.retry, "F5")
        self._add(m_view, "全体を表示", self.view.fit, "F")
        self._add(m_view, "日本全体を表示", lambda: self.view.show_area(*JAPAN), "J")
        self._add(m_view, "拡大", lambda: self.view.zoom(1.25), "+")
        self._add(m_view, "縮小", lambda: self.view.zoom(0.8), "-")
        m_view.addAction(dock.toggleViewAction())

        m_help = mb.addMenu("ヘルプ(&H)")
        self._add(m_help, "地図の接続テスト...", self.connection_test)
        self._add(m_help, "バージョン情報...", self.show_about)

        tb = QToolBar("ツールバー")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction("開く", self.open_files)
        tb.addAction("全体", self.view.fit)
        self.section_action = QAction("断面図", self, checkable=True)
        self.section_action.setShortcut("P")
        self.section_action.setToolTip("地図上をクリックして線を引き、高低グラフを出します（P）\n"
                                       "ダブルクリックか右クリックで完成、Esc で取り消し")
        self.section_action.toggled.connect(self.toggle_section)
        tb.addAction(self.section_action)
        self.bird_action = QAction("鳥瞰図", self, checkable=True)
        self.bird_action.setShortcut("B")
        self.bird_action.setToolTip("地図上で視点をクリックし、次に見たい方向をクリックすると3Dの景色を表示します（B）")
        self.bird_action.toggled.connect(self.toggle_bird)
        tb.addAction(self.bird_action)
        a = tb.addAction("ネットから標高", self.fetch_online_view)
        a.setToolTip("今見えている範囲の標高を、地理院の標高タイルから取得して表示します（N）")
        a.setShortcut("N")
        tb.addSeparator()
        tb.addWidget(QLabel(" 背景: "))
        self.bg_box = QComboBox()
        self.bg_box.addItems([l[0] for l in tiles.LAYERS] + [tiles.LAYER_NONE])
        self.bg_box.currentTextChanged.connect(self.set_background)
        tb.addWidget(self.bg_box)
        tb.addSeparator()
        tb.addWidget(QLabel(" 標高図: "))
        self.mode_box = QComboBox()
        self.mode_box.addItems(render.MODES)
        self.mode_box.currentTextChanged.connect(self.set_mode)
        tb.addWidget(self.mode_box)
        tb.addWidget(QLabel("  濃さ: "))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(75)
        self.opacity_slider.setFixedWidth(110)
        self.opacity_slider.valueChanged.connect(lambda v: self.view.set_dem_opacity(v / 100))
        self.view.set_dem_opacity(0.75)
        tb.addWidget(self.opacity_slider)
        tb.addWidget(QLabel("  陰影の強さ: "))
        self.ex_box = QComboBox()
        self.ex_box.addItems(["1倍", "2倍", "3倍", "5倍", "10倍", "20倍"])
        self.ex_box.currentTextChanged.connect(self.set_exaggeration)
        tb.addWidget(self.ex_box)
        self.fit_box = QCheckBox("色を表示範囲に合わせる")
        self.fit_box.setChecked(True)
        self.fit_box.setToolTip("今見えている範囲の一番低い所〜高い所で色分けします。平らな市街地の起伏がよく見えます")
        self.fit_box.toggled.connect(lambda _on: self.request_detail(now=True))
        tb.addWidget(self.fit_box)

    def _add(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # ---------- 背景地図 ----------
    def set_background(self, name):
        if self.bg_box.currentText() != name:
            self.bg_box.setCurrentText(name)
        for a in self.bg_group.actions():
            a.setChecked(a.text() == name)
        self.view.show_credit = name != tiles.LAYER_NONE
        self.tile_layer.set_layer(name)
        self.view.viewport().update()

    # ---------- 読み込み ----------
    def open_files(self, add=False):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "標高データを開く", os.path.expanduser("~"),
            "基盤地図情報 標高 (*.xml *.zip);;すべてのファイル (*)")
        if paths:
            self.load(paths, add=add)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "標高データのフォルダを開く", os.path.expanduser("~"))
        if d:
            self.load([d])

    def run_busy(self, title, func, cancellable=False):
        """時間のかかる処理を裏で動かし、その間は進み具合を表示する。
        func(progress, cancelled) を呼び、その戻り値を返す。中止されたら None。"""
        state = {"frac": None, "text": title, "done": False}
        cancel = threading.Event()

        def progress(frac, text):
            state["frac"], state["text"] = frac, text

        def target():
            try:
                state["value"] = func(progress, cancel.is_set)
            except BaseException as e:   # 画面側で表示する
                state["error"] = e
            state["done"] = True

        dlg = QProgressDialog(title, "中止" if cancellable else None, 0, 0, self)
        dlg.setWindowTitle(APP_NAME)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(400)
        dlg.setMinimumWidth(460)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        t = threading.Thread(target=target, daemon=True)
        t.start()
        while not state["done"]:
            QApplication.processEvents(QEventLoop.AllEvents, 50)
            if state["frac"] is not None:
                dlg.setMaximum(1000)
                dlg.setValue(int(state["frac"] * 1000))
            dlg.setLabelText(state["text"])
            if cancellable and dlg.wasCanceled():
                cancel.set()
                dlg.setLabelText("中止しています…")
            t.join(0.03)
        dlg.close()
        err = state.get("error")
        if isinstance(err, dem_reader.LoadCancelled):
            return None
        if err is not None:
            raise err
        return state.get("value")

    def load(self, paths, add=False):
        base = list(self.dem_tiles) if add else []
        mode, ex = self.mode, self.exaggeration

        fill = self.fill_action.isChecked()
        ua = f"{APP_NAME}/{APP_VERSION}"

        def work(progress, cancelled):
            new_tiles, errors = dem_reader.load_paths(paths, progress, cancelled)
            if not new_tiles:
                return new_tiles, errors, None, None
            if fill:
                # データのない所(5mメッシュの空白など)を、全国にある標高タイル(10m)で埋める
                progress(None, "データのない所を調べています…")
                m0 = dem_reader.build_mosaic(base + new_tiles, max_cells=4_000_000)
                gap = float(np.mean(m0.kind == dem_reader.KIND_NODATA))
                if gap > 0.005:
                    progress(None, f"データのない所（{gap * 100:.0f}%）を標高タイルで埋めています…")
                    try:
                        bbox = (m0.lon_w, m0.lat_s, m0.lon_e, m0.lat_n)
                        new_tiles = new_tiles + demtiles.get_area(bbox, ua, with_5m=False,
                                                                  progress=progress, cancelled=cancelled)
                    except demtiles.NotAvailable:
                        errors = errors + ["標高タイルを取得できなかったため、データのない所はそのままです"]
            progress(None, "標高データをつなぎ合わせています…")
            mosaic = dem_reader.build_mosaic(base + new_tiles)
            progress(None, "地図を描いています…")
            return new_tiles, errors, mosaic, make_dem_image(mosaic, mode, ex)

        try:
            result = self.run_busy("標高データを読み込んでいます…", work, cancellable=True)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"読み込みに失敗しました。\n\n{type(e).__name__}: {e}")
            return
        if result is None:
            self.statusBar().showMessage("読み込みを中止しました", 5000)
            return
        new_tiles, errors, mosaic, image = result
        if not new_tiles:
            msg = "標高データが見つかりませんでした。"
            if errors:
                msg += "\n\n" + "\n".join(errors[:10])
            QMessageBox.warning(self, APP_NAME, msg)
            return

        self._remember_paths(paths, add)
        if not add:
            self._set_list("online_areas", [])
        self._apply_loaded(base + new_tiles, mosaic, image, errors)
        name = os.path.basename(paths[0].rstrip("/"))
        self.setWindowTitle(f"{name} - {APP_NAME} {APP_VERSION}")

    def _apply_loaded(self, dem_tiles, mosaic, image, errors=(), fit=True):
        """読み込み(ファイル・ネット)が終わったあとの共通の処理"""
        self.dem_tiles = dem_tiles
        self.view.online_dem = any(demtiles.is_online_tile(t) for t in dem_tiles)
        self.load_peaks(mosaic)
        if getattr(self, "bird_window", None) is not None:
            self.bird_window.close()
        self.mosaic = mosaic
        self.view.clear_detail()
        self.detail_mosaic = None
        self.apply_dem_image(image)
        if fit:
            self.view.fit()
        self.request_detail(now=True)

        import re as _re
        res = sorted({int(m.group(1)) for t in self.dem_tiles
                      for m in [_re.search(r"(\d+)m", t.dem_type)] if m})
        kinds = "・".join(f"{r}m" for r in res) or "標高"
        self.data_label.setText(f"{len(self.dem_tiles):,} タイル（{kinds}メッシュ）")
        self.data_label.setToolTip("\n".join(sorted({t.dem_type for t in self.dem_tiles})))
        cx, cy = mosaic.cell_size_m()
        self.statusBar().showMessage(
            f"読み込みました　全体表示は1マス約{max(cx, cy):.0f}m（拡大すると細かく描き直します）"
            + (f" / 読めなかったファイル {len(errors)} 件" if errors else ""), 10000)

    # ---------- ネットの標高タイル ----------
    def fetch_online_view(self):
        """今見えている範囲の標高を取得する"""
        r = self.view.visible_scene_rect()
        w_, n_ = tiles.scene_to_lonlat(r.left(), r.top())
        e_, s_ = tiles.scene_to_lonlat(r.right(), r.bottom())
        bbox = (max(w_, 122.0), max(s_, 20.0), min(e_, 154.0), min(n_, 46.0))
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            QMessageBox.information(self, APP_NAME, "日本の範囲を表示してから押してください。")
            return
        if (bbox[2] - bbox[0]) > 1.5 or (bbox[3] - bbox[1]) > 1.2:
            QMessageBox.information(self, APP_NAME, "範囲が広すぎます。もう少し拡大してから押してください。\n"
                                    "（目安：縦横100km以内）")
            return
        self.fetch_online([bbox], remember=True, fit=False)

    def fetch_online(self, areas, remember=True, fit=False):
        ua = f"{APP_NAME}/{APP_VERSION}"
        base = list(self.dem_tiles)
        mode, ex = self.mode, self.exaggeration

        def work(progress, cancelled):
            new = []
            for bbox in areas:
                new += demtiles.get_area(bbox, ua, progress=progress, cancelled=cancelled)
            have = {t.name for t in base}
            new = [t for t in new if t.name not in have]
            if not new and not base:
                return None
            progress(None, "標高データをつなぎ合わせています…")
            mosaic = dem_reader.build_mosaic(base + new)
            progress(None, "地図を描いています…")
            return base + new, mosaic, make_dem_image(mosaic, mode, ex)

        try:
            result = self.run_busy("標高タイルを取得しています…", work, cancellable=True)
        except demtiles.NotAvailable as e:
            QMessageBox.warning(self, APP_NAME, f"{e}\n\nネットにつながっているか確認してください。")
            return
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"取得に失敗しました。\n\n{type(e).__name__}: {e}")
            return
        if result is None:
            self.statusBar().showMessage("取得を中止しました（またはデータがありません）", 5000)
            return
        dem_tiles, mosaic, image = result
        if remember:
            self._set_list("online_areas", self._get_list("online_areas") + [list(a) for a in areas])
        self._apply_loaded(dem_tiles, mosaic, image, fit=fit)
        if not any(not demtiles.is_online_tile(t) for t in dem_tiles):
            self.setWindowTitle(f"標高タイル - {APP_NAME} {APP_VERSION}")

    # ---------- 断面図 ----------
    def _build_section_dock(self):
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 4, 6, 4)
        top = QHBoxLayout()
        self.section_label = QLabel(section.stats_text(None))
        self.section_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.section_label, 1)
        for text, slot in (("画像で保存", self.save_section_png), ("CSVで保存", self.save_section_csv),
                           ("線を消す", self.clear_section)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            top.addWidget(b)
        lay.addLayout(top)
        self.section_graph = section.ProfileGraph()
        self.section_graph.hovered.connect(self._graph_hover)
        self.section_graph.left.connect(self._graph_leave)
        lay.addWidget(self.section_graph, 1)
        self.section_dock = QDockWidget("断面図", self)
        self.section_dock.setWidget(box)
        self.section_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable
                                      | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.section_dock)
        self.section_dock.hide()
        self.section_profile = None
        self.view.section_point.connect(self.add_section_point)
        self.view.section_finish.connect(self.finish_section)
        self.view.bird_point.connect(self.add_bird_point)
        self.view.mouse_moved.connect(self._map_hover)

    # ---------- 山名 ----------
    def load_peaks(self, mosaic=None, bbox=None):
        """標高データの範囲(または bbox)の山名を裏で取得する"""
        self.peaks_gen += 1
        gen = self.peaks_gen
        if bbox is None:
            bbox = (mosaic.lon_w, mosaic.lat_s, mosaic.lon_e, mosaic.lat_n)
        ua = f"{APP_NAME}/{APP_VERSION}"

        def job():
            try:
                self._peaks_ready.emit(gen, peakdata.in_bbox(peakdata.fetch_peaks(bbox, ua), bbox))
            except Exception as e:
                self._peaks_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_peaks(self, gen, result):
        if gen != self.peaks_gen:
            return
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"{result}　山名なしで表示します", 10000)
            return
        self.statusBar().showMessage(f"山名 {len(result)} 件を読み込みました", 5000)
        self._add_peaks(result)

    def _add_peaks(self, peaks):
        """山名をためて、地図と鳥瞰図に反映する"""
        before = len(self.peak_store)
        for p in peaks:
            self.peak_store[peakdata.peak_key(p)] = p
        if len(self.peak_store) == before and self.peaks:
            return
        self.peaks = list(self.peak_store.values())
        self.view.peaks = self.peaks
        self.view.viewport().update()
        w = getattr(self, "bird_window", None)
        if w is not None and w.isVisible():
            w.set_peaks(self.peaks, peakdata.CREDIT)

    # 地図を動かしたら、見えている範囲の山名を取りにいく
    MAX_PEAK_VIEW_DEG = 1.2     # これより広く見ているときは取らない(取りすぎ防止)

    def fetch_visible_peaks(self):
        if not self.peak_action.isChecked():
            return
        r = self.view.visible_scene_rect()
        w_, n_ = tiles.scene_to_lonlat(r.left(), r.top())
        e_, s_ = tiles.scene_to_lonlat(r.right(), r.bottom())
        if e_ - w_ > self.MAX_PEAK_VIEW_DEG or n_ - s_ > self.MAX_PEAK_VIEW_DEG:
            return
        if not (122 <= (w_ + e_) / 2 <= 154 and 20 <= (s_ + n_) / 2 <= 46):
            return                  # 日本の外
        todo = [c for c in peakdata.cells_for((w_, s_, e_, n_))
                if c not in self.peak_cells_done and c not in self.peak_cells_busy]
        if not todo:
            return
        self.peak_cells_busy.update(todo)
        ua = f"{APP_NAME}/{APP_VERSION}"

        def job():
            for cell in todo:         # 1区画ずつ順番に(サーバーに負担をかけない)
                try:
                    self._cell_ready.emit(cell, peakdata.fetch_cell(cell, ua))
                except Exception as e:
                    self._cell_ready.emit(cell, e)

        threading.Thread(target=job, daemon=True).start()

    def _apply_cell(self, cell, result):
        self.peak_cells_busy.discard(cell)
        if isinstance(result, Exception):
            if not self.peak_fail_shown:   # 失敗は一度だけお知らせ。次に動かしたとき取り直す
                self.peak_fail_shown = True
                self.statusBar().showMessage(f"{result}", 8000)
            return
        self.peak_cells_done.add(cell)
        self._add_peaks(result)

    def _toggle_peaks(self, on):
        self.view.show_peaks = on
        self.view.viewport().update()
        if on:
            self.fetch_visible_peaks()

    # ---------- 鳥瞰図 ----------
    def toggle_bird(self, on):
        if on:
            if not self.dem_tiles and not self.online_action.isChecked():
                QMessageBox.information(self, APP_NAME, "先に標高データを開いてください。\n"
                                        "（または「表示 → 鳥瞰図でデータの外を標高タイルで補う」をオンに）")
                self.bird_action.setChecked(False)
                return
            self.section_action.setChecked(False)
            self.statusBar().showMessage("鳥瞰図：まず視点をクリック、次に見たい方向をクリックしてください（Esc で取り消し）")
        else:
            self.statusBar().clearMessage()
        self.view.set_bird_mode(on)

    def add_bird_point(self, lon, lat):
        pts = self.view.bird_points
        pts.append((lon, lat))
        if len(pts) == 1:
            self.statusBar().showMessage("鳥瞰図：次に見たい方向をクリックしてください")
            self.view.viewport().update()
            return
        (lon0, lat0), (lon1, lat1) = pts[0], pts[1]
        self.bird_action.setChecked(False)
        dist = section.haversine(lon0, lat0, lon1, lat1)
        if not self.dem_tiles:          # 標高データなし: 視点のまわりの山名を取る
            d = 0.45
            self.load_peaks(bbox=(lon0 - d, lat0 - d * 0.8, lon0 + d, lat0 + d * 0.8))
        # 方向に選んだ地点が少し下に見えるくらいの高さと角度にする
        options = [5000, 10000, 20000, 40000]
        reach = min(options, key=lambda d: abs(d - max(3000.0, float(dist) * 1.6)))
        cam = view3d.Camera(lon=lon0, lat=lat0, yaw=view3d.bearing(lon0, lat0, lon1, lat1),
                            pitch=-8.0, agl=max(30.0, min(1500.0, float(dist) * 0.08)),
                            fov=60.0, distance=float(reach),
                            exaggeration=self._suggest_exaggeration(lon0, lat0, reach))
        self.open_bird(cam)

    def _suggest_exaggeration(self, lon, lat, reach):
        """平らな所では高さを強調しておく"""
        try:
            m = self.detail_mosaic or self.mosaic
            if m is None:
                return 1.0
            e = m.elev[np.isfinite(m.elev)]
            span = float(np.percentile(e, 99) - np.percentile(e, 1))
        except Exception:
            return 1.0
        if span < 50:
            return 5.0
        if span < 200:
            return 2.0
        return 1.0

    def open_bird(self, cam):
        w = getattr(self, "bird_window", None)
        ua = f"{APP_NAME}/{APP_VERSION}" if self.online_action.isChecked() else None
        if w is not None and w.isVisible() and w.tiles is self.dem_tiles and w.online_ua == ua:
            w.set_camera(cam)
            w.raise_()
            w.activateWindow()
            return
        if w is not None:
            w.close()
        self.bird_window = view3d.BirdWindow(self, self.dem_tiles, cam, f"鳥瞰図 - {APP_NAME}", online_ua=ua)
        self.bird_window.camera_changed.connect(self._bird_moved)
        self.bird_window.closed.connect(self._bird_closed)
        self.bird_window.show()
        self.bird_window.set_peaks(self.peaks, peakdata.CREDIT)
        self._bird_moved(cam)

    def _bird_moved(self, cam):
        self.view.bird_camera = cam
        self.view.viewport().update()

    def _bird_closed(self):
        self.view.bird_camera = None
        self.view.viewport().update()

    def toggle_section(self, on):
        if on:
            if not self.dem_tiles:
                QMessageBox.information(self, APP_NAME, "先に標高データを開いてください。")
                self.section_action.setChecked(False)
                return
            self.view.section_points = []
            self.view.section_marker = None
            self.section_profile = None
            self.section_graph.set_profile(None)
            self.section_label.setText("地図上をクリックして点を打ってください"
                                       "（ダブルクリック・右クリックで完成、Backspace で1つ戻る、Esc で取り消し）")
            self.section_dock.show()
            self.bird_action.setChecked(False)
        self.view.set_section_mode(on)

    def add_section_point(self, lon, lat):
        self.view.section_points.append((lon, lat))
        self.update_section()

    def finish_section(self):
        if len(self.view.section_points) >= 2:
            self.section_action.setChecked(False)
        self.view.viewport().update()

    def update_section(self):
        pts = self.view.section_points
        if len(pts) >= 2 and self.dem_tiles:
            self.section_profile = section.compute_profile(self.dem_tiles, pts)
            self.section_graph.set_profile(self.section_profile)
            self.section_label.setText(section.stats_text(self.section_profile))
        elif len(pts) < 2:
            self.section_profile = None
            self.section_graph.set_profile(None)
        self.view.viewport().update()

    def clear_section(self):
        self.section_action.setChecked(False)
        self.view.section_points = []
        self.view.section_marker = None
        self.section_profile = None
        self.section_graph.set_profile(None)
        self.section_label.setText(section.stats_text(None))
        self.view.viewport().update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.view.bird_mode:
            self.bird_action.setChecked(False)
        elif e.key() == Qt.Key_Escape and self.view.section_mode:
            self.clear_section()
        elif e.key() in (Qt.Key_Backspace, Qt.Key_Delete) and self.view.section_mode \
                and self.view.section_points:
            self.view.section_points.pop()          # 最後の点を取り消す
            self.update_section()
        else:
            super().keyPressEvent(e)

    def _graph_hover(self, lon, lat):
        self.view.section_marker = (lon, lat)
        self.view.viewport().update()

    def _graph_leave(self):
        self.view.section_marker = None
        self.view.viewport().update()

    def _map_hover(self, lon, lat):
        if self.section_profile is not None and not self.view.section_mode:
            self.section_graph.setProperty("meters_per_pixel", self.view.meters_per_pixel())
            self.section_graph.show_at(lon, lat)

    def save_section_png(self):
        if self.section_profile is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "断面図を画像で保存",
                                              os.path.expanduser("~/断面図.png"), "PNG画像 (*.png)")
        if path:
            self.section_dock.widget().grab().save(path)
            self.statusBar().showMessage(f"保存しました: {path}", 5000)

    def save_section_csv(self):
        if self.section_profile is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "断面図をCSVで保存",
                                              os.path.expanduser("~/断面図.csv"), "CSV (*.csv)")
        if path:
            section.write_csv(self.section_profile, path)
            self.statusBar().showMessage(f"保存しました: {path}", 5000)

    # ---------- 設定・最近開いたデータ ----------
    def _get_list(self, key):
        try:
            v = json.loads(self.settings.value(key, "[]"))
            return v if isinstance(v, list) else []
        except (TypeError, ValueError):
            return []

    def _set_list(self, key, value):
        self.settings.setValue(key, json.dumps(value, ensure_ascii=False))

    def _remember_paths(self, paths, add):
        paths = [os.path.abspath(p) for p in paths]
        last = self._get_list("last_paths") if add else []
        last = last + [p for p in paths if p not in last]
        self._set_list("last_paths", last)
        recent = [r for r in self._get_list("recent") if r != last]
        self._set_list("recent", ([last] + recent)[:8])

    def _fill_recent_menu(self):
        self.recent_menu.clear()
        recent = self._get_list("recent")
        if not recent:
            a = self.recent_menu.addAction("（まだありません）")
            a.setEnabled(False)
            return
        for entry in recent:
            names = [os.path.basename(p.rstrip("/")) for p in entry]
            label = names[0] + (f" ほか {len(names) - 1} 件" if len(names) > 1 else "")
            a = self.recent_menu.addAction(label)
            a.setToolTip("\n".join(entry))
            a.setEnabled(all(os.path.exists(p) for p in entry))
            a.triggered.connect(lambda _c=False, e=entry: self.load(e))

    def open_last(self):
        """起動時: 前回のデータを開く"""
        last = self._get_list("last_paths")
        areas = [tuple(a) for a in self._get_list("online_areas")]
        exist = [p for p in last if os.path.exists(p)]
        if last and not exist:
            self.statusBar().showMessage("前回のデータが見つかりませんでした（移動または削除されています）", 8000)
        if exist:
            self.load(exist)
            self._set_list("online_areas", [list(a) for a in areas])   # load で消えた分を戻す
        if areas:
            self.fetch_online(areas, remember=False, fit=not exist)

    def restore_settings(self):
        st = self.settings
        geo = st.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.auto_open_action.setChecked(st.value("auto_open", True, type=bool))
        bg = st.value("background", tiles.LAYERS[0][0])
        self.set_background(bg if bg in [l[0] for l in tiles.LAYERS] + [tiles.LAYER_NONE] else tiles.LAYERS[0][0])
        self.opacity_slider.setValue(st.value("opacity", 75, type=int))
        mode = st.value("mode", render.MODE_COLOR_SHADE)
        if mode in render.MODES:
            self.mode = mode
            self.mode_box.setCurrentText(mode)
            for a in self.mode_group.actions():
                a.setChecked(a.text() == mode)
        ex = st.value("exaggeration", "1倍")
        if self.ex_box.findText(ex) >= 0:
            self.ex_box.setCurrentText(ex)
        self.fit_box.setChecked(st.value("fit_colors", True, type=bool))
        self.peak_action.setChecked(st.value("show_peaks", True, type=bool))
        self.online_action.setChecked(st.value("online_dem", True, type=bool))
        self.fill_action.setChecked(st.value("fill_gaps", True, type=bool))

    def closeEvent(self, e):
        st = self.settings
        st.setValue("geometry", self.saveGeometry())
        st.setValue("background", self.bg_box.currentText())
        st.setValue("opacity", self.opacity_slider.value())
        st.setValue("mode", self.mode)
        st.setValue("exaggeration", self.ex_box.currentText())
        st.setValue("fit_colors", self.fit_box.isChecked())
        st.setValue("show_peaks", self.peak_action.isChecked())
        st.setValue("online_dem", self.online_action.isChecked())
        st.setValue("fill_gaps", self.fill_action.isChecked())
        st.sync()
        super().closeEvent(e)

    def clear_dem_cache(self):
        size = dem_reader.cache_size()
        if size == 0:
            QMessageBox.information(self, APP_NAME, "保存済みのデータはありません。")
            return
        r = QMessageBox.question(
            self, APP_NAME,
            f"2回目から速く開くために保存している標高データ（{size / 1e6:,.0f} MB）を削除しますか？\n"
            "元のzipファイルは消えません。次に開くときは時間がかかります。")
        if r == QMessageBox.Yes:
            dem_reader.clear_cache()
            self.statusBar().showMessage("保存済みデータを削除しました", 5000)

    def close_dem(self):
        self.clear_section()
        if getattr(self, "bird_window", None) is not None:
            self.bird_window.close()
        self._set_list("last_paths", [])
        self._set_list("online_areas", [])
        self.view.online_dem = False
        self.dem_tiles, self.mosaic = [], None
        self.peaks_gen += 1
        self.data_label.setText("")
        self.detail_gen += 1
        self.detail_mosaic = None
        self.view.clear_detail()
        self.view.dem_item.setPixmap(QPixmap())
        self.view.dem_rect = None
        self.legend.img = None
        self.legend.update()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.load(paths)

    # ---------- 描画 ----------
    def redraw(self):
        if self.mosaic is None:
            return
        m, mode, ex = self.mosaic, self.mode, self.exaggeration
        image = self.run_busy("地図を描いています…", lambda _p, _c: make_dem_image(m, mode, ex))
        self.apply_dem_image(image)
        self.request_detail(now=True)

    def apply_dem_image(self, image):
        rgba, (x, y, w, h), (lo, hi) = image
        self.view.set_dem_image(to_qimage(rgba), QRectF(x, y, w, h))
        self.base_range = (lo, hi)
        self.legend.set_range(lo, hi, self.mode)

    # ---------- 詳細表示(見えている範囲を細かく描き直す) ----------
    def request_detail(self, now=False):
        if self.mosaic is None:
            return
        self.detail_timer.start(0 if now else 300)

    def start_detail(self):
        m = self.mosaic
        if m is None:
            return
        rect = self.view.visible_scene_rect()
        lon_w, lat_n = tiles.scene_to_lonlat(rect.left(), rect.top())
        lon_e, lat_s = tiles.scene_to_lonlat(rect.right(), rect.bottom())
        # 少し広めに作っておくと、少し動かしただけなら描き直しが見えない
        mx, my = (lon_e - lon_w) * 0.15, (lat_n - lat_s) * 0.15
        bbox = (max(lon_w - mx, m.lon_w), max(lat_s - my, m.lat_s),
                min(lon_e + mx, m.lon_e), min(lat_n + my, m.lat_n))
        self.detail_gen += 1
        gen = self.detail_gen
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:      # 標高データが画面の外
            self.view.clear_detail()
            self.detail_mosaic = None
            if self.base_range:
                self.legend.set_range(*self.base_range, self.mode)
            return
        vp = self.view.viewport().rect()
        px_w = max(1.0, vp.width() * 1.3)
        need_dlon = (lon_e - lon_w) / px_w                # 画面1ピクセルの大きさ(経度)
        fit = self.fit_box.isChecked()
        whole_visible = (bbox[0] <= m.lon_w and bbox[2] >= m.lon_e
                         and bbox[1] <= m.lat_s and bbox[3] >= m.lat_n)
        if m.dlon <= need_dlon * 1.2 and not (fit and not whole_visible):
            # 全体の絵で十分細かく、色も全体基準でよい
            self.view.clear_detail()
            self.detail_mosaic = None
            if self.base_range:
                self.legend.set_range(*self.base_range, self.mode)
            return
        max_cells = int(vp.width() * vp.height() * 1.3 * 1.3 * 1.7)
        dem_tiles, mode, ex = list(self.dem_tiles), self.mode, self.exaggeration
        base_range = None if fit else self.base_range

        def job():
            try:
                mos = dem_reader.build_mosaic(dem_tiles, max_cells=max_cells, bbox=bbox)
                vr = base_range or render.elevation_range(mos.elev)
                self._detail_ready.emit(gen, (mos, make_dem_image(mos, mode, ex, vr)))
            except Exception as e:
                self._detail_ready.emit(gen, e)

        threading.Thread(target=job, daemon=True).start()

    def apply_detail(self, gen, result):
        if gen != self.detail_gen or self.mosaic is None:
            return                              # もっと新しい描き直しが始まっている
        if isinstance(result, Exception):
            self.statusBar().showMessage(f"詳細表示に失敗しました: {result}", 8000)
            return
        mos, (rgba, (x, y, w, h), (lo, hi)) = result
        self.detail_mosaic = mos
        self.view.set_detail_image(to_qimage(rgba), QRectF(x, y, w, h))
        self.legend.set_range(lo, hi, self.mode)

    def set_mode(self, mode):
        self.mode = mode
        if self.mode_box.currentText() != mode:
            self.mode_box.setCurrentText(mode)
        for a in self.mode_group.actions():
            a.setChecked(a.text() == mode)
        self.redraw()

    def set_exaggeration(self, text):
        self.exaggeration = float(text.replace("倍", ""))
        self.redraw()

    def elevation_at(self, lon, lat):
        """その地点の標高の説明文。標高データの外なら None"""
        for m in (self.detail_mosaic, self.mosaic):   # 細かいデータを優先
            if m is None:
                continue
            r = int((m.lat_n - lat) / m.dlat)
            c = int((lon - m.lon_w) / m.dlon)
            h, w = m.elev.shape
            if 0 <= r < h and 0 <= c < w:
                break
        else:
            return None
        k, z = m.kind[r, c], m.elev[r, c]
        if k == dem_reader.KIND_SEA:
            return "海"
        if k == dem_reader.KIND_WATER:
            return "湖・川"
        if np.isnan(z):
            return "データなし"
        return f"標高 {z:,.1f} m"

    def show_position(self, lon, lat):
        text = (f"{format_dms(lat, '北緯', '南緯')}  {format_dms(lon, '東経', '西経')}"
                f"  ({lat:.5f}, {lon:.5f})")
        z = self.elevation_at(lon, lat)
        if z:
            text += f"   {z}"
        self.pos_label.setText(text)

    def connection_test(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ok, text = tiles.test_connection(f"{APP_NAME}/{APP_VERSION}")
        finally:
            QApplication.restoreOverrideCursor()
        if ok:
            QMessageBox.information(self, "地図の接続テスト", "成功\n\n" + text)
            self.tile_layer.retry()
        else:
            QMessageBox.warning(self, "地図の接続テスト", "失敗\n\n" + text)

    def show_about(self):
        import PySide6
        from PySide6.QtCore import qVersion
        history = "".join(f"<li><b>{v}</b>：{text}</li>" for v, text in HISTORY)
        QMessageBox.about(self, "バージョン情報", f"""
            <h2>{APP_NAME}（トポミル）</h2>
            <p>バージョン <b>{APP_VERSION}</b>（{APP_DATE}）</p>
            <p>国土地理院の標高データで地形を見る地図ソフト</p>
            <p>作者：{APP_AUTHOR}　／　{APP_LICENSE}
            {('<br><a href="' + _homepage() + '">' + _homepage() + '</a>') if _homepage() else ''}</p>
            <p>標高データ：国土地理院 基盤地図情報（数値標高モデル）<br>
            背景地図・標高タイル：国土地理院 地理院タイル<br>
            山名：© OpenStreetMap contributors（ODbL）</p>
            <p><small>Python {sys.version.split()[0]} / PySide6 {PySide6.__version__} /
            Qt {qVersion()} / numpy {np.__version__}</small></p>
            <p><b>変更履歴</b></p><ul>{history}</ul>""")

    def save_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "表示中の地図を画像として保存",
                                              os.path.expanduser("~/topomiru.png"), "PNG画像 (*.png)")
        if path:
            self.view.viewport().grab().save(path)
            self.statusBar().showMessage(f"保存しました: {path}")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setDesktopFileName("topomiru")  # タスクバーにアイコンを出すため
    win = MainWindow()
    win.show()
    win.view.show_area(*JAPAN)
    if len(sys.argv) > 1:
        QTimer.singleShot(200, lambda: win.load(sys.argv[1:]))
    elif win.auto_open_action.isChecked():
        QTimer.singleShot(200, win.open_last)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
