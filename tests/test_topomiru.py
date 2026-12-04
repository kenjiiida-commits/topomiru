"""
TOPOMIRU の試験。run_tests.sh から動かす(試験用サーバーと試験用データを用意してくれる)。
ネットにはつながず、試験用サーバー(fake_server.py)を本物の代わりに使う。
"""
import os
import sys
import time
import unittest
from datetime import date, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import dem_reader
import demtiles
import main as M
import section
import sun
import tiles
import view3d
from terrain import terrain

DATA = os.environ.get("TOPOMIRU_TEST_DATA", os.path.join(HERE, "data"))
SAMPLE = os.path.join(DATA, "sample")
PATCHY = os.path.join(DATA, "patchy.zip")
app = QApplication.instance() or QApplication([])


def wait(sec):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents()
        time.sleep(0.02)


def wait_bird(bw, limit=120):
    t = time.time()
    wait(0.3)
    while (bw.terrain is None or bw.building or bw.near_building) and time.time() - t < limit:
        wait(0.1)
    wait(1.0)


def profile_error(tile_list, pts):
    p = section.compute_profile(tile_list, pts)
    ok = np.isfinite(p.elev) & (terrain(p.lats, p.lons) >= 0)
    return p, np.abs(p.elev[ok] - terrain(p.lats[ok], p.lons[ok]))


class TestData(unittest.TestCase):
    def test_zip_xml_and_section_accuracy(self):
        """基盤地図情報の XML / zip(中のzip、途中から始まるデータ)を正しく読める"""
        tl, err = dem_reader.load_paths([SAMPLE], use_cache=False)
        self.assertEqual(len(tl), 3, err)
        pts = [(135.02, 34.70), (135.10, 34.70), (135.20, 34.73)]
        p, e = profile_error(tl, pts)
        self.assertLess(e.mean(), 1.5)
        total = section.haversine(*pts[0], *pts[1]) + section.haversine(*pts[1], *pts[2])
        self.assertAlmostEqual(p.total, float(total), delta=1.0)

    def test_cache_is_memory_mapped(self):
        """2回目は保存データから、必要な分だけ読む形で開く"""
        import shutil
        import tempfile
        d = tempfile.mkdtemp()
        z = os.path.join(d, "p.zip")
        shutil.copy(PATCHY, z)
        a, _ = dem_reader.load_paths([z])
        b, _ = dem_reader.load_paths([z])
        self.assertTrue(isinstance(b[0].elev.base, np.memmap))
        ma, mb = dem_reader.build_mosaic(a), dem_reader.build_mosaic(b)
        self.assertTrue(np.array_equal(np.nan_to_num(ma.elev), np.nan_to_num(mb.elev)))

    def test_online_elevation_tiles(self):
        """地理院の標高タイル(PNG)を正しく標高に直せる"""
        tl = demtiles.get_area((135.05, 34.67, 135.15, 34.73), "test")
        self.assertTrue(any("5m" in t.dem_type for t in tl))
        _, e = profile_error(tl, [(135.06, 34.70), (135.14, 34.70)])
        self.assertLess(e.mean(), 1.0)


class TestCalc(unittest.TestCase):
    def test_climb_smoothing(self):
        """累積標高は細かいばらつきを数えない"""
        rng = np.random.default_rng(0)
        dist = np.arange(0, 5000, 1.0)
        true = 100 * np.sin(dist / 5000 * np.pi)
        up, down = section.climb(dist, true + rng.normal(0, 0.5, dist.size))
        self.assertAlmostEqual(up, 100, delta=5)
        self.assertAlmostEqual(down, 100, delta=5)

    def test_sun_position(self):
        az, alt = sun.sun_position(datetime(2026, 6, 21, 11, 43, tzinfo=sun.JST), 35.68, 139.77)
        self.assertAlmostEqual(alt, 77.8, delta=0.5)
        self.assertAlmostEqual(az, 180, delta=3)
        rise, sset = sun.sunrise_sunset(date(2026, 6, 21), 35.68, 139.77)    # 東京 4:25 / 19:00
        self.assertLessEqual(abs((rise.hour * 60 + rise.minute) - (4 * 60 + 25)), 4)
        self.assertLessEqual(abs((sset.hour * 60 + sset.minute) - (19 * 60 + 0)), 4)


class TestWindow(unittest.TestCase):
    def setUp(self):
        self.w = M.MainWindow()
        self.w.resize(1200, 820)
        self.w.show()
        wait(0.2)

    def tearDown(self):
        bw = getattr(self.w, "bird_window", None)
        if bw is not None:
            bw.close()
        self.w.close()
        wait(0.1)

    def test_gap_fill(self):
        """5mメッシュの空白を標高タイルで埋める"""
        self.w.fill_action.setChecked(True)
        self.w.load([PATCHY])
        gap = float(np.mean(self.w.mosaic.kind == dem_reader.KIND_NODATA))
        self.assertLess(gap, 0.01)
        self.assertTrue(any(demtiles.is_online_tile(t) for t in self.w.dem_tiles))

    def test_peaks_when_panning(self):
        """地図を動かすと、見えている範囲の山名を取る"""
        self.w.view.show_area(135.0, 34.6, 135.3, 34.8)
        t = time.time()
        while not self.w.peaks and time.time() - t < 20:
            wait(0.1)
        self.assertIn("主峰", [p["name"] for p in self.w.peaks])

    def test_bird_labels_hidden_peak(self):
        """鳥瞰図で、手前の山に隠れた山の名前は出さない"""
        self.w.load([SAMPLE])
        cam = view3d.Camera(lon=135.035, lat=34.695, yaw=view3d.bearing(135.035, 34.695, 135.10, 34.70),
                            pitch=-3, agl=150, fov=60, distance=20000)
        self.w.open_bird(cam)
        bw = self.w.bird_window
        t = time.time()
        while not bw.extra_peaks and time.time() - t < 20:
            wait(0.1)
        wait_bird(bw)
        names = [lb[2] for lb in bw.canvas.labels]
        self.assertIn("主峰", names)
        self.assertNotIn("裏山", names)
        bw.grab()                                # 縦書きの描画がこわれないか

    def test_bird_drag_and_sun(self):
        """ドラッグの向き(景色をつかむ)と、太陽の光の当て直し"""
        cam = view3d.Camera(lon=135.04, lat=34.69, yaw=80, pitch=-8, agl=300, fov=60, distance=10000)
        self.w.open_bird(cam)
        bw = self.w.bird_window
        bw.invert_box.setChecked(False)
        wait_bird(bw)
        cv = bw.canvas
        QTest.mousePress(cv, Qt.LeftButton, Qt.NoModifier, QPoint(300, 200))
        ev = QMouseEvent(QMouseEvent.MouseMove, QPointF(340, 200), QPointF(340, 200),
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(cv, ev)
        QTest.mouseRelease(cv, Qt.LeftButton, Qt.NoModifier, QPoint(340, 200))
        self.assertAlmostEqual(bw.cam.yaw, 70, delta=0.5)     # 右へドラッグ → 景色が右へ(左を向く)
        bw.light_box.setCurrentIndex(1)
        bw._jump_sun(True)
        t = time.time()
        while any(x.light_key != bw.light.key for x in [bw.terrain] + bw.near) and time.time() - t < 30:
            wait(0.05)
        self.assertTrue(bw.light.sun and -1 < bw.light.alt < 6)
        self.assertTrue(all(x.light_key == bw.light.key for x in [bw.terrain] + bw.near))

    def test_bird_photo_ground(self):
        """地面に写真を貼れる"""
        cam = view3d.Camera(lon=135.04, lat=34.685, yaw=70, pitch=-12, agl=600, fov=60, distance=10000)
        self.w.open_bird(cam)
        bw = self.w.bird_window
        wait_bird(bw)
        bw.ground_box.setCurrentText("写真")
        wait_bird(bw)
        self.assertEqual(bw.terrain.ground, "写真")

    def test_sky_opens_soramado(self):
        """「夜空」：クリックした地点と山名を、そらみ窓に渡して開く"""
        import json
        import stat
        import tempfile
        tmp = tempfile.mkdtemp()
        fake = os.path.join(tmp, "soramado")
        got = os.path.join(tmp, "args.txt")
        with open(fake, "w") as f:
            f.write(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{got}"\n')
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        old = os.environ["PATH"]
        os.environ["PATH"] = tmp + os.pathsep + old
        try:
            self.w.sky_action.setChecked(True)
            self.assertTrue(self.w.view.sky_mode)
            self.w.view.sky_point.emit(135.05, 34.70)
            self.assertFalse(self.w.view.sky_mode)
            t = time.time()
            while not os.path.exists(got) and time.time() - t < 30:
                wait(0.1)
            wait(0.3)
            with open(got, encoding="utf-8") as f:
                args = f.read().split("\n")
        finally:
            os.environ["PATH"] = old
        self.assertEqual(args[:4], ["--lat", "34.700000", "--lon", "135.050000"])
        self.assertIn("--peaks", args)
        with open(args[args.index("--peaks") + 1], encoding="utf-8") as f:
            d = json.load(f)
        self.assertTrue(all({"name", "lat", "lon"} <= set(p) for p in d["peaks"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
