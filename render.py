"""
標高データから地図の絵(段彩図・陰影起伏図)を作る部分。
"""

import numpy as np

from dem_reader import KIND_SEA, KIND_WATER, KIND_NODATA

# 段彩(標高ごとの色)。(割合 0〜1, R, G, B)
COLOR_STOPS = [
    (0.00, 74, 140, 74),     # 低地: 緑
    (0.20, 150, 190, 100),   # 黄緑
    (0.45, 230, 215, 140),   # 黄土
    (0.70, 185, 135, 90),    # 茶
    (0.88, 150, 110, 90),    # こげ茶
    (1.00, 245, 242, 238),   # 山頂: 白
]
SEA_COLOR = (150, 195, 230)
WATER_COLOR = (120, 175, 225)
NODATA_COLOR = (235, 235, 235)

MODE_COLOR_SHADE = "段彩＋陰影"
MODE_COLOR = "段彩のみ"
MODE_SHADE = "陰影のみ"
MODES = [MODE_COLOR_SHADE, MODE_COLOR, MODE_SHADE]


def elevation_range(elev):
    """色分けに使う標高の範囲(極端な値を除く)"""
    v = elev[np.isfinite(elev)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [0.5, 99.5])
    lo, hi = float(lo), float(hi)
    if hi - lo < 2:          # ほぼ平らな所
        mid = (hi + lo) / 2
        lo, hi = mid - 1, mid + 1
    return lo, float(hi)


def hillshade(elev, cell_x_m, cell_y_m, azimuth=315.0, altitude=45.0, exaggeration=1.0):
    """陰影起伏(0〜1)。光は北西(azimuth=315度)の高さ45度から当てる。"""
    z = np.where(np.isfinite(elev), elev, 0.0).astype(np.float32) * exaggeration
    dz_dy, dz_dx = np.gradient(z, cell_y_m, cell_x_m)
    dz_dy = -dz_dy  # 行は北→南なので向きを反転して「北向きが正」にする
    az = np.radians(azimuth)
    alt = np.radians(altitude)
    # 光の向き(東, 北, 上)
    lx, ly, lz = np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)
    shade = (-dz_dx * lx - dz_dy * ly + lz) / np.sqrt(dz_dx ** 2 + dz_dy ** 2 + 1)
    return np.clip(shade, 0, 1)


def color_ramp(elev, lo, hi):
    """標高を色(高さ×幅×3, 0〜255)に変換する"""
    t = np.clip((np.nan_to_num(elev, nan=lo) - lo) / (hi - lo), 0, 1)
    stops = np.array(COLOR_STOPS, dtype=np.float32)
    rgb = np.empty(elev.shape + (3,), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = np.interp(t, stops[:, 0], stops[:, c + 1])
    return rgb


def render(mosaic, mode=MODE_COLOR_SHADE, exaggeration=1.0, value_range=None):
    """地図画像を RGBA (高さ×幅×4, uint8) で返す。
    value_range=(最低, 最高) を渡すと、その範囲で色分けする。"""
    elev, kind = mosaic.elev, mosaic.kind
    lo, hi = value_range if value_range else elevation_range(elev)
    cx, cy = mosaic.cell_size_m()
    shade = hillshade(elev, cx, cy, exaggeration=exaggeration)

    if mode == MODE_SHADE:
        g = 255 * (0.15 + 0.85 * shade)
        rgb = np.repeat(g[..., None], 3, axis=2)
    else:
        rgb = color_ramp(elev, lo, hi)
        if mode == MODE_COLOR_SHADE:
            # 陰影を重ねる(平らな所は元の色、影の所は暗く、日なたは少し明るく)
            flat = np.sin(np.radians(45.0))
            k = 1.0 + 0.9 * (shade - flat)
            rgb = rgb * k[..., None]

    rgb = np.clip(rgb, 0, 255)
    rgb[kind == KIND_SEA] = SEA_COLOR
    rgb[kind == KIND_WATER] = WATER_COLOR
    rgb[kind == KIND_NODATA] = NODATA_COLOR

    out = np.empty(elev.shape + (4,), dtype=np.uint8)
    out[..., :3] = rgb.astype(np.uint8)
    out[..., 3] = 255
    out[kind == KIND_NODATA, 3] = 0       # データのない所は透明にして、下の背景地図を見せる
    return out, (lo, hi)


def legend_image(lo, hi, width=24, height=200):
    """凡例(縦長の色の帯)。上が高い。"""
    vals = np.linspace(hi, lo, height, dtype=np.float32)[:, None].repeat(width, axis=1)
    rgb = color_ramp(vals, lo, hi)
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = rgb.astype(np.uint8)
    out[..., 3] = 255
    return out
