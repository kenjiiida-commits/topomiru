"""
太陽の位置と、光・空の色。
日時(日本時間)と場所から、太陽の方位(北=0、東=90)と高さ(度)を計算する。
精度はおよそ0.5度(景色を描くには十分)。
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

JST = timezone(timedelta(hours=9))


def sun_position(dt, lat, lon):
    """dt(タイムゾーン付きの日時)に、緯度 lat・経度 lon から見た太陽の (方位, 高さ) を度で返す"""
    t = dt.astimezone(timezone.utc)
    jd = t.timestamp() / 86400.0 + 2440587.5
    n = jd - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = math.radians(L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst = (280.46061837 + 360.98564736629 * n) % 360
    ha = math.radians(gmst + lon) - ra
    la = math.radians(lat)
    alt = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))
    alt_deg = math.degrees(alt)
    # 地平線近くは大気で少し浮き上がって見える(大気差)
    if alt_deg > -1.0:
        alt_deg += 1.02 / math.tan(math.radians(alt_deg + 10.3 / (alt_deg + 5.11))) / 60.0
    return math.degrees(az) % 360, alt_deg


def sunrise_sunset(date, lat, lon):
    """その日の日の出・日の入りの日時(日本時間)。白夜などで見つからなければ None"""
    start = datetime(date.year, date.month, date.day, tzinfo=JST)
    prev = None
    rise = sset = None
    for m in range(0, 24 * 60 + 1, 2):
        t = start + timedelta(minutes=m)
        alt = sun_position(t, lat, lon)[1] + 0.27    # 太陽の上の縁(半径の分)。大気差は計算済み
        if prev is not None:
            if prev < 0 <= alt and rise is None:
                rise = t
            if prev >= 0 > alt:
                sset = t
        prev = alt
    return rise, sset


@dataclass
class Light:
    """地形に当てる光"""
    az: float = 315.0        # 光の来る方位
    alt: float = 45.0        # 光の高さ
    sun: bool = False        # 太陽モードか(色や空が変わる)

    @property
    def key(self):
        return (round(self.az, 1), round(self.alt, 1), self.sun)


FIXED = Light()


def light_factors(light):
    """(環境光の強さ, 直射光の強さ, 光の色RGB) を返す"""
    if not light.sun:
        return 0.364, 0.9, np.array([1.0, 1.0, 1.0], np.float32)   # これまでの見た目と同じ
    a = light.alt
    warm = float(np.clip(a / 14.0, 0.0, 1.0))                     # 低い太陽ほど赤い
    color = np.array([1.0, 0.55 + 0.45 * warm, 0.32 + 0.68 * warm], np.float32)
    night = float(np.clip((a + 6.0) / 6.0, 0.0, 1.0))             # 日没後は暗く(薄明 -6度まで)
    ambient = 0.22 + 0.2 * night
    direct = 0.95 * float(np.clip((a + 1.0) / 3.0, 0.0, 1.0))     # 沈むと直射光はなくなる
    direct *= 1.0 + 1.3 * (1.0 - warm)          # 低い太陽は、太陽を向いた斜面だけを強く照らす(赤富士)
    return ambient * (0.35 + 0.65 * night), direct, color


def apply_light(base, shade, light, photo=False):
    """色(高さ×幅×3)に陰影と光の色を当てる。shade は 0〜1 の陰影。
    photo=True(航空写真など。もともと影が写っている)のときは陰影を弱めにする"""
    amb, dif, color = light_factors(light)
    if not light.sun:
        flat = math.sin(math.radians(45.0))
        k = 1.0 + (0.55 if photo else dif) * (shade - flat)
        out = base.astype(np.float32) * k[..., None]
    elif photo:
        lit = (amb + dif * shade[..., None] * color) / 0.95
        out = base.astype(np.float32) * (0.45 + 0.55 * lit)
    else:
        lit = (amb + dif * shade[..., None] * color) / 0.95
        out = base.astype(np.float32) * lit
    return np.clip(out, 0, 255).astype(np.uint8)


def sky_colors(light):
    """(天頂の色, 地平線の色, 霞の色) を返す"""
    day_top, day_hor = np.array([110, 160, 220.]), np.array([215, 230, 245.])
    if not light.sun:
        return day_top, day_hor, np.array([200, 215, 232.])
    a = light.alt
    gold_top, gold_hor = np.array([80, 110, 175.]), np.array([250, 175, 115.])
    dusk_top, dusk_hor = np.array([25, 35, 70.]), np.array([120, 80, 90.])
    night_top, night_hor = np.array([6, 9, 22.]), np.array([20, 25, 45.])
    if a >= 12:
        top, hor = day_top, day_hor
    elif a >= 2:
        t = (a - 2) / 10
        top, hor = gold_top + (day_top - gold_top) * t, gold_hor + (day_hor - gold_hor) * t
    elif a >= -4:
        t = (a + 4) / 6
        top, hor = dusk_top + (gold_top - dusk_top) * t, dusk_hor + (gold_hor - dusk_hor) * t
    elif a >= -10:
        t = (a + 10) / 6
        top, hor = night_top + (dusk_top - night_top) * t, night_hor + (dusk_hor - night_hor) * t
    else:
        top, hor = night_top, night_hor
    haze = hor * 0.85 + top * 0.15
    return top, hor, haze


def describe(light):
    if not light.sun:
        return "光：北西から（固定）"
    if light.alt < -6:
        state = "夜"
    elif light.alt < 0:
        state = "薄明"
    elif light.alt < 6:
        state = "日の出・日の入りごろ"
    else:
        state = "昼"
    names = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
             "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
    d = names[int(((light.az % 360) + 11.25) // 22.5) % 16]
    return f"太陽：{d}（{light.az:.0f}°）の高さ {light.alt:.1f}°　{state}"
