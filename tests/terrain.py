"""試験用の架空の地形(緯度・経度 → 標高 m)。海はマイナス"""
import numpy as np


def terrain(lat, lon):
    return (900 * np.exp(-((lat - 34.70) ** 2 / 0.0008 + (lon - 135.10) ** 2 / 0.0015))
            + 600 * np.exp(-((lat - 34.73) ** 2 / 0.0004 + (lon - 135.19) ** 2 / 0.0006))
            + 80 * np.sin(lon * 400) * np.cos(lat * 350) + 120 * (lat - 34.67) / 0.08)
