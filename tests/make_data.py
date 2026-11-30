"""
試験用の標高データ(基盤地図情報と同じ形式の XML / zip)を作る。
  sample/  … 10mメッシュ2区画(1つはzipの中のzip)と、途中から始まる5mメッシュ1区画
  patchy.zip … 5mメッシュの3次メッシュを35%だけ入れたzip(空白だらけ)
使い方: python3 make_data.py 出力フォルダ
"""
import io
import os
import random
import sys
import zipfile

import numpy as np

from terrain import terrain


def make_xml(lat_s, lon_w, lat_n, lon_e, nx, ny, typ, mesh, start=(0, 0), drop_tail=0):
    lat = lat_n - (np.arange(ny) + 0.5) * (lat_n - lat_s) / ny
    lon = lon_w + (np.arange(nx) + 0.5) * (lon_e - lon_w) / nx
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    flat = terrain(LA, LO).ravel()[start[1] * nx + start[0]:]
    if drop_tail:
        flat = flat[:-drop_tail]
    lines = "\n".join("海水面,-9999." if v < 0 else f"地表面,{v:.2f}" for v in flat.tolist())
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Dataset xmlns:gml="http://www.opengis.net/gml/3.2" xmlns="http://fgd.gsi.go.jp/spec/2008/FGD_GMLSchema" gml:id="Dataset1">
<DEM gml:id="DEM001"><type>{typ}</type><mesh>{mesh}</mesh><coverage gml:id="c">
<gml:boundedBy><gml:Envelope srsName="fguuid:jgd2011.bl"><gml:lowerCorner>{lat_s:.8f} {lon_w:.8f}</gml:lowerCorner><gml:upperCorner>{lat_n:.8f} {lon_e:.8f}</gml:upperCorner></gml:Envelope></gml:boundedBy>
<gml:gridDomain><gml:Grid dimension="2" gml:id="g"><gml:limits><gml:GridEnvelope><gml:low>0 0</gml:low><gml:high>{nx-1} {ny-1}</gml:high></gml:GridEnvelope></gml:limits><gml:axisLabels>x y</gml:axisLabels></gml:Grid></gml:gridDomain>
<gml:rangeSet><gml:DataBlock><gml:rangeParameters><gml:QuantityList uom="DEM構成点"></gml:QuantityList></gml:rangeParameters><gml:tupleList>
{lines}
</gml:tupleList></gml:DataBlock></gml:rangeSet>
<gml:coverageFunction><gml:GridFunction><gml:sequenceRule order="+x-y">Linear</gml:sequenceRule><gml:startPoint>{start[0]} {start[1]}</gml:startPoint></gml:GridFunction></gml:coverageFunction>
</coverage></DEM></Dataset>""".encode()


def main(out):
    sample = os.path.join(out, "sample")
    os.makedirs(sample, exist_ok=True)
    a = make_xml(34.66666667, 135.0, 34.75, 135.125, 1125, 750, "10mメッシュ（標高）", "523500")
    b = make_xml(34.66666667, 135.125, 34.75, 135.25, 1125, 750, "10mメッシュ（標高）", "523501", drop_tail=5000)
    c = make_xml(34.70833333, 135.0875, 34.71666667, 135.1, 225, 150, "5mメッシュ（標高）", "52350078", start=(10, 3))
    open(os.path.join(sample, "FG-GML-5235-00-DEM10B-20161001.xml"), "wb").write(a)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("FG-GML-5235-01-DEM10B-20161001.xml", b)
    with zipfile.ZipFile(os.path.join(sample, "PackDLMap.zip"), "w") as z:
        z.writestr("FG-GML-5235-01-DEM10B.zip", inner.getvalue())
        z.writestr("FG-GML-5235-00-78-DEM5A-20161001.xml", c)
    # 空白だらけの5mメッシュ
    random.seed(1)
    with zipfile.ZipFile(os.path.join(out, "patchy.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for k in range(2):
            la0, lo0 = 34.5833333, 135.0 + k * 0.125
            for i in range(10):
                for j in range(10):
                    if random.random() < 0.35:
                        s_, w_ = la0 + i * 30 / 3600, lo0 + j * 45 / 3600
                        z.writestr(f"FG-GML-5235-0{k}-{i}{j}-DEM5A.xml",
                                   make_xml(s_, w_, s_ + 30 / 3600, w_ + 45 / 3600, 225, 150,
                                            "5mメッシュ（標高）", f"52350{k}{i}{j}"))


if __name__ == "__main__":
    main(sys.argv[1])
