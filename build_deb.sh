#!/bin/sh
# TOPOMIRU の DEB ファイルを作る。バージョンは main.py の APP_VERSION から読む。
# 使い方: sh build_deb.sh
set -e
cd "$(dirname "$0")"
VERSION=$(sed -n 's/^APP_VERSION = "\(.*\)".*/\1/p' main.py)
. ./packaging/maintainer.conf
OUT=build/topomiru_${VERSION}_all
rm -rf "$OUT"
mkdir -p "$OUT/DEBIAN" "$OUT/usr/bin" "$OUT/usr/share/topomiru" "$OUT/usr/share/applications" \
         "$OUT/usr/share/icons/hicolor/scalable/apps" "$OUT/usr/share/doc/topomiru"

cp main.py dem_reader.py render.py tiles.py section.py view3d.py peaks.py demtiles.py photo.py sun.py mapview.py "$OUT/usr/share/topomiru/"
echo "$HOMEPAGE" > "$OUT/usr/share/topomiru/homepage"
cp packaging/topomiru.desktop "$OUT/usr/share/applications/"
cp packaging/topomiru.svg "$OUT/usr/share/icons/hicolor/scalable/apps/"
cp README.md CHANGELOG.md "$OUT/usr/share/doc/topomiru/"
cp LICENSE "$OUT/usr/share/doc/topomiru/copyright"

cat > "$OUT/usr/bin/topomiru" <<'EOF'
#!/bin/sh
exec python3 -B /usr/share/topomiru/main.py "$@"
EOF

cat > "$OUT/DEBIAN/control" <<EOF
Package: topomiru
Version: ${VERSION}
Section: science
Priority: optional
Architecture: all
Depends: python3, python3-numpy, python3-pyside6.qtcore, python3-pyside6.qtgui, python3-pyside6.qtwidgets
Maintainer: ${MAINTAINER_NAME} <${MAINTAINER_EMAIL}>
Homepage: ${HOMEPAGE}
Description: Terrain map viewer for GSI elevation data (Japan)
 Shows elevation data from the Geospatial Information Authority of Japan
 (Fundamental Geospatial Data DEM zip files or GSI elevation tiles) as
 color relief and hillshade maps, elevation profiles, and 3D bird's-eye
 views with mountain names.
EOF

find "$OUT" -type d -exec chmod 755 {} \;
find "$OUT" -type f -exec chmod 644 {} \;
chmod 755 "$OUT/usr/bin/topomiru"
dpkg-deb --root-owner-group --build "$OUT" >/dev/null
echo "できました: $OUT.deb"
