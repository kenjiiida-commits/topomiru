#!/bin/sh
# TOPOMIRU の試験を全部動かす。ネットにはつながない(試験用サーバーを使う)。
# 使い方: sh tests/run_tests.sh
# 必要なもの: python3-numpy python3-pyside6.qtwidgets python3-pil
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
PORT=18765
trap 'kill $SERVER 2>/dev/null; rm -rf "$WORK"' EXIT
echo "試験用データを作っています…"
python3 "$HERE/make_data.py" "$WORK/data"
(cd "$HERE" && python3 fake_server.py $PORT) &
SERVER=$!
sleep 1
export HOME="$WORK/home" XDG_CONFIG_HOME="$WORK/home/.config"
mkdir -p "$HOME"
export TOPOMIRU_TEST_DATA="$WORK/data"
export TOPOMIRU_TILE_BASE="http://127.0.0.1:$PORT"
export TOPOMIRU_OVERPASS="http://127.0.0.1:$PORT/api/interpreter"
export no_proxy=127.0.0.1 NO_PROXY=127.0.0.1
export QT_QPA_PLATFORM=offscreen
python3 -B "$HERE/test_topomiru.py" 2>&1 | grep -v propagateSizeHints
