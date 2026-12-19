#!/usr/bin/env bash
# Renders site/og-card.html to site/og.png (1200x630) with headless Chrome. Needs the site served locally.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${URL:-http://localhost:5218/og-card.html}
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1200,630 \
  --virtual-time-budget=4000 --screenshot="$PWD/site/og.png" "$URL"
