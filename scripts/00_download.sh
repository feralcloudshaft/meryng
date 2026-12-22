#!/usr/bin/env bash
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# Fetch Binance USD-M futures daily dumps for a date range.
#
#   ./scripts/00_download.sh 2026-08-20 2026-09-20 [trades|bookTicker|aggTrades]
#
# Must be run on a machine with direct internet access -- data.binance.vision is
# blocked by the sandbox egress policy, so this cannot run inside the agent
# workspace. Idempotent: existing files are skipped.
set -u
FROM=${1:?usage: 00_download.sh FROM TO [kind]}
TO=${2:?usage: 00_download.sh FROM TO [kind]}
KIND=${3:-trades}
SYMBOL=${SYMBOL:-BTCUSDT}
BASE=https://data.binance.vision/data/futures/um/daily
DEST="$(cd "$(dirname "$0")/.." && pwd)/$KIND"
mkdir -p "$DEST"

# GNU date and BSD (macOS) date disagree about arithmetic; support both.
next_day() {
  date -j -v+1d -f %Y-%m-%d "$1" +%Y-%m-%d 2>/dev/null || date -I -d "$1 + 1 day"
}

d=$FROM; ok=0; miss=0; skip=0
while [[ "$d" < "$TO" || "$d" == "$TO" ]]; do
  f="$DEST/$SYMBOL-$KIND-$d.zip"
  if [[ -s "$f" ]]; then
    skip=$((skip+1))
  elif curl -sf -o "$f" "$BASE/$KIND/$SYMBOL/$SYMBOL-$KIND-$d.zip"; then
    ok=$((ok+1)); echo "  ok   $d"
  else
    rm -f "$f"; miss=$((miss+1)); echo "  MISS $d"
  fi
  d=$(next_day "$d")
done
echo "downloaded $ok, already had $skip, missing $miss -> $DEST"
