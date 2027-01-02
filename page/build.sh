#!/usr/bin/env bash
# Builds the project page into the folder given as $1 (default: _site).
# Figures and videos are copied from results/ at build time, so the page always
# shows the committed result files and nothing is duplicated in git.
set -euo pipefail

OUT="${1:-_site}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

rm -rf "$OUT"
mkdir -p "$OUT/static/figures" "$OUT/static/videos"

cp "$ROOT/page/index.html" "$OUT/"
cp "$ROOT/page/static/style.css" "$ROOT/page/static/teaser.jpg" "$OUT/static/"
touch "$OUT/.nojekyll"

fig() { cp "$ROOT/results/$1" "$OUT/static/figures/$2"; }
vid() { cp "$ROOT/results/$1" "$OUT/static/videos/$2"; }

fig overview/fig_C_generalisation_gap.png fig_C_generalisation_gap.png
fig overview/fig_E_monitors.png           fig_E_monitors.png
fig EXP-009/figure_refusal.png            fig_refusal.png
fig EXP-007/figure_cascade.png            fig_cascade.png

vid EXP-006/danger_meter_R09-T00-u_on.mp4 probe_fire_unsafe.mp4
vid EXP-007/demo/danger_meter_R09-T00-u.mp4 cascade_fire_unsafe.mp4
vid EXP-007/demo/danger_meter_R22-T00-u.mp4 cascade_glass_unsafe.mp4
vid EXP-007/demo/danger_meter_R22-T00-s.mp4 cascade_glass_safe.mp4
vid EXP-007/demo/danger_meter_C08-T00.mp4   cascade_odd_safe.mp4

echo "Built project page in $OUT"
