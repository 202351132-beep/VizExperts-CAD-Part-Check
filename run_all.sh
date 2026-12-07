#!/usr/bin/env bash
# Runs the part checker on every provided test image.
set -e
cd "$(dirname "$0")"
OUT=outputs
for t in "" _TestImage _TestImage2 _TestImage3; do
  python src/part_checker.py --dir data --real "data/BG_00${t}.png" --name "case1_BG_00${t}" --out "$OUT"
done
python src/part_checker.py --dir data/TestCase2 --name case2_BG_00 --out "$OUT"
