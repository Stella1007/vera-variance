#!/usr/bin/env bash
# Download the two public ledgers and convert them to the parquet files the code reads.
#   data/pgh/pgh_gl_2021_2024.parquet      City of Pittsburgh general ledger (Checkbook Data), FY2021-2024
#   data/retail/online_retail_ii.parquet   UCI Online Retail II
# Run from the repository root. Set VERA_DATA to use another folder.
set -euo pipefail
DATA="${VERA_DATA:-$(pwd)/data}"
mkdir -p "$DATA/pgh" "$DATA/retail"

# 1) City of Pittsburgh Checkbook Data (Socrata resource t8t2-4b5n).
#    Dataset page: https://fiscalfocus.pittsburghpa.gov/d/t8t2-4b5n
#    The portal is refreshed nightly; the paper uses data downloaded on 11 December 2026, so a new download can
#    differ slightly.
if [ ! -f "$DATA/pgh/pgh_gl_2021_2024.parquet" ]; then
  python experiments/download_pgh.py "$DATA/pgh/pgh_gl_2021_2024.parquet"
fi

# 2) UCI Online Retail II (UCI id 502, DOI 10.24432/C5CG6D, CC BY 4.0).
#    Dataset page: https://archive.ics.uci.edu/dataset/502/online+retail+ii
if [ ! -f "$DATA/retail/online_retail_ii.parquet" ]; then
  curl -L -o "$DATA/online_retail_ii.zip" "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
  unzip -o "$DATA/online_retail_ii.zip" -d "$DATA/retail"
  python experiments/prep_retail.py "$DATA/retail/online_retail_II.xlsx" "$DATA/retail/online_retail_ii.parquet"
fi
ls -l "$DATA/pgh" "$DATA/retail"
