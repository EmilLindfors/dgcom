#!/bin/bash
# Fetch the sea chart's public depth data in a box from Kartverket's WFS
# (wfs.dybdedata): the chart's coast (Kystkontur), depth contours
# (Dybdekurve: 10, 20, 50, 100 m ... below chart datum), shoals with their
# least depth (Grunne), soundings (Dybdepunkt), land areas (Landareal) and
# depth areas (Dybdeareal), each as a GML answer in EPSG:25833, for
# `scripts/shore_check.py chart=<dir>`. The chart's level of detail, which
# is public; finer depths (multibeam surveys) are restricted in Norway.
#
# Usage:
#   ./scripts/kartverket_chart.sh <min_lon> <min_lat> <max_lon> <max_lat> <out_dir>
#
# Example (about a kilometre around the Kattholmen farm, 2026-12-02):
#   ./scripts/kartverket_chart.sh 8.655 63.860 8.703 63.882 output/shore/chart

set -euo pipefail

if [ $# -lt 5 ]; then
    sed -n '2,14p' "$0"
    exit 1
fi

MIN_LON="$1"
MIN_LAT="$2"
MAX_LON="$3"
MAX_LAT="$4"
OUT="$5"
mkdir -p "$OUT"
for t in Kystkontur Dybdekurve Dybdepunkt Grunne Landareal Dybdeareal; do
    f="$OUT/$t.xml"
    # The bbox in EPSG:4258 takes latitude first; one page of 5,000 features
    curl -sf -m 120 -G "https://wfs.geonorge.no/skwms1/wfs.dybdedata" \
        --data-urlencode "service=WFS" --data-urlencode "version=2.0.0" \
        --data-urlencode "request=GetFeature" --data-urlencode "typeNames=app:$t" \
        --data-urlencode "count=5000" --data-urlencode "srsName=urn:ogc:def:crs:EPSG::25833" \
        --data-urlencode "bbox=$MIN_LAT,$MIN_LON,$MAX_LAT,$MAX_LON,urn:ogc:def:crs:EPSG::4258" \
        -o "$f"
    n=$(grep -o '<wfs:member' "$f" | wc -l)
    echo "$t: $n features"
    if [ "$n" -ge 5000 ]; then
        echo "  $t has more than one page: use a smaller box" >&2
    fi
done
