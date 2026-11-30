#!/usr/bin/env bash
# A video of one net pen's water (about 30 s, 1920x1080, 30 fps): Kattholmen's
# north-west pen in the pen-scale 3D case over the flood, high water and the
# turn (07:00-13:00 UTC on 2025-08-24), the surface layer coloured by speed,
# with the viewer's pen panel (the inflow through the net, the flushing time,
# the speeds inside, around and without the farm, the profile over depth).
#
#   ./scripts/pen_video.sh RUN.dgsnap OPEN_RUN.dgsnap [out_dir]   # default output/video
#
# RUN is cases/froya/kattholmen_pen_3d.toml's snapshot, OPEN_RUN the same case
# with --set farm.drag_share=0.0 (paths relative to the repository). The camera
# path is scripts/pen_video/pen.cam (viz/src/record.rs has the format); its first
# second is held while the scene and the pen panel load, and cut.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$(realpath "$1")
open=$(realpath "$2")
out="${3:-output/video}"
frames="$PWD/$out/pen_frames"
mkdir -p "$frames"
rm -rf "${frames:?}"/*
(cd viz && cargo build --release)
(cd viz && RUST_LOG=error target/release/dg-viz --replay "$run" --station pen --pen-open "$open" \
    --vz 1 --sheet off --layer surface --scale-max 0.4 --water-alpha 0.6 --minimap off \
    --ui legend --size 1920x1080 --fps 30 --record "$frames" \
    --camera ../scripts/pen_video/pen.cam) | grep -E "frames \(model" | tail -1
ffmpeg -v error -y -framerate 30 -start_number 30 -i "$frames/frame_%05d.png" \
    -c:v libx264 -preset slow -crf 20 -profile:v high -pix_fmt yuv420p -movflags +faststart \
    "$out/kattholmen_pen_flood.mp4"
echo "wrote $out/kattholmen_pen_flood.mp4"
