#!/bin/bash
# Samply profiling script for a case or an example
#
# Samply is a modern sampling profiler with an excellent web UI.
# It's often easier to use than perf/flamegraph on Linux.
#
# Prerequisites:
#   cargo install samply
#
# Usage (a case file, or an example's name, then its own options; see profile_target.sh):
#   ./scripts/samply.sh cases/tidal_channel/three_d.toml --set run.duration_hours=1.0
#   ./scripts/samply.sh advection_1d
#   CARGO_FLAGS="--no-default-features --features parallel,simd" ./scripts/samply.sh <case.toml>

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/profile_target.sh"

echo "========================================"
echo "  Samply Profiling"
echo "========================================"
echo "  Running:  $NAME ${RUN_ARGS[*]:-}"
echo "========================================"
echo

# Check if samply is installed
if ! command -v samply &> /dev/null; then
    echo "Error: samply not found. Install with:"
    echo "  cargo install samply"
    exit 1
fi

# Build the example first
build_target

if [ ! -f "$BINARY" ]; then
    echo "Error: Binary not found at $BINARY"
    exit 1
fi

echo
echo "Starting samply (will open browser UI)..."
echo

samply record "$BINARY" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
