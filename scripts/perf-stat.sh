#!/bin/bash
# Quick performance stats for a case or an example
#
# Runs it with perf stat to get CPU counters like:
# - Instructions, cycles, IPC
# - Cache hits/misses
# - Branch predictions
#
# Usage (a case file, or an example's name, then its own options; see profile_target.sh):
#   ./scripts/perf-stat.sh cases/tidal_channel/three_d.toml --set run.duration_hours=1.0
#   ./scripts/perf-stat.sh advection_1d
#   CARGO_FLAGS="--no-default-features --features parallel,simd" ./scripts/perf-stat.sh <case.toml>

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/profile_target.sh"

echo "========================================"
echo "  Performance Statistics"
echo "========================================"
echo "  Running:  $NAME ${RUN_ARGS[*]:-}"
echo "========================================"
echo

# Build the example first (don't include compile time in stats)
build_target

if [ ! -f "$BINARY" ]; then
    echo "Error: Binary not found at $BINARY"
    exit 1
fi

echo
echo "Running with perf stat..."
echo

perf stat -d "$BINARY" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}
