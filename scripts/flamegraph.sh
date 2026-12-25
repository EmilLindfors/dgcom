#!/bin/bash
# Flamegraph profiling script for a case or an example
#
# Prerequisites:
#   cargo install flamegraph
#   # On Linux, may need: sudo apt install linux-perf
#   # Or on Ubuntu: sudo apt install linux-tools-common linux-tools-$(uname -r)
#
# Usage (a case file, or an example's name, then its own options; see profile_target.sh):
#   ./scripts/flamegraph.sh cases/tidal_channel/three_d.toml --set run.duration_hours=1.0
#   ./scripts/flamegraph.sh advection_1d
#   CARGO_FLAGS="--no-default-features --features parallel,simd" ./scripts/flamegraph.sh <case.toml>
#
# Output:
#   output/flamegraph/<name>_<timestamp>.svg

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/profile_target.sh"

# Create output directory
OUTPUT_DIR="output/flamegraph"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="$OUTPUT_DIR/${NAME}_${TIMESTAMP}.svg"

echo "========================================"
echo "  Flamegraph Profiling"
echo "========================================"
echo "  Running:  $NAME ${RUN_ARGS[*]:-}"
echo "  Output:   $OUTPUT_FILE"
echo "========================================"
echo

# Check if flamegraph is installed
if ! command -v cargo-flamegraph &> /dev/null && ! cargo flamegraph --help &> /dev/null 2>&1; then
    echo "Error: flamegraph not found. Install with:"
    echo "  cargo install flamegraph"
    echo
    echo "On Linux, you also need perf:"
    echo "  sudo apt install linux-perf"
    echo "  # or: sudo apt install linux-tools-common linux-tools-\$(uname -r)"
    exit 1
fi

# Check perf permissions on Linux
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    PERF_PARANOID=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "2")
    if [ "$PERF_PARANOID" -gt 1 ]; then
        echo "Warning: perf_event_paranoid is $PERF_PARANOID (restricts profiling)"
        echo "For user-level profiling, run:"
        echo "  sudo sysctl kernel.perf_event_paranoid=1"
        echo
        echo "Attempting to continue (may require sudo)..."
        echo
    fi
fi

# Run flamegraph with the profiling profile
echo "Starting profiling..."

# Find perf binary (WSL2 workaround)
PERF_PATH=""
if [ -x "/usr/lib/linux-tools/6.8.0-90-generic/perf" ]; then
    PERF_PATH="/usr/lib/linux-tools/6.8.0-90-generic"
elif [ -d "/usr/lib/linux-tools" ]; then
    PERF_PATH=$(ls -d /usr/lib/linux-tools/*/  2>/dev/null | head -1)
fi

if [ -n "$PERF_PATH" ]; then
    echo "  Using perf from: $PERF_PATH"
    export PATH="$PERF_PATH:$PATH"
fi

cargo flamegraph \
    --profile profiling \
    "${TARGET[@]}" \
    ${BUILD_FLAGS[@]+"${BUILD_FLAGS[@]}"} \
    -o "$OUTPUT_FILE" \
    -- ${RUN_ARGS[@]+"${RUN_ARGS[@]}"}

echo
echo "========================================"
echo "  Profiling complete!"
echo "========================================"
echo "  Output: $OUTPUT_FILE"
echo
echo "View the flamegraph:"
echo "  firefox $OUTPUT_FILE"
echo "  # or: open $OUTPUT_FILE  (macOS)"
echo "  # or: xdg-open $OUTPUT_FILE  (Linux)"
