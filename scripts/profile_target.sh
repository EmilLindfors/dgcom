# What the profiling scripts (flamegraph.sh, perf-stat.sh, samply.sh) run; sourced by them.
#
# The first argument is a case file, which `dgcom run` runs, or the name of an example;
# the rest go to it as they are. CARGO_FLAGS holds the build's flags, e.g.
# CARGO_FLAGS="--no-default-features --features parallel,simd" where netCDF is missing.
#
# Sets TARGET (cargo's --bin or --example), NAME, BINARY and RUN_ARGS.

if [ $# -eq 0 ]; then
    set -- cases/tidal_channel/case.toml
fi
case "$1" in
*.toml)
    TARGET=(--bin dgcom)
    NAME="$(basename "$(dirname "$1")")_$(basename "$1" .toml)"
    BINARY="${CARGO_TARGET_DIR:-target}/profiling/dgcom"
    RUN_ARGS=(run "$@")
    ;;
*)
    TARGET=(--example "$1")
    NAME="$1"
    BINARY="${CARGO_TARGET_DIR:-target}/profiling/examples/$1"
    shift
    RUN_ARGS=("$@")
    ;;
esac
read -ra BUILD_FLAGS <<<"${CARGO_FLAGS:-}"

build_target() {
    echo "Building..."
    cargo build --profile profiling "${TARGET[@]}" ${BUILD_FLAGS[@]+"${BUILD_FLAGS[@]}"}
}
