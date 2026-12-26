# The GPU kernels without a GPU

`gpu/src` compiled for the CPU: the same kernels, gates, judges and case runner, on stand-ins for the parts of cuda-oxide they use. It needs neither a card, CUDA nor cuda-oxide, and builds with the stable toolchain.

```bash
cd gpu/host
cargo run --release --features simd                 # every gate and the judges
cargo run --release --features simd -- limiter3d    # some gates (gpu/README.md lists them)
cargo run --release --features simd -- case ../../cases/tidal_channel/case.toml
cargo test --release -p cuda-host                   # the stand-in's own tests
```

| Crate | In place of | What it does |
|---|---|---|
| `cuda-macros` | cuda-oxide's attributes | `#[cuda_module]` gives each kernel the method that launches it |
| `cuda-core` | the driver | device memory is the host's; a stream's work is done when the call returns |
| `cuda-device` | the card | a launch runs its warps on rayon's threads, a warp its 32 lanes in turns, each on its own stack, so that they meet at a ballot or a shuffle |

## What it shows

- **The kernels' arithmetic and indexing.** A gate that is judged bit for bit against the CPU on a card (`--no-fmad`) is judged so here, its mutants too.
- **What a card passes over in silence.** An index outside a slice (`get_unchecked_mut`'s too), an integer overflow, two threads at one value of a `DisjointSlice`, a warp whose lanes stand at different exchanges, or a read of a lane that has returned stops the run and names the kernel and the thread.

## What it does not

- Whether cuda-oxide compiles a kernel, or compiles it right. `cargo oxide build` in `gpu/` shows the first without a card ([README](../README.md#without-a-card)).
- Multiply–add contraction, which the build that runs has.
- Speed. The gates' timing cases are skipped (`Gpu::is_a_card`).
- Two threads that write one value through a pointer (`as_mut_ptr`, a `*mut` argument).
- A card's order of memory: here an atomic's effect is seen by all at once.

A call of cuda-oxide's that the kernels or the host code come to use and the stand-in lacks fails to compile: add it here with a test in `cuda-host/tests/launch.rs` if it exchanges values between threads.
