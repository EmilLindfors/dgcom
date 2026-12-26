//! The stand-in launches kernels as a card does, and stops where a card
//! would go on with a wrong value.

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
    use cuda_device::{DisjointSlice, device, kernel, thread, warp};

    #[device]
    fn sum(x: &[f64]) -> f64 {
        let mut sum = 0.0;
        #[unroll]
        for &x in x {
            sum += x;
        }
        sum
    }

    /// `out[i] = a x[i] + Σ x`
    #[kernel]
    pub fn scaled(a: f64, x: &[f64], mut out: DisjointSlice<f64>) {
        let i = thread::index_1d();
        if let Some(out) = out.get_mut(i) {
            *out = a * x[i.get()] + sum(x);
        }
    }

    /// The threads whose value is over `limit`, listed in `list`: a warp
    /// reserves its places at once.
    #[kernel]
    pub fn listed(limit: u32, values: &[u32], count: *mut u32, mut list: DisjointSlice<u32>) {
        let i = thread::index_1d().get();
        // A lane past the end votes no, as it has to reach the exchanges
        let takes = i < values.len() && values[i] > limit;
        let mask = warp::ballot(takes);
        let mut base = 0;
        if mask != 0 && warp::lane_id() == mask.trailing_zeros() {
            // SAFETY: only atomics touch the count
            let count = unsafe { DeviceAtomicU32::from_ptr(count) };
            base = count.fetch_add(mask.count_ones(), AtomicOrdering::Relaxed);
        }
        let base = warp::shuffle(base, mask.trailing_zeros() & 31);
        if takes {
            let place = base + (mask & warp::lanemask_lt()).count_ones();
            // SAFETY: a place of its own
            unsafe { *list.get_unchecked_mut(place as usize) = i as u32 };
        }
    }

    /// Lane `from`'s number to each lane; lanes from `end` on return first.
    #[kernel]
    pub fn lane_to_all(from: u32, end: u32, mut out: DisjointSlice<f64>) {
        let lane = warp::lane_id();
        if lane >= end {
            return;
        }
        let value = warp::shuffle_f64_sync(u32::MAX, f64::from(lane), from);
        // SAFETY: each thread its own
        unsafe { *out.get_unchecked_mut(thread::index_1d().get()) = value };
    }

    /// Each pair of threads at one value.
    #[kernel]
    pub fn shared_by_two(mut out: DisjointSlice<u32>) {
        let i = thread::index_1d().get();
        // SAFETY: none: two threads write it
        unsafe { *out.get_unchecked_mut(i / 2) += 1 };
    }

    /// Half the lanes at one exchange, half at another.
    #[kernel]
    pub fn parted(mut out: DisjointSlice<u32>) {
        let lane = warp::lane_id();
        let mask = if lane.is_multiple_of(2) {
            warp::ballot(true)
        } else {
            warp::ballot(false)
        };
        // SAFETY: each thread its own
        unsafe { *out.get_unchecked_mut(thread::index_1d().get()) = mask };
    }
}

const BLOCK: LaunchConfig = LaunchConfig {
    grid_dim: (1, 1, 1),
    block_dim: (64, 1, 1),
    shared_mem_bytes: 0,
};

#[test]
fn a_kernel_runs_once_for_each_value() {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    let x: Vec<f64> = (0..1000).map(f64::from).collect();
    let on_device = DeviceBuffer::from_host(&st, &x).unwrap();
    let mut out = DeviceBuffer::zeroed(&st, x.len()).unwrap();
    // SAFETY: each thread writes its own value
    unsafe {
        m.scaled(
            &st,
            LaunchConfig::for_num_elems(x.len() as u32),
            2.0,
            &on_device,
            &mut out,
        )
    }
    .unwrap();
    let expected: Vec<f64> = x.iter().map(|x| 2.0 * x + 499_500.0).collect();
    assert_eq!(out.to_host_vec(&st).unwrap(), expected);
}

#[test]
fn warps_reserve_places_with_a_ballot_and_a_shuffle() {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    // None in the second warp; 1000 is no multiple of a warp
    let values: Vec<u32> = (0..1000u32)
        .map(|i| if i / 32 == 1 { 0 } else { i * 7919 % 100 })
        .collect();
    let on_device = DeviceBuffer::from_host(&st, &values).unwrap();
    let count = DeviceBuffer::<u32>::zeroed(&st, 1).unwrap();
    let mut list = DeviceBuffer::zeroed(&st, values.len()).unwrap();
    // SAFETY: the list has a place for every value
    unsafe {
        m.listed(
            &st,
            LaunchConfig::for_num_elems(values.len() as u32),
            40,
            &on_device,
            count.cu_deviceptr() as *mut u32,
            &mut list,
        )
    }
    .unwrap();
    let n = count.to_host_vec(&st).unwrap()[0] as usize;
    let list = list.to_host_vec(&st).unwrap();
    let mut found = list[..n].to_vec();
    // A warp's own are in order
    for warp in found.chunk_by(|a, b| a / 32 == b / 32) {
        assert!(warp.is_sorted());
    }
    found.sort_unstable();
    let expected: Vec<u32> = (0..1000).filter(|&i| values[i as usize] > 40).collect();
    assert_eq!(found, expected);
    assert!(list[n..].iter().all(|&i| i == 0));
}

/// `lane_to_all` over two warps.
fn lane_to_all(from: u32, end: u32) -> Vec<f64> {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    let mut out = DeviceBuffer::zeroed(&st, 64).unwrap();
    // SAFETY: each thread writes its own value
    unsafe { m.lane_to_all(&st, BLOCK, from, end, &mut out) }.unwrap();
    out.to_host_vec(&st).unwrap()
}

#[test]
fn lanes_that_returned_are_not_waited_for() {
    let values = lane_to_all(5, 20);
    for (thread, &value) in values.iter().enumerate() {
        assert_eq!(value, if thread % 32 < 20 { 5.0 } else { 0.0 });
    }
}

#[test]
#[should_panic(expected = "no lane 25")]
fn a_lane_that_returned_has_no_value() {
    lane_to_all(25, 20);
}

#[test]
#[should_panic(expected = "lanes at")]
fn lanes_at_different_exchanges_never_meet() {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    let mut out = DeviceBuffer::zeroed(&st, 64).unwrap();
    // SAFETY: each thread writes its own value
    let _ = unsafe { m.parted(&st, BLOCK, &mut out) };
}

#[test]
#[should_panic(expected = "of a slice of 40")]
fn an_index_past_the_end_stops_the_launch() {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    let mut out = DeviceBuffer::zeroed(&st, 40).unwrap();
    // SAFETY: none: the last 24 threads have no value
    let _ = unsafe { m.lane_to_all(&st, BLOCK, 0, 32, &mut out) };
}

#[test]
#[should_panic(expected = "both take value")]
fn two_threads_at_one_value_stop_the_launch() {
    let ctx = CudaContext::new(0).unwrap();
    let (st, m) = (ctx.default_stream(), kernels::load(&ctx).unwrap());
    let mut out = DeviceBuffer::zeroed(&st, 32).unwrap();
    // SAFETY: none: the kernel breaks its promise
    let _ = unsafe { m.shared_by_two(&st, BLOCK, &mut out) };
}
