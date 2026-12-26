//! What `gpu/src` uses of cuda-oxide's `cuda-device`, on the CPU: a launch
//! runs its warps on rayon's threads ([`launch`]), a warp its 32 lanes in
//! turns, each on a stack of its own, so that they meet where they exchange
//! values ([`warp`]).
//!
//! It is stricter than a card, which goes on in silence:
//! - an index outside a slice panics, `get_unchecked_mut`'s too;
//! - so does a second thread at a value of a [`DisjointSlice`];
//! - and a warp whose lanes are not at the same exchange, or one that
//!   reads a lane that has returned.
//!
//! Not seen: two threads that write one value through a pointer
//! (`as_mut_ptr`).

pub use cuda_macros::{device, kernel};

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU32, Ordering};

use thread::ThreadIndex;

/// Lanes of a warp.
const LANES: usize = 32;

/// Values that a kernel's threads write, no value by two of them.
pub struct DisjointSlice<'a, T> {
    ptr: *mut T,
    len: usize,
    /// The thread that has taken each value, plus one; zero: none yet
    takers: &'a [AtomicU32],
    values: PhantomData<&'a mut [T]>,
}

impl<T> DisjointSlice<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// This thread's value, if there is one.
    #[track_caller]
    pub fn get_mut(&mut self, index: ThreadIndex) -> Option<&mut T> {
        if index.get() >= self.len {
            return None;
        }
        self.take(index.get());
        // SAFETY: within the slice, and this thread's alone
        Some(unsafe { &mut *self.ptr.add(index.get()) })
    }

    /// Notes that the running thread has value `i`.
    #[track_caller]
    fn take(&self, i: usize) {
        let thread = launch::running().thread;
        let before = self.takers[i].swap(thread as u32 + 1, Ordering::Relaxed);
        assert!(
            before == 0 || before == thread as u32 + 1,
            "threads {} and {thread} both take value {i}",
            before - 1
        );
    }

    /// Value `i`.
    ///
    /// # Safety
    /// No other thread of the launch reads or writes it.
    #[track_caller]
    pub unsafe fn get_unchecked_mut(&mut self, i: usize) -> &mut T {
        assert!(i < self.len, "value {i} of a slice of {}", self.len);
        self.take(i);
        // SAFETY: within the slice, and this thread's alone
        unsafe { &mut *self.ptr.add(i) }
    }
}

/// A slice the threads of a launch share: each gets a [`DisjointSlice`] of
/// all of it.
pub struct Shared<'a, T> {
    ptr: *mut T,
    len: usize,
    takers: Vec<AtomicU32>,
    values: PhantomData<&'a mut [T]>,
}

// SAFETY: the threads write through it, each its own values
unsafe impl<T: Send> Sync for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn new(values: &'a mut [T]) -> Self {
        Self {
            ptr: values.as_mut_ptr(),
            len: values.len(),
            takers: (0..values.len()).map(|_| AtomicU32::new(0)).collect(),
            values: PhantomData,
        }
    }

    pub fn disjoint(&self) -> DisjointSlice<'_, T> {
        DisjointSlice {
            ptr: self.ptr,
            len: self.len,
            takers: &self.takers,
            values: PhantomData,
        }
    }
}

/// A pointer the threads of a launch share.
pub struct SharedPointer<P>(pub P);

// SAFETY: a kernel's launch is unsafe for what its threads do with it
unsafe impl<P> Sync for SharedPointer<P> {}

impl<P: Copy> SharedPointer<P> {
    pub fn get(&self) -> P {
        self.0
    }
}

pub mod thread {
    //! Which thread of the launch runs.

    use super::launch;

    /// The place of a thread in its launch.
    #[derive(Clone, Copy)]
    pub struct ThreadIndex(usize);

    impl ThreadIndex {
        pub fn get(&self) -> usize {
            self.0
        }
    }

    /// The running thread's.
    pub fn index_1d() -> ThreadIndex {
        ThreadIndex(launch::running().thread)
    }
}

pub mod warp {
    //! Exchanges between the lanes of a warp: each waits there until all
    //! that still run have come.

    use super::launch::{self, Exchange};

    /// The running thread's lane.
    pub fn lane_id() -> u32 {
        launch::running().lane
    }

    /// The bits of the lanes before the running thread's.
    pub fn lanemask_lt() -> u32 {
        (1 << lane_id()) - 1
    }

    /// The lanes whose `vote` is true.
    #[track_caller]
    pub fn ballot(vote: bool) -> u32 {
        launch::exchange(Exchange::Ballot(vote)) as u32
    }

    /// Lane `from`'s `value`.
    #[track_caller]
    pub fn shuffle(value: u32, from: u32) -> u32 {
        launch::exchange(Exchange::Shuffle(value.into(), from)) as u32
    }

    /// Lane `from`'s `value`, among all the lanes (`mask`).
    #[track_caller]
    pub fn shuffle_f64_sync(mask: u32, value: f64, from: u32) -> f64 {
        assert_eq!(mask, u32::MAX, "only exchanges of the whole warp");
        f64::from_bits(launch::exchange(Exchange::Shuffle(value.to_bits(), from)))
    }
}

pub mod atomic {
    //! Atomics on device memory.

    use std::sync::atomic::{AtomicU32, Ordering};

    pub enum AtomicOrdering {
        Relaxed,
    }

    pub struct DeviceAtomicU32(AtomicU32);

    impl DeviceAtomicU32 {
        /// # Safety
        /// `ptr` points to a `u32` that nothing but atomics touches meanwhile.
        pub unsafe fn from_ptr<'a>(ptr: *mut u32) -> &'a Self {
            assert!(!ptr.is_null() && ptr.is_aligned(), "an atomic at {ptr:?}");
            // SAFETY: the caller's promise; the same layout
            unsafe { &*ptr.cast::<Self>() }
        }

        pub fn fetch_add(&self, value: u32, _: AtomicOrdering) -> u32 {
            self.0.fetch_add(value, Ordering::Relaxed)
        }

        pub fn fetch_or(&self, value: u32, _: AtomicOrdering) -> u32 {
            self.0.fetch_or(value, Ordering::Relaxed)
        }
    }
}

pub mod launch {
    //! Runs a kernel's threads.

    use std::cell::{Cell, RefCell};
    use std::panic::Location;

    use corosensei::stack::DefaultStack;
    use corosensei::{Coroutine, CoroutineResult, Yielder};
    use rayon::prelude::*;

    use super::LANES;

    /// A lane's stack (B): address space, of which the system gives what a
    /// kernel touches.
    const STACK: usize = 1 << 20;

    /// What a lane gives the others, and waits for.
    #[derive(Clone, Copy)]
    pub(crate) enum Exchange {
        Ballot(bool),
        /// A value's bits, and the lane whose value it takes
        Shuffle(u64, u32),
    }

    /// An exchange and its place in the source.
    type Visit = (Exchange, &'static Location<'static>);

    /// The thread that runs.
    #[derive(Clone, Copy)]
    pub(crate) struct Running {
        pub thread: usize,
        pub lane: u32,
        yielder: *const Yielder<u64, Visit>,
    }

    thread_local! {
        static RUNNING: Cell<Option<Running>> = const { Cell::new(None) };
        /// Whether a panic of the running warp has been placed
        static REPORTED: Cell<bool> = const { Cell::new(false) };
        static STACKS: RefCell<Vec<DefaultStack>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn running() -> Running {
        RUNNING.get().expect("called outside a kernel")
    }

    /// Waits for the warp's other lanes, and takes what is due to this one.
    #[track_caller]
    pub(crate) fn exchange(exchange: Exchange) -> u64 {
        let place = Location::caller();
        // SAFETY: the running lane's own, alive while it runs
        unsafe { &*running().yielder }.suspend((exchange, place))
    }

    /// Says which thread of which kernel panicked.
    struct Named {
        kernel: &'static str,
        thread: usize,
    }

    impl Drop for Named {
        fn drop(&mut self) {
            if std::thread::panicking() && !REPORTED.replace(true) {
                eprintln!(
                    "  in thread {} of the kernel `{}`",
                    self.thread, self.kernel
                );
            }
        }
    }

    /// Runs `body` for each thread of a launch of `grid` blocks of `block`
    /// threads, and waits for them.
    pub fn run(
        kernel: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        body: &(dyn Fn() + Sync),
    ) {
        assert_eq!((grid.1, grid.2, block.1, block.2), (1, 1, 1, 1), "{kernel}");
        let block = block.0 as usize;
        assert!((1..=1024).contains(&block), "{kernel}: blocks of {block}");
        let warps = block.div_ceil(LANES);
        (0..grid.0 as usize * warps).into_par_iter().for_each(|w| {
            let (b, w) = (w / warps, w % warps);
            let first = w * LANES;
            run_warp(kernel, b * block + first, LANES.min(block - first), body);
        });
    }

    /// Runs the `lanes` threads from `first`.
    fn run_warp(kernel: &'static str, first: usize, lanes: usize, body: &(dyn Fn() + Sync)) {
        let stack = || DefaultStack::new(STACK).expect("a lane's stack");
        let mut stacks = STACKS.take();
        // A lane that has returned: `None`
        let mut warp: [Option<Coroutine<u64, Visit, (), DefaultStack>>; LANES] =
            std::array::from_fn(|lane| {
                (lane < lanes).then(|| {
                    let lane_body = move |yielder: &Yielder<u64, Visit>, _: u64| {
                        let thread = first + lane;
                        let _named = Named { kernel, thread };
                        RUNNING.set(Some(Running {
                            thread,
                            lane: lane as u32,
                            yielder,
                        }));
                        body();
                    };
                    // SAFETY: `body` outlives this function, which drops
                    // every coroutine before it returns
                    unsafe {
                        Coroutine::with_stack_unchecked(
                            stacks.pop().unwrap_or_else(stack),
                            lane_body,
                        )
                    }
                })
            });
        let mut due = [0; LANES];
        let mut places = [None; LANES];
        REPORTED.set(false);
        loop {
            let mut visits: [Option<Visit>; LANES] = [None; LANES];
            for (lane, slot) in warp.iter_mut().enumerate() {
                let Some(coroutine) = slot else { continue };
                RUNNING.set(places[lane]);
                match coroutine.resume(due[lane]) {
                    CoroutineResult::Yield(visit) => {
                        visits[lane] = Some(visit);
                        places[lane] = RUNNING.get();
                    }
                    CoroutineResult::Return(()) => {
                        stacks.extend(slot.take().map(Coroutine::into_stack));
                    }
                }
            }
            if visits.iter().all(Option::is_none) {
                break;
            }
            due = exchanged(kernel, first, &visits);
        }
        RUNNING.set(None);
        STACKS.set(stacks);
    }

    /// What each waiting lane is due.
    fn exchanged(kernel: &str, first: usize, visits: &[Option<Visit>; LANES]) -> [u64; LANES] {
        let mut waiting = visits.iter().flatten();
        let (_, place) = waiting.next().expect("a lane that waits");
        if let Some((_, other)) = waiting.find(|(_, p)| p != place) {
            panic!("{kernel}, warp of thread {first}: lanes at {place} and at {other}");
        }
        let votes = visits
            .iter()
            .enumerate()
            .filter(|(_, v)| matches!(v, Some((Exchange::Ballot(true), _))))
            .fold(0, |mask, (lane, _)| mask | 1 << lane);
        std::array::from_fn(|lane| match visits[lane] {
            None => 0,
            Some((Exchange::Ballot(_), _)) => votes,
            Some((Exchange::Shuffle(_, from), _)) => match visits.get(from as usize) {
                Some(Some((Exchange::Shuffle(bits, _), _))) => *bits,
                _ => panic!(
                    "{kernel}, thread {}: no lane {from} at {place}",
                    first + lane
                ),
            },
        })
    }
}
