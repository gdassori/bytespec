//! Fixed-width B3 control loop for the synchronous Intel target.c ABI.
//! Compile with rustc --edition=2021 --test b3.rs for CPU-only controls.
pub mod gather;
pub mod gguf;
pub mod model;
pub mod engine;
pub mod arena;
mod vectors;
pub mod draft;
pub mod tiers;
pub mod prism;
pub mod projection;
pub mod target;
mod schedule;
pub mod overlap;
use std::{ffi::c_void, ptr, time::Instant};

pub const SEED: u32 = 248044;
const VOCAB: u32 = 248320;
const COUNT: usize = 64;
type Hidden = [f32; 8192];
type Frame = [u8; 3456];
type Row = [u8; 1280];

extern "C" {
    fn bs_step(e: *mut c_void, batch: u32, draft: u32, raw: *const u8,
               ids: *mut u32, hidden: *mut f32) -> u64;
    fn bs_verify4(e: *mut c_void, batch: u32, drafts: *const u32, raw: *const u8,
                  ids: *mut u32, hidden: *mut f32, accepted: *mut u32) -> u64;
    fn bs_mtp_step(e: *mut c_void, pos: u32, prime: u32, raw: *const u8,
                   hc: *const f32, id: *mut u32, out: *mut f32) -> u64;
}

pub trait Gather {
    type Error;
    fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), Self::Error>;
    fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), Self::Error>;
}

#[derive(Debug, PartialEq)]
pub enum Error<E> {
    Gather(E),
    InvalidToken,
    InvalidPrefix,
}

#[derive(Default, Clone, Copy)]
pub struct Step {
    pub cursor: usize,
    pub batch: usize,
    pub proposals: [u32; 2],
    pub winners: [u32; 3],
    pub committed: usize,
    pub predict_ns: [u64; 2],
    pub prime_ns: [u64; 2],
    pub verify_ns: u64,
    pub wall_ns: u128,
    pub draft_wall_ns: u64,
    pub gather_ns: u64,
    pub prime_wall_ns: u64,
}

pub struct Trial {
    pub first: u32,
    pub tokens: [u32; COUNT],
    pub steps: Vec<Step>,
    pub elapsed_ns: u128,
    pub warm_ns: u128,
    pub start_ns: u64,
}

/// Run one TG64 trial. Reset both engines before retrying any error.
///
/// # Safety
/// Supply exclusive, live, freshly reset target.c engines for fixed B3 and
/// ordinary MTP, with their matching writable shared ingress allocations.
/// Gather must not access either engine or retain pointers to these buffers.
pub unsafe fn decode<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G,
) -> Result<Trial, Error<G::Error>> {
    decode_inner(target,draft,frames,row,gather,None)
}

unsafe fn decode_inner<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, mut states: Option<&mut Vec<Hidden>>,
) -> Result<Trial, Error<G::Error>> {
    let mut history: [Hidden; 3] = [[0.; 8192]; 3];
    let mut tentative: [Hidden; 2] = [[0.; 8192]; 2];
    let mut steps = Vec::with_capacity(COUNT);
    let mut tokens = [0; COUNT];
    let mut first = u32::MAX;
    let warm = Instant::now();
    let mut inputs = [SEED; COUNT + 1];
    gather.frame(&inputs[..1], &mut frames[0]).map_err(Error::Gather)?;
    bs_step(target, 1, u32::MAX, frames.as_ptr().cast(), &mut first, history.as_mut_ptr().cast());
    let warm_ns = warm.elapsed().as_nanos();
    if first >= VOCAB {
        return Err(Error::InvalidToken);
    }
    if let Some(buf) = states.as_mut() { buf.push(history[0]); }
    let (mut pos, mut token, mut last) = (0, first, 0);
    let start_ns = monotonic_ns();
    while pos < COUNT {
        let before = monotonic_ns();
        let batch = if COUNT - pos >= 3 { 3 } else { 1 };
        let mut step = Step { cursor: pos, batch, ..Step::default() };
        let mut candidate = token;
        let mut hc = history[last].as_ptr();
        for (j, output) in tentative.iter_mut().take(batch - 1).enumerate() {
            gather.row(candidate, row).map_err(Error::Gather)?;
            candidate = u32::MAX;
            step.predict_ns[j] = bs_mtp_step(draft, (pos + j) as u32, 0, row.as_ptr(),
                                            hc, &mut candidate, output.as_mut_ptr());
            if candidate >= VOCAB {
                return Err(Error::InvalidToken);
            }
            step.proposals[j] = candidate;
            hc = output.as_ptr();
        }
        let after_draft = monotonic_ns();
        step.draft_wall_ns = after_draft - before;
        // Overwrite rejected inputs at the committed cursor. Each frame sees
        // its causal prefix, including the seed and its own input token.
        inputs[pos + 1] = token;
        inputs[pos + 2..pos + 1 + batch].copy_from_slice(&step.proposals[..batch - 1]);
        for (j, frame) in frames.iter_mut().take(batch).enumerate() {
            gather.frame(&inputs[..pos + 2 + j], frame).map_err(Error::Gather)?;
        }
        step.gather_ns = monotonic_ns() - after_draft;
        let proposals = if batch == 1 { ptr::null() } else { step.proposals.as_ptr() };
        let mut n = 0;
        step.verify_ns = bs_verify4(target, batch as u32, proposals, frames.as_ptr().cast(),
                                    step.winners.as_mut_ptr(), history.as_mut_ptr().cast(), &mut n);
        if step.winners[..batch].iter().any(|&id| id >= VOCAB) {
            return Err(Error::InvalidToken);
        }
        let mut expected = 1;
        while expected < batch && step.proposals[expected - 1] == step.winners[expected - 1] {
            expected += 1;
        }
        if n as usize != expected {
            return Err(Error::InvalidPrefix);
        }
        step.committed = expected;
        tokens[pos..pos + expected].copy_from_slice(&step.winners[..expected]);
        // Repair accepted successors with verified predecessor states only.
        let before_prime = monotonic_ns();
        for j in 1..expected {
            gather.row(step.winners[j - 1], row).map_err(Error::Gather)?;
            step.prime_ns[j - 1] = bs_mtp_step(draft, (pos + j) as u32, 1, row.as_ptr(),
                                               history[j - 1].as_ptr(), ptr::null_mut(), ptr::null_mut());
        }
        step.prime_wall_ns = monotonic_ns() - before_prime;
        if let Some(buf) = states.as_mut() { buf.extend_from_slice(&history[..expected]); }
        last = expected - 1;
        token = step.winners[last];
        pos += expected;
        step.wall_ns = (monotonic_ns() - before) as u128;
        steps.push(step);
    }
    Ok(Trial { first, tokens, steps, warm_ns, start_ns, elapsed_ns: (monotonic_ns() - start_ns) as u128 })
}

#[cfg(test)]
#[path = "b3_tests.rs"]
mod tests;

impl Trial {
    /// Compare the causal trace from an independent replay, excluding timings.
    /// This does not compare hidden states or the underlying KV cache.
    pub fn matches_replay(&self, replay: &Self) -> bool {
        self.first == replay.first && self.tokens == replay.tokens
            && self.steps.len() == replay.steps.len()
            && self.steps.iter().zip(&replay.steps).all(|(a, b)| {
                a.cursor == b.cursor && a.batch == b.batch && a.committed == b.committed
                    && a.proposals == b.proposals && a.winners == b.winners
            })
    }

    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.elapsed_ns != 0).then(|| COUNT as f64 * 1e9 / self.elapsed_ns as f64)
    }
}

fn monotonic_ns() -> u64 {
    #[repr(C)]
    struct Timespec { seconds: i64, nanos: i64 }
    extern "C" { fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32; }
    let mut ts = Timespec { seconds: 0, nanos: 0 };
    // Linux x86_64 CLOCK_MONOTONIC shares the supervisor's time domain.
    assert_eq!(unsafe { clock_gettime(1, &mut ts) }, 0);
    ts.seconds as u64 * 1_000_000_000 + ts.nanos as u64
}
