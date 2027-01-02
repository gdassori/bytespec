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
pub const VOCAB: u32 = 248320;
const COUNT: usize = 64;
/// Context positions of TG64: the seed and 64 decoded tokens.
pub const SLOTS: u32 = 65;
/// Attention scores at most this many positions (BS_CONTEXT in ops.cl).
pub const MAX_CONTEXT: u32 = 2048;
/// Positions of a wide prompt window (WINDOW in target.c).
pub const WINDOW: usize = if cfg!(verify8) { 8 } else { 16 };
/// Positions of a prompt group in layer-major order (GROUP in target.c).
pub const GROUP: usize = 128;
pub(crate) const ROLLBACK: u32 = if cfg!(verify8) { 8 } else { 4 };
type Hidden = [f32; 8192];
type Frame = [u8; 3456];
type Row = [u8; 1280];

extern "C" {
    fn bs_step(e: *mut c_void, batch: u32, draft: u32, raw: *const u8,
               ids: *mut u32, hidden: *mut f32) -> u64;
    fn bs_verify4(e: *mut c_void, batch: u32, drafts: *const u32, raw: *const u8,
                  ids: *mut u32, hidden: *mut f32, accepted: *mut u32) -> u64;
    fn bs_prefill(e: *mut c_void, batch: u32, raw: *const u8, ids: *mut u32, hidden: *mut f32) -> u64;
    fn bs_prefill_wide(e: *mut c_void, raw: *const u8, hidden: *mut f32) -> u64;
    fn bs_prefill_group(e: *mut c_void, raw: *const u8, hidden: *mut f32) -> u64;
    fn bs_mtp_step(e: *mut c_void, pos: u32, prime: u32, raw: *const u8,
                   hc: *const f32, id: *mut u32, out: *mut f32) -> u64;
    fn bs_mtp_prime_rows(e: *mut c_void, pos: u32, rows: *const u8, hc: *const f32) -> u64;
}

pub trait Gather {
    type Error;
    fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), Self::Error>;
    fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), Self::Error>;

    /// Stage a proposal input before its full causal frame is known.
    /// The default keeps the ordinary row read and full-frame gather.
    fn stage_row<'a>(&mut self, token: u32, _frame: &'a mut Frame, scratch: &'a mut Row)
        -> Result<&'a Row, Self::Error>
    {
        self.row(token, scratch)?;
        Ok(scratch)
    }

    /// Complete a frame staged for the same final token in this block.
    /// Implementations may reuse its row but must gather the causal tail.
    fn finish_staged_frame(&mut self, history: &[u32], dst: &mut Frame)
        -> Result<(), Self::Error>
    {
        self.frame(history, dst)
    }

    /// Return the row of an accepted input from its already gathered frame.
    /// The caller guarantees that `frame` was gathered for `token` in the
    /// current block and that the verifier accepted that input. Gatherers
    /// without an embedded token row retain the ordinary positional read.
    fn verified_row<'a>(&mut self, token: u32, _frame: &'a Frame, scratch: &'a mut Row)
        -> Result<&'a Row, Self::Error>
    {
        self.row(token, scratch)?;
        Ok(scratch)
    }
}

#[derive(Debug, PartialEq)]
pub enum Error<E> {
    Gather(E),
    InvalidToken,
    InvalidPrefix,
    InvalidPrompt,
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
    /// Wall time from the last frame gather to the first prime: the
    /// verification call with `verify_ns` inside, and the checks after it.
    pub verify_wall_ns: u64,
    /// Queue time of the prime of a copied or single block, inside
    /// `draft_wall_ns`.
    pub row_ns: u64,
    /// The proposals were copied from the context, not drafted.
    pub copied: bool,
}

pub struct Trial {
    pub first: u32,
    pub tokens: [u32; COUNT],
    pub steps: Vec<Step>,
    pub elapsed_ns: u128,
    pub warm_ns: u128,
    pub start_ns: u64,
}

/// A prompted run. `first` follows the last prompt token and `tokens` holds
/// the `count` tokens decoded after it. `warm_ns` covers the whole prefill,
/// up to the last draft row. `first_token_ns` ends earlier, when the host
/// knows `first`: the states of a final full window prime the draft after it.
pub struct Run {
    pub first: u32,
    pub tokens: Vec<u32>,
    pub steps: Vec<Step>,
    pub elapsed_ns: u128,
    pub warm_ns: u128,
    pub start_ns: u64,
    pub first_token_ns: u128,
    /// Queue time of the target lists that consumed the prompt.
    pub prefill_queue_ns: u64,
    /// Wall time of the row gathers and draft lists before the first token.
    pub draft_ns: u64,
    /// The same work after the first token, outside `first_token_ns`.
    pub late_draft_ns: u64,
    /// Set by the session: resetting both engines before the prefill.
    pub reset_ns: u128,
}

/// Prefill `prompt`, then decode `count` tokens. The engines must hold at
/// least `prompt.len() + count` context positions. With `headless`, full
/// windows before the last prompt token skip the output head.
///
/// # Safety
/// As for `decode`, with both engines recorded for that context capacity.
/// `headless` needs a headless list of the selected target list.
#[allow(clippy::too_many_arguments)]
pub unsafe fn generate<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, prompt: &[u32], count: usize,
    headless: bool,
) -> Result<Run, Error<G::Error>> {
    run_inner(target,draft,frames,row,gather,prompt,count,headless,None,None,0,false,false,false)
}

/// The two tokens that followed the latest earlier occurrence of the last
/// `order` tokens of `history`, if both are known. An `order` of zero, a
/// history without such an occurrence and a successor outside the
/// vocabulary all give nothing.
pub fn copied(history: &[u32], order: usize) -> Option<[u32; 2]> {
    let n = history.len();
    if order == 0 || order > n.saturating_sub(2) { return None; }
    let suffix = &history[n - order..];
    let end = (order..=n - 2).rev().find(|&end| history[end - order..end] == *suffix)?;
    let found = [history[end], history[end + 1]];
    found.iter().all(|&id| id < VOCAB).then_some(found)
}

/// As `generate`, but a block whose last `order` context tokens occurred
/// before proposes the two tokens that followed them, without the draft.
/// The target verifies them like any proposal, so the output is the same.
/// The draft still receives the row of that block's first position. Zero
/// turns copying off.
///
/// # Safety
/// As for `generate`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn generate_copying<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, prompt: &[u32], count: usize,
    headless: bool, order: usize,
) -> Result<Run, Error<G::Error>> {
    run_inner(target,draft,frames,row,gather,prompt,count,headless,None,None,order,false,false,false)
}

/// As `generate_copying` with headless windows, but the wide list reads the
/// prompt in windows of `WINDOW` positions while at least one more position
/// follows. The rest of the prompt and its last window stay on the B3 lists,
/// so the first token and everything after it are unchanged. With `rows`,
/// the draft rows of a wide window are primed by one submission, which
/// leaves the same rows as one submission each.
///
/// # Safety
/// As for `generate`. The target needs its wide list and a headless list,
/// and with `rows` the draft needs its rows list.
#[allow(clippy::too_many_arguments)]
pub unsafe fn generate_wide<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, prompt: &[u32], count: usize, order: usize, rows: bool,
) -> Result<Run, Error<G::Error>> {
    run_inner(target,draft,frames,row,gather,prompt,count,true,None,None,order,true,rows,false)
}

/// As `generate_wide`, but in layer-major order (GUI-248): while a group of
/// `GROUP` positions and one more position follow, the group list reads
/// them, every layer once for all of them. The rest of the prompt goes
/// through the wide windows and the B3 lists as before. With `rows`, the
/// draft rows of a group are primed in its windows of `WINDOW` positions.
///
/// # Safety
/// As for `generate_wide`. The target also needs its group list.
#[allow(clippy::too_many_arguments)]
pub unsafe fn generate_layers<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, prompt: &[u32], count: usize, order: usize, rows: bool,
) -> Result<Run, Error<G::Error>> {
    run_inner(target,draft,frames,row,gather,prompt,count,true,None,None,order,true,rows,true)
}

/// Where a conversation stands: how many context positions both engines hold,
/// and the verified state of the last one. The default is an empty context.
#[derive(Default)]
pub struct Past {
    pub read: usize,
    state: Vec<f32>,
}

/// As `generate`, but keep what the engines have already read. `history` is the
/// whole conversation: every earlier prompt and reply, then the new tokens.
/// The last token of a reply was never an input, so it is read here. `order`
/// , `wide` and `rows` are those of `generate_copying` and `generate_wide`.
///
/// # Safety
/// As for `generate` and, with `wide`, `generate_wide`. Unless `past` is the default, the engines must be as the
/// call that filled it left them, and `history` must start with its tokens.
#[allow(clippy::too_many_arguments)]
pub unsafe fn resume<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, history: &[u32], count: usize,
    headless: bool, past: &mut Past, order: usize, wide: bool, rows: bool,
) -> Result<Run, Error<G::Error>> {
    run_inner(target,draft,frames,row,gather,history,count,headless,None,Some(past),order,wide,rows,false)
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
    row: &mut Row, gather: &mut G, states: Option<&mut Vec<Hidden>>,
) -> Result<Trial, Error<G::Error>> {
    let Run { first, tokens, steps, elapsed_ns, warm_ns, start_ns, .. } =
        run_inner(target,draft,frames,row,gather,&[SEED],COUNT,false,states,None,0,false,false,false)?;
    Ok(Trial { first, tokens: tokens.try_into().unwrap(), steps, elapsed_ns, warm_ns, start_ns })
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_inner<G: Gather>(
    target: *mut c_void, draft: *mut c_void, frames: &mut [Frame; 3],
    row: &mut Row, gather: &mut G, prompt: &[u32], count: usize,
    headless: bool, mut states: Option<&mut Vec<Hidden>>, past: Option<&mut Past>, order: usize,
    wide: bool, rows: bool, layers: bool,
) -> Result<Run, Error<G::Error>> {
    // The last prompt token sits at context position `base`.
    let base = prompt.len().checked_sub(1).ok_or(Error::InvalidPrompt)?;
    let read = past.as_ref().map_or(0, |p| p.read);
    if read > base || ((rows || layers) && !wide) { return Err(Error::InvalidPrompt); }
    let widest = if layers { GROUP } else { WINDOW };
    let mut batch: Vec<Row> = vec![[0; 1280]; if rows { WINDOW } else { 0 }];
    // A wide window returns WINDOW states and reads frames of the host.
    let mut history: Vec<Hidden> = vec![[0.; 8192]; if wide { widest } else { 3 }];
    let mut window: Vec<Frame> = vec![[0; 3456]; if wide { widest } else { 0 }];
    let mut tentative: [Hidden; 2] = [[0.; 8192]; 2];
    let mut steps = Vec::with_capacity(count);
    let mut tokens = vec![0; count];
    let mut first = u32::MAX;
    let warm = Instant::now();
    let mut inputs = vec![SEED; prompt.len() + count];
    inputs[..=base].copy_from_slice(prompt);
    let mut prefill_queue_ns = 0;
    if let Some(past) = past.as_ref().filter(|p| p.read > 0) {
        history[0].copy_from_slice(&past.state);
    } else {
        gather.frame(&inputs[..1], &mut frames[0]).map_err(Error::Gather)?;
        prefill_queue_ns =
            bs_step(target, 1, u32::MAX, frames.as_ptr().cast(), &mut first, history.as_mut_ptr().cast());
    }
    let (mut draft_ns, mut late_draft_ns, mut first_token_ns) = (0, 0, None);
    // Prompt inputs are known, so whole windows commit. Draft row q pairs
    // the verified state of position q with prompt token q+1.
    // A resumed run starts at the draft row of the last position it holds.
    let (mut at, mut n, mut skip) = (read.saturating_sub(1), 1, read > 0);
    loop {
        // A headless window has no prediction. The last window always has one.
        if !skip && first >= VOCAB {
            return Err(Error::InvalidToken);
        }
        if rows && n >= WINDOW {
            // Every row of a wide window precedes the last prompt token.
            // One submission primes them in the order of the loop below.
            // A group is primed window by window, in the same order.
            let before = monotonic_ns();
            for first in (0..n).step_by(WINDOW) {
                for (j, row) in batch.iter_mut().enumerate() {
                    gather.row(prompt[at + first + j + 1], row).map_err(Error::Gather)?;
                }
                bs_mtp_prime_rows(draft, (at + first) as u32, batch.as_ptr().cast(), history[first..].as_ptr().cast());
            }
            let spent = monotonic_ns() - before;
            if first_token_ns.is_none() { draft_ns += spent; } else { late_draft_ns += spent; }
        }
        for (j, state) in history.iter().take(if rows && n >= WINDOW { 0 } else { n }).enumerate() {
            if at + j < base {
                let before = monotonic_ns();
                gather.row(prompt[at + j + 1], row).map_err(Error::Gather)?;
                bs_mtp_step(draft, (at + j) as u32, 1, row.as_ptr(), state.as_ptr(),
                            ptr::null_mut(), ptr::null_mut());
                let spent = monotonic_ns() - before;
                if first_token_ns.is_none() { draft_ns += spent; } else { late_draft_ns += spent; }
            }
        }
        if let Some(buf) = states.as_mut() { buf.extend_from_slice(&history[..n]); }
        at += n;
        if at > base { break; }
        if wide && at + WINDOW <= base {
            // A whole group if one fits, else a window.
            n = if layers && at + GROUP <= base { GROUP } else { WINDOW };
            for (j, frame) in window.iter_mut().take(n).enumerate() {
                gather.frame(&inputs[..at + 1 + j], frame).map_err(Error::Gather)?;
            }
            let (frames, rows) = (window.as_ptr().cast(), history.as_mut_ptr().cast());
            prefill_queue_ns += if n == GROUP { bs_prefill_group(target, frames, rows) }
                                else { bs_prefill_wide(target, frames, rows) };
            (skip, first) = (true, u32::MAX);
            continue;
        }
        n = if base + 1 - at >= 3 { 3 } else { 1 };
        for (j, frame) in frames.iter_mut().take(n).enumerate() {
            gather.frame(&inputs[..at + 1 + j], frame).map_err(Error::Gather)?;
        }
        let mut ids = [u32::MAX; 3];
        skip = headless && n == 3 && at + n <= base;
        let winners = if skip { ptr::null_mut() } else { ids.as_mut_ptr() };
        prefill_queue_ns +=
            bs_prefill(target, n as u32, frames.as_ptr().cast(), winners, history.as_mut_ptr().cast());
        first = ids[n - 1];
        if at + n > base { first_token_ns = Some(warm.elapsed().as_nanos()); }
    }
    let warm_ns = warm.elapsed().as_nanos();
    let first_token_ns = first_token_ns.unwrap_or(warm_ns);
    let (mut pos, mut token, mut last) = (0, first, n - 1);
    let start_ns = monotonic_ns();
    while pos < count {
        let before = monotonic_ns();
        let batch = if count - pos >= 3 { 3 } else { 1 };
        let mut step = Step { cursor: pos, batch, ..Step::default() };
        let mut candidate = token;
        let mut hc = history[last].as_ptr();
        let at = base + pos;
        inputs[at + 1] = token;
        let found = if batch == 3 { copied(&inputs[..at + 2], order) } else { None };
        if let Some(found) = found {
            (step.proposals, step.copied) = (found, true);
        }
        for (j, output) in tentative.iter_mut().take(if step.copied { 0 } else { batch - 1 }).enumerate() {
            // This proposal input is also the input of target frame j.
            let staged = gather.stage_row(candidate, &mut frames[j], row)
                .map_err(Error::Gather)?;
            candidate = u32::MAX;
            step.predict_ns[j] = bs_mtp_step(draft, (at + j) as u32, 0, staged.as_ptr(),
                                            hc, &mut candidate, output.as_mut_ptr());
            if candidate >= VOCAB {
                return Err(Error::InvalidToken);
            }
            step.proposals[j] = candidate;
            hc = output.as_ptr();
        }
        // A single position asks for no proposal, so nothing fills its draft
        // row. Only a conversation that continues will read that row. A
        // copied block skips the draft, whose later proposals read the row.
        if step.copied || (batch == 1 && past.is_some()) {
            gather.row(token, row).map_err(Error::Gather)?;
            step.row_ns = bs_mtp_step(draft, at as u32, 1, row.as_ptr(), hc, ptr::null_mut(), ptr::null_mut());
        }
        let after_draft = monotonic_ns();
        step.draft_wall_ns = after_draft - before;
        // Overwrite rejected inputs at the committed cursor. Each frame sees
        // its causal prefix, including the seed and its own input token.
        inputs[at + 2..at + 1 + batch].copy_from_slice(&step.proposals[..batch - 1]);
        for (j, frame) in frames.iter_mut().take(batch).enumerate() {
            // Only full MTP proposal steps stage rows. Copied and serial
            // blocks gather normally, including after a rejected suffix.
            if !step.copied && j < batch - 1 {
                gather.finish_staged_frame(&inputs[..at + 2 + j], frame)
                    .map_err(Error::Gather)?;
            } else {
                gather.frame(&inputs[..at + 2 + j], frame).map_err(Error::Gather)?;
            }
        }
        let after_gather = monotonic_ns();
        step.gather_ns = after_gather - after_draft;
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
        step.verify_wall_ns = before_prime - after_gather;
        for j in 1..expected {
            // Accepted proposal j-1 is the input token of frame j, not
            // the winner produced by that frame. Its bytes are still live.
            let accepted_row = gather.verified_row(step.winners[j - 1], &frames[j], row)
                .map_err(Error::Gather)?;
            step.prime_ns[j - 1] = bs_mtp_step(draft, (at + j) as u32, 1, accepted_row.as_ptr(),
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
    let elapsed_ns = (monotonic_ns() - start_ns) as u128;
    if let Some(past) = past {
        past.read = base + 1 + count;
        past.state = history[last].to_vec();
    }
    Ok(Run { first, tokens, steps, warm_ns, start_ns, first_token_ns, prefill_queue_ns, draft_ns, late_draft_ns,
             reset_ns: 0, elapsed_ns })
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
