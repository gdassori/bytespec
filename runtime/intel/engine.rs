//! Own a synchronous pair of target.c engines for the fixed delta/mixer arm.
use super::{decode, gguf::Directory, schedule::head, Error, Frame, Gather, Past, Row, Run, Trial, MAX_CONTEXT, SLOTS};
use std::{ffi::c_void, fs::File, io, mem::size_of, os::fd::AsRawFd, ptr::NonNull};

const TUNED: u32 = 2;
const KV16: u32 = 4;
const TRIPLE_DELTA_MIXER: u32 = 66;
const TRIPLE_GU_WG32: u32 = 68;

#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Qkv {
    Control = TRIPLE_DELTA_MIXER,
    PoolBoth = 82,
    PoolSsm = 84,
    Overlap = 85,
    NarrowBlock = 88,
    NarrowSplit = 90,
    /// The narrow list with a prefetch of mixer up beside every mixer down.
    Prefetch = 91,
    /// The narrow list with the long-context attention kernels in the place
    /// of op12. Same caches and output bits. It has its own headless twin.
    LongAttention = 92,
    OverlapOnce = 86,
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
pub struct Command {
    pub op: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub weight: u32,
    pub params: [u32; 32],
}

const POOL_ROUTER: u32 = 87;
const NARROW_ROUTER: u32 = 89;
/// Base of the headless prefill list, recorded for long contexts only.
/// It is the fastest verifier list, and `generate` pairs it with the pooled draft.
const PREFILL: u32 = Qkv::NarrowBlock as u32;
/// The opt-in attention list prefills the same way, on a twin of its own.
const ATTENTION: u32 = Qkv::LongAttention as u32;

/// TG64 verifier schedules with the same pooled draft and command count.
#[derive(Clone, Copy)]
pub enum PooledVerifier {
    Overlap,
    Router,
    Narrow,
    NarrowRouter,
    NarrowSplit,
    Prefetch,
}

extern "C" {
    fn bs_create(hidden: u32, winners: u32, info: *mut u64) -> *mut c_void;
    fn bs_destroy(engine: *mut c_void);
    fn bs_weight(engine: *mut c_void, fd: i32, offset: u64, bytes: u64,
                 kind: u32, width: u32, rows: u32, depth: u32) -> u64;
    fn bs_record(engine: *mut c_void, variant: u32, count: u32, program: *const Command) -> u32;
    fn bs_record_prefill(engine: *mut c_void, variant: u32, keep: u32, count: u32, program: *const Command) -> u32;
    fn bs_record_wide(engine: *mut c_void, hidden: u32, count: u32, program: *const Command) -> u32;
    fn bs_record_group(engine: *mut c_void, hidden: u32, count: u32, program: *const Command) -> u32;
    fn bs_group_profile(engine: *mut c_void, on: u32);
    fn bs_group_profile_read(engine: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32;
    fn bs_mtp_record_steps(engine: *mut c_void) -> u32;
    fn bs_mtp_step_profile(engine: *mut c_void, on: u32, first: u32);
    fn bs_mtp_step_profile_read(engine: *mut c_void, steps: *mut u32, ticks: *mut u64);
    fn bs_mtp_record_both(engine: *mut c_void, prime: u32, count: u32, program: *const Command) -> u32;
    fn bs_reset(engine: *mut c_void, initial: *const f32, count: usize, variant: u32);
    fn bs_mtp_prepare_pool(engine: *mut c_void) -> usize;
    fn bs_mtp_prepare_kv_prime(engine: *mut c_void) -> u32;
    fn bs_mtp_prepare_attention(engine: *mut c_void) -> u32;
    fn bs_mtp_attention(engine: *mut c_void, on: u32);
    fn bs_mtp_record_rows(engine: *mut c_void) -> u32;
    fn bs_wide_profile(engine: *mut c_void, on: u32);
    fn bs_item_members(engine: *mut c_void, most: u32);
    fn bs_wide_profile_read(engine: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32;
    fn bs_wide_shapes_read(engine: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32;
    fn bs_rows_profile(engine: *mut c_void, on: u32);
    fn bs_rows_profile_read(engine: *mut c_void, ticks: *mut u64) -> u32;
    fn bs_block_profile(engine: *mut c_void, mode: u32);
    fn bs_block_profile_read(engine: *mut c_void, blocks: *mut u32, queue: *mut u64, ticks: *mut u64,
                             levels: *mut u32, launches: *mut u32) -> u32;
    fn bs_launch_cost(engine: *mut c_void, samples: u32, wall: *mut u64, barriers: *mut u32) -> u32;
    fn bs_mtp_cache(engine: *mut c_void, plane: u32, rows: u32) -> *const u8;
    fn bs_mtp_reset_mode(engine: *mut c_void, initial: *const f32, count: usize, quad: u32);
    fn bs_frames(engine: *mut c_void, bytes: u32) -> *mut u8;
    fn bs_context(engine: *mut c_void, rows: u32, extra: u32);
}

pub struct Graph<'a> {
    pub hidden: u32,
    pub winners: u32,
    pub weights: &'a [&'a str],
    pub program: &'a [Command],
    pub initial: &'a [f32],
}

struct Engine(NonNull<c_void>);

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { bs_destroy(self.0.as_ptr()) }
    }
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid native Intel graph or engine")
}

impl Engine {
    unsafe fn load(file: &File, dir: &Directory, graph: &Graph, mtp: bool) -> io::Result<(Self, [u64; 5])> {
        let mut info = [0; 5];
        let raw = bs_create(graph.hidden, graph.winners, info.as_mut_ptr());
        let engine = Self(NonNull::new(raw).ok_or_else(invalid)?);
        let mut packed = 0;
        for &name in graph.weights {
            let t = dir.tensors.get(name).ok_or_else(invalid)?;
            if !(1..=3).contains(&t.shape.len()) { return Err(invalid()); }
            let mut dims = [1; 3];
            for (dst, &src) in dims.iter_mut().zip(&t.shape) {
                *dst = u32::try_from(src).map_err(|_| invalid())?;
            }
            packed = bs_weight(raw, file.as_raw_fd(), dir.base + t.offset, t.bytes,
                      t.kind, dims[0], dims[1], dims[2]);
        }
        if mtp && packed != 987_115_520 { return Err(invalid()); }
        Ok((engine, info))
    }
}

/// Where the wide windows of one pass spent their time, by operation class:
/// dense projections, routers, routed experts, attention, recurrent state
/// and the small operations. `ticks` are GPU timestamp ticks summed over
/// `windows`, `launches` the launches of each class in one window, and
/// `queue_ns` the queue time of those windows with their timestamps.
pub struct WideProfile {
    pub windows: u32,
    pub queue_ns: u64,
    pub ticks: [u64; 6],
    pub launches: [u32; 6],
    /// The same ticks and launches by shape: QKV, mixer down, mixer up,
    /// 4096 by 2048, shared expert, attention and other dense projections,
    /// the router, expert items, gate/up and down, then every other command
    /// by its operation number from 0.
    pub shape_ticks: [u64; SHAPES],
    pub shape_launches: [u32; SHAPES],
}


/// Shape classes of `WideProfile`: eleven named ones and twenty operations.
pub const SHAPES: usize = 31;

/// Where the batched draft rows of one pass spent their time: GPU timestamp
/// ticks of each of the twelve prime commands and of the stage launch
/// summed over all rows of `windows` windows, and their queue time.
pub struct RowsProfile {
    pub windows: u32,
    pub queue_ns: u64,
    pub ticks: [u64; 12],
    pub stage_ticks: u64,
}

/// Where the verified blocks of three of one decode spent their time
/// (GUI-165). A level is what the list launches between two barriers, and
/// takes the class of its heaviest launch: small operations, recurrence and
/// state, other dense projections, router with the shared gate and up,
/// mixer, QKV, attention, expert down, expert gate/up with the shared down,
/// and the output head. `ticks` are GPU timestamp ticks summed over
/// `blocks[0]` blocks on the twin list, `levels` and `launches` count one
/// block. `queue_ns` is the queue time of those blocks and of the
/// `blocks[1]` blocks of the same decode on the plain list.
pub struct BlockProfile {
    pub blocks: [u32; 2],
    pub queue_ns: [u64; 2],
    pub ticks: [u64; 10],
    pub levels: [u32; 10],
    pub launches: [u32; 10],
}

/// Where the groups of one pass in layer-major order spent their time
/// (GUI-248), by the shape classes of `WideProfile`: `ticks` are summed
/// over `groups`, `launches` are those of one group of `GROUP` positions.
pub struct LayersProfile {
    pub groups: u32,
    pub queue_ns: u64,
    pub ticks: [u64; SHAPES],
    pub launches: [u32; SHAPES],
}

/// Where the draft steps of one decode spent their time (GUI-165): full
/// steps at index 0, primes at index 1. `ticks` are GPU timestamp ticks of
/// each draft command summed over `steps`, and `queue_ns` their queue time
/// with the timestamps.
pub struct StepsProfile {
    pub steps: [u32; 2],
    pub queue_ns: [u64; 2],
    pub ticks: [[u64; 41]; 2],
}

/// Queue times of two lists that launch a kernel of one thread as often as
/// a decode block launches any kernel: `wall_ns[0]` with the barriers of
/// the block, `wall_ns[1]` with one barrier at the end.
pub struct LaunchCost {
    pub launches: u32,
    pub barriers: u32,
    pub wall_ns: [Vec<u64>; 2],
}

pub struct Session<'a> {
    target: Engine,
    draft: Engine,
    initial: &'a [f32],
    mtp_initial: &'a [f32],
    pub device: [u64; 5],
    capacity: u32,
    /// Context tokens that must repeat before `generate` copies what
    /// followed them in place of a draft. Zero, the default, never copies.
    pub copy: usize,
    /// Read prompts in windows of 16 positions on the PREFILL and
    /// ATTENTION arms. Off by
    /// default, and only after `record_wide`.
    pub wide: bool,
    recorded_wide: bool,
    /// With `wide`, give an expert item at most four positions in place
    /// of eight (GUI-248), in windows and in groups. Off by default. The
    /// rows do not change.
    pub items_of_four: bool,
    /// With `wide`, prime the draft rows of a window of 16 positions by one
    /// submission. Off by default. The rows do not change.
    pub rows: bool,
    recorded_rows: bool,
    /// With `wide`, read the prompt in groups of 128 positions in
    /// layer-major order while one fits (GUI-248). Off by default, and
    /// only after `record_layers`. The rows do not change.
    pub layers: bool,
    recorded_layers: bool,
    /// On the pooled draft, run the single primes of a decode without the
    /// query that no prime uses (GUI-165), where the layout allows it as
    /// for the batched rows. Off by default. The rows do not change.
    pub kv_primes: bool,
    query_free: bool,
    /// On the pooled draft, run the attention of the full steps on the
    /// kernels of the long-context list, which give the bits of op12
    /// (GUI-165). Off by default. The predictions do not change.
    pub draft_attention: bool,
    attended: bool,
    recorded_steps: u32,
}

impl<'a> Session<'a> {
    /// # Safety
    /// Graphs must be validated for target.c, with matching arena spans,
    /// matrix order and offsets for this immutable core. Both target lists
    /// must share the target matrix index and the draft must use quad ingress MTP.
    pub unsafe fn prepare(file: &File, dir: &Directory, main: Graph<'a>, mtp: Graph<'a>,
                          verifier: &[Command], overlapped: [&[Command]; 2], fused_layers: u32)
        -> io::Result<Self>
    {
        Self::prepare_context(file, dir, main, mtp, verifier, overlapped, fused_layers, SLOTS, 0)
    }

    /// Hold `capacity` context positions. `extra` counts the target arena
    /// floats above the base arena, as reported by its `Arena::extra`.
    ///
    /// # Safety
    /// As for `prepare`, with all graphs recorded for the same capacity.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_context(file: &File, dir: &Directory, main: Graph<'a>, mtp: Graph<'a>,
                                  verifier: &[Command], overlapped: [&[Command]; 2],
                                  fused_layers: u32, capacity: u32, extra: usize)
        -> io::Result<Self>
    {
        if !(SLOTS..=MAX_CONTEXT).contains(&capacity) || (capacity == SLOTS && extra != 0) {
            return Err(invalid());
        }
        let extra = u32::try_from(extra).map_err(|_| invalid())?;
        if [verifier, overlapped[0], overlapped[1]].iter().any(|p| !(2..=4096).contains(&p.len())) || !(2..=4096).contains(&main.program.len()) || mtp.program.len() != 41
            || mtp.weights.len() != 20 || main.weights.len() > 1024
        {
            return Err(invalid());
        }
        // Zero records no headless list. TG64 has no prompt to prefill.
        let keep = if capacity == SLOTS { 0 } else { head(overlapped[0], main.weights)? as u32 };
        let (target, device) = Engine::load(file, dir, &main, false)?;
        let (draft, other) = Engine::load(file, dir, &mtp, true)?;
        if device != other { return Err(invalid()); }
        // TG64 keeps the engine defaults and needs no context call.
        if capacity != SLOTS {
            bs_context(target.0.as_ptr(), capacity, extra);
            bs_context(draft.0.as_ptr(), capacity, 0);
        }
        let span = capacity * 512;
        let mut fp32 = main.program.to_vec();
        for cmd in &mut fp32 {
            match cmd.op {
                11 => { cmd.params[7] = cmd.params[6] + span; cmd.params[14] = 0; }
                12 => { cmd.params[3] = cmd.params[2] + span; cmd.params[8] = 0; }
                _ => {}
            }
        }
        for (variant, program) in [(TUNED,fp32.as_slice()),(KV16,main.program),(TRIPLE_DELTA_MIXER,verifier),(TRIPLE_GU_WG32,verifier),
                                   (Qkv::PoolSsm as u32, verifier), (Qkv::Overlap as u32, overlapped[0]),
                                   (Qkv::NarrowBlock as u32, overlapped[0]),
                                   (Qkv::NarrowSplit as u32, overlapped[0]),
                                   (Qkv::Prefetch as u32, overlapped[0]),
                                   (ATTENTION, overlapped[0]),
                                   (Qkv::OverlapOnce as u32, overlapped[1])] {
            let (raw, count) = (target.0.as_ptr(), program.len() as u32);
            let fused = if keep != 0 && (variant == PREFILL || variant == ATTENTION) {
                bs_record_prefill(raw, variant, keep, count, program.as_ptr())
            } else {
                bs_record(raw, variant, count, program.as_ptr())
            };
            if fused != fused_layers { return Err(invalid()); }
        }
        // Keep the long-prompt session free of the extra 40 MiB allocation.
        if capacity == SLOTS {
            let program = overlapped[0];
            for variant in [POOL_ROUTER, NARROW_ROUTER] {
                if bs_record(target.0.as_ptr(), variant, program.len() as u32,
                             program.as_ptr()) != fused_layers {
                    return Err(invalid());
                }
            }
        }
        for (prime, count) in [(0, 41), (1, 12)] {
            if bs_mtp_record_both(draft.0.as_ptr(), prime, count, mtp.program.as_ptr()) != count - 1 {
                return Err(invalid());
            }
        }
        Ok(Self { target, draft, initial: main.initial, mtp_initial: mtp.initial, device, capacity, copy: 0,
                  wide: false, recorded_wide: false, items_of_four: false, rows: false, recorded_rows: false,
                  layers: false, recorded_layers: false, kv_primes: false, query_free: false, draft_attention: false, attended: false, recorded_steps: 0 })
    }

    /// Record the opt-in headless list for prompt windows of 16 positions:
    /// `program` is `Target::schedule` for 16 positions of a target from
    /// `Target::load_wide`, and `hidden` its `wide_hidden`. Long contexts only.
    ///
    /// # Safety
    /// As for `prepare`, with the weights and the arena of this session.
    pub unsafe fn record_wide(&mut self, hidden: u32, program: &[Command]) -> io::Result<()> {
        if self.capacity == SLOTS || self.recorded_wide || !(2..=4096).contains(&program.len())
            || bs_record_wide(self.target.0.as_ptr(), hidden, program.len() as u32, program.as_ptr()) != 40
        {
            return Err(invalid());
        }
        self.recorded_wide = true;
        Ok(())
    }

    /// Record the opt-in list for prompt groups of 128 positions, after
    /// `record_wide`: `program` is `Target::schedule` for 128 positions of
    /// a target from `Target::load_layers`, and `hidden` its `group_hidden`.
    ///
    /// # Safety
    /// As for `record_wide`.
    pub unsafe fn record_layers(&mut self, hidden: u32, program: &[Command]) -> io::Result<()> {
        if !self.recorded_wide || self.recorded_layers || !(2..=4096).contains(&program.len())
            || bs_record_group(self.target.0.as_ptr(), hidden, program.len() as u32, program.as_ptr()) != 40
        {
            return Err(invalid());
        }
        self.recorded_layers = true;
        Ok(())
    }

    /// The mode of the pooled draft for the next run. Records the list of
    /// the query-free prime and that of the step with the attention kernels
    /// on the first use, outside the timed interval.
    fn pooled_mode(&mut self) -> u32 {
        let draft = self.draft.0.as_ptr();
        self.query_free = self.kv_primes && unsafe { bs_mtp_prepare_kv_prime(draft) } == 10;
        // The 40 launches of the pooled step and that of the scores.
        self.attended = self.draft_attention && unsafe { bs_mtp_prepare_attention(draft) } == 41;
        if self.query_free { 3 } else { 2 }
    }

    /// Whether the last run on the pooled draft had query-free single primes.
    pub fn query_free(&self) -> bool { self.query_free }

    /// Whether its full steps ran the attention kernels.
    pub fn attended(&self) -> bool { self.attended }

    /// Whether this run batches the draft rows. Records their list on the
    /// first use, after the pooled draft lists and outside the timed interval.
    fn batch_rows(&mut self) -> bool {
        if !(self.wide && self.rows) { return false; }
        if !self.recorded_rows {
            // A stage and the prime of each row, with or without its query.
            let launches = unsafe { bs_mtp_record_rows(self.draft.0.as_ptr()) };
            self.recorded_rows = [11, 12].contains(&(launches / super::WINDOW as u32))
                && launches % super::WINDOW as u32 == 0;
        }
        self.recorded_rows
    }

    pub fn trial<G: Gather>(&mut self, gather: &mut G) -> Result<Trial, Error<G::Error>> {
        self.paired_trial(gather, false)
    }

    pub fn paired_trial<G: Gather>(&mut self, gather: &mut G, wg32: bool) -> Result<Trial, Error<G::Error>> {
        let variant = if wg32 { TRIPLE_GU_WG32 } else { TRIPLE_DELTA_MIXER };
        self.run_variant(gather, variant, 1)
    }

    /// TG64 control with only the FP16 router bindings changed.
    pub fn router_trial<G: Gather>(&mut self, gather: &mut G) -> Result<Trial, Error<G::Error>> {
        if self.capacity != SLOTS { return Err(Error::InvalidPrompt); }
        self.run_variant(gather, POOL_ROUTER, 1)
    }

    pub fn qkv_trial<G: Gather>(&mut self, gather: &mut G, mode: Qkv) -> Result<Trial, Error<G::Error>> {
        self.run_variant(gather, mode as u32, 1)
    }

    /// Materialize both pooled draft lists outside the timing interval.
    pub fn prepare_mtp_pool(&mut self) -> usize {
        unsafe { bs_mtp_prepare_pool(self.draft.0.as_ptr()) }
    }

    /// Identical target schedule to Overlap. Only the draft bindings differ.
    pub fn pooled_mtp_trial<G: Gather>(&mut self, gather: &mut G) -> Result<Trial, Error<G::Error>> {
        self.pooled_trial(gather, PooledVerifier::Overlap)
    }

    /// Change only the verifier. The router list is recorded for TG64 only.
    pub fn pooled_trial<G: Gather>(&mut self, gather: &mut G, verifier: PooledVerifier)
        -> Result<Trial, Error<G::Error>>
    {
        self.pooled_trial_mode(gather, verifier, false)
    }

    /// Keep the pooled full prediction and target schedule; omit unused Q
    /// work only during draft KV repair.
    pub fn pooled_kv_prime_trial<G: Gather>(&mut self, gather: &mut G, verifier: PooledVerifier)
        -> Result<Trial, Error<G::Error>>
    {
        self.pooled_trial_mode(gather, verifier, true)
    }

    /// Prepare the experimental list before entering any timed trial.
    pub fn prepare_mtp_kv_prime(&mut self) -> io::Result<()> {
        self.prepare_mtp_pool();
        if unsafe { bs_mtp_prepare_kv_prime(self.draft.0.as_ptr()) } != 10 {
            return Err(invalid());
        }
        Ok(())
    }

    /// Compare the committed draft K/V prefix outside the timed interval.
    /// The serial tail does not advance the draft. Rejected rows are excluded.
    pub fn draft_cache_matches(&self, trial: &Trial, expected: &mut Vec<u8>) -> io::Result<bool> {
        if self.capacity != SLOTS { return Err(invalid()); }
        let last = trial.steps.iter().rev().find(|step| step.batch == 3).ok_or_else(invalid)?;
        if !(1..=3).contains(&last.committed) { return Err(invalid()); }
        let rows = last.cursor.checked_add(last.committed).ok_or_else(invalid)?;
        if rows == 0 || rows >= SLOTS as usize { return Err(invalid()); }
        let bytes = rows * 512 * 4;
        let capture = expected.is_empty();
        if !capture && expected.len() != bytes * 2 { return Ok(false); }
        for plane in 0..2 {
            let ptr = unsafe { bs_mtp_cache(self.draft.0.as_ptr(), plane, rows as u32) };
            if ptr.is_null() { return Err(invalid()); }
            let data = unsafe { std::slice::from_raw_parts(ptr, bytes) };
            if capture { expected.extend_from_slice(data); }
            else if expected[plane as usize * bytes..(plane as usize + 1) * bytes] != *data {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn pooled_trial_mode<G: Gather>(&mut self, gather: &mut G, verifier: PooledVerifier, kv_prime: bool)
        -> Result<Trial, Error<G::Error>>
    {
        if self.capacity != SLOTS { return Err(Error::InvalidPrompt); }
        let variant = match verifier {
            PooledVerifier::Overlap => Qkv::Overlap as u32,
            PooledVerifier::Router => POOL_ROUTER,
            PooledVerifier::Narrow => Qkv::NarrowBlock as u32,
            PooledVerifier::NarrowRouter => NARROW_ROUTER,
            PooledVerifier::NarrowSplit => Qkv::NarrowSplit as u32,
            PooledVerifier::Prefetch => Qkv::Prefetch as u32,
        };
        self.prepare_mtp_pool();
        if kv_prime {
            if unsafe { bs_mtp_prepare_kv_prime(self.draft.0.as_ptr()) } != 10 {
                return Err(Error::InvalidPrefix);
            }
        }
        self.run_variant(gather, variant, if kv_prime { 3 } else { 2 })
    }

    /// Prefill `prompt` through the verifier lists, then decode `count`
    /// tokens after the first prediction. Both must fit the capacity. Full
    /// windows before the last one skip the output head on the PREFILL arm
    /// and on `Qkv::LongAttention`, which also use the pooled draft weights.
    pub fn generate<G: Gather>(&mut self, gather: &mut G, mode: Qkv, prompt: &[u32], count: usize)
        -> Result<Run, Error<G::Error>>
    {
        if prompt.is_empty() || prompt.len().saturating_add(count) > self.capacity as usize {
            return Err(Error::InvalidPrompt);
        }
        let target = self.target.0.as_ptr();
        let draft = self.draft.0.as_ptr();
        let best = self.capacity != SLOTS && matches!(mode as u32, PREFILL | ATTENTION);
        if self.wide && !(self.recorded_wide && best) { return Err(Error::InvalidPrompt); }
        // Allocated on the first use, outside the timed interval.
        if best && self.prepare_mtp_pool() == 0 { return Err(Error::InvalidPrompt); }
        let rows = self.batch_rows();
        if self.wide && self.rows && !rows { return Err(Error::InvalidPrompt); }
        if self.layers && !(self.wide && self.recorded_layers) { return Err(Error::InvalidPrompt); }
        let quad = if best { self.pooled_mode() } else { 1 };
        if self.wide { unsafe { bs_item_members(target, if self.items_of_four { 4 } else { 8 }) }; }
        let begin = std::time::Instant::now();
        unsafe {
            bs_reset(target, self.initial.as_ptr(), self.initial.len(), mode as u32);
            bs_mtp_reset_mode(draft, self.mtp_initial.as_ptr(), self.mtp_initial.len(), quad);
            if best && self.attended { bs_mtp_attention(draft, 1); }
            let frames = bs_frames(target, size_of::<[Frame; 3]>() as u32).cast::<[Frame; 3]>();
            let row = bs_frames(draft, size_of::<Row>() as u32).cast::<Row>();
            assert!(!frames.is_null() && !row.is_null());
            let reset_ns = begin.elapsed().as_nanos();
            let run = if self.layers {
                super::generate_layers(target, draft, &mut *frames, &mut *row, gather, prompt, count, self.copy, rows)?
            } else if self.wide {
                super::generate_wide(target, draft, &mut *frames, &mut *row, gather, prompt, count, self.copy, rows)?
            } else {
                super::generate_copying(target, draft, &mut *frames, &mut *row, gather, prompt, count,
                                        best, self.copy)?
            };
            Ok(Run { reset_ns, ..run })
        }
    }

    /// Read `prompt` once as `generate` does with `wide`, on a twin of the
    /// wide list with a GPU timestamp before every command (GUI-248), and
    /// decode nothing. The timestamps and their barriers slow the windows,
    /// so this is a profile and never a timed run. The first token is that
    /// of `generate`.
    pub fn profile_wide<G: Gather>(&mut self, gather: &mut G, mode: Qkv, prompt: &[u32])
        -> Result<(Run, WideProfile), Error<G::Error>>
    {
        if !self.recorded_wide { return Err(Error::InvalidPrompt); }
        let target = self.target.0.as_ptr();
        let before = (self.wide, self.rows);
        (self.wide, self.rows) = (true, false);
        unsafe { bs_wide_profile(target, 1) };
        let run = self.generate(gather, mode, prompt, 0);
        let (mut sums, mut launches) = ([0u64; 7], [0u32; 6]);
        let windows = unsafe { bs_wide_profile_read(target, sums.as_mut_ptr(), launches.as_mut_ptr()) };
        let (mut shape_ticks, mut shape_launches) = ([0; SHAPES], [0; SHAPES]);
        let shapes = unsafe { bs_wide_shapes_read(target, shape_ticks.as_mut_ptr(), shape_launches.as_mut_ptr()) };
        unsafe { bs_wide_profile(target, 0) };
        (self.wide, self.rows) = before;
        if shapes as usize != SHAPES { return Err(Error::InvalidPrompt); }
        let mut ticks = [0; 6];
        ticks.copy_from_slice(&sums[..6]);
        Ok((run?, WideProfile { windows, queue_ns: sums[6], ticks, launches, shape_ticks, shape_launches }))
    }

    /// Read `prompt` once as `generate` does with `layers`, with its groups
    /// on a twin of the group list that has a GPU timestamp before every
    /// command (GUI-248). Never a timed run. The rest of the prompt runs
    /// the plain lists.
    pub fn profile_layers<G: Gather>(&mut self, gather: &mut G, mode: Qkv, prompt: &[u32])
        -> Result<(Run, LayersProfile), Error<G::Error>>
    {
        if !self.recorded_layers { return Err(Error::InvalidPrompt); }
        let target = self.target.0.as_ptr();
        let before = (self.wide, self.rows, self.layers);
        (self.wide, self.rows, self.layers) = (true, false, true);
        unsafe { bs_group_profile(target, 1) };
        let run = self.generate(gather, mode, prompt, 0);
        let (mut sums, mut launches) = ([0u64; SHAPES + 1], [0u32; SHAPES]);
        let groups = unsafe { bs_group_profile_read(target, sums.as_mut_ptr(), launches.as_mut_ptr()) };
        unsafe { bs_group_profile(target, 0) };
        (self.wide, self.rows, self.layers) = before;
        let mut ticks = [0; SHAPES];
        ticks.copy_from_slice(&sums[..SHAPES]);
        Ok((run?, LayersProfile { groups, queue_ns: sums[SHAPES], ticks, launches }))
    }

    /// Read `prompt` once as `generate` does with `wide` and `rows`, with
    /// the draft rows of every window on a twin of their list that has a
    /// GPU timestamp before every launch (GUI-248). Never a timed run.
    pub fn profile_rows<G: Gather>(&mut self, gather: &mut G, mode: Qkv, prompt: &[u32])
        -> Result<(Run, RowsProfile), Error<G::Error>>
    {
        if !self.recorded_wide { return Err(Error::InvalidPrompt); }
        let draft = self.draft.0.as_ptr();
        let before = (self.wide, self.rows);
        (self.wide, self.rows) = (true, true);
        // The pool comes first, as in `generate`, so the list uses it.
        let ready = self.prepare_mtp_pool() != 0 && self.batch_rows();
        if ready { unsafe { bs_rows_profile(draft, 1) }; }
        let run = if ready { self.generate(gather, mode, prompt, 0) } else { Err(Error::InvalidPrompt) };
        let mut sums = [0u64; 14];
        let windows = if ready { unsafe { bs_rows_profile_read(draft, sums.as_mut_ptr()) } } else { 0 };
        if ready { unsafe { bs_rows_profile(draft, 0) }; }
        (self.wide, self.rows) = before;
        let mut ticks = [0; 12];
        ticks.copy_from_slice(&sums[..12]);
        Ok((run?, RowsProfile { windows, queue_ns: sums[13], ticks, stage_ticks: sums[12] }))
    }

    /// Prefill and decode as `generate` does with the current options, with
    /// every draft step of the decode on a twin of its list that has a GPU
    /// timestamp before every launch (GUI-165). The twins are recorded on
    /// the first use, after the pooled draft lists. Never a timed run.
    pub fn profile_steps<G: Gather>(&mut self, gather: &mut G, mode: Qkv, prompt: &[u32], count: usize)
        -> Result<(Run, StepsProfile), Error<G::Error>>
    {
        let draft = self.draft.0.as_ptr();
        if prompt.is_empty() || self.capacity == SLOTS || self.prepare_mtp_pool() == 0 {
            return Err(Error::InvalidPrompt);
        }
        // One timestamp per launch: 40 of a full step and 11 of a prime. The
        // twins of a query-free prime, with 10, and of a step with the
        // attention kernels, with 40, follow their lists.
        self.pooled_mode();
        for (used, bit) in [(true, 1), (self.query_free, 2), (self.attended, 4)] {
            if used && self.recorded_steps & bit == 0 {
                let stamps = unsafe { bs_mtp_record_steps(draft) };
                self.recorded_steps = match stamps { 51 => 1, 61 => 3, 91 => 5, 101 => 7, _ => return Err(Error::InvalidPrompt) };
            }
        }
        unsafe { bs_mtp_step_profile(draft, 1, prompt.len() as u32 - 1) };
        let run = self.generate(gather, mode, prompt, count);
        let (mut steps, mut sums) = ([0u32; 2], [[0u64; 42]; 2]);
        unsafe {
            bs_mtp_step_profile_read(draft, steps.as_mut_ptr(), sums.as_mut_ptr().cast());
            bs_mtp_step_profile(draft, 0, 0);
        }
        let mut p = StepsProfile { steps, queue_ns: [sums[0][41], sums[1][41]], ticks: [[0; 41]; 2] };
        for kind in 0..2 { p.ticks[kind].copy_from_slice(&sums[kind][..41]); }
        Ok((run?, p))
    }

    /// Decode as `generate` does on `Qkv::LongAttention`, twice: first with
    /// the queue time of every verified block of three summed, then with
    /// those blocks on a twin list with a GPU timestamp before each level
    /// (GUI-165). The twin keeps the joined launches of a level together
    /// and computes the same values, but its timestamps and barriers slow
    /// it, so this is a profile and never a timed run.
    pub fn profile_block<G: Gather>(&mut self, gather: &mut G, prompt: &[u32], count: usize)
        -> Result<([Run; 2], BlockProfile), Error<G::Error>>
    {
        let target = self.target.0.as_ptr();
        let mut p = BlockProfile { blocks: [0; 2], queue_ns: [0; 2], ticks: [0; 10], levels: [0; 10], launches: [0; 10] };
        let mut pass = |session: &mut Self, mode: u32| {
            unsafe { bs_block_profile(target, mode) };
            let run = session.generate(gather, Qkv::LongAttention, prompt, count);
            let (mut blocks, mut queue) = ([0u32; 2], [0u64; 2]);
            unsafe {
                bs_block_profile_read(target, blocks.as_mut_ptr(), queue.as_mut_ptr(), p.ticks.as_mut_ptr(),
                                      p.levels.as_mut_ptr(), p.launches.as_mut_ptr());
                bs_block_profile(target, 0);
            }
            let at = mode as usize - 1;
            (p.blocks[at], p.queue_ns[at]) = (blocks[at], queue[at]);
            run
        };
        let plain = pass(self, 2)?;
        let traced = pass(self, 1)?;
        Ok(([plain, traced], p))
    }

    /// Time the launch control of a decode block, after the last model step.
    pub fn launch_cost(&mut self) -> LaunchCost {
        const SAMPLES: usize = 11;
        let (mut wall, mut barriers) = ([0u64; 2 * SAMPLES], 0);
        let launches = unsafe {
            bs_launch_cost(self.target.0.as_ptr(), SAMPLES as u32, wall.as_mut_ptr(), &mut barriers)
        };
        LaunchCost { launches, barriers, wall_ns: [wall[..SAMPLES].to_vec(), wall[SAMPLES..].to_vec()] }
    }

    /// A conversation on the lists of `mode`, which is `Qkv::NarrowBlock` or
    /// `Qkv::LongAttention`. `copy` and `wide` apply as in `generate`. Each round adds its tokens, then
    /// `count` tokens follow the first prediction. The engines are reset once,
    /// so a round reads only what is new. Returns the runs and the transcript.
    pub fn chat<G: Gather>(&mut self, gather: &mut G, mode: Qkv, rounds: &[Vec<u32>], count: usize)
        -> Result<(Vec<Run>, Vec<u32>), Error<G::Error>>
    {
        let total = rounds.iter().try_fold(0usize, |sum, r| sum.checked_add(r.len())?.checked_add(count)?.checked_add(1))
            .unwrap_or(usize::MAX);
        // The last token of the last reply is never read.
        if self.capacity == SLOTS || !matches!(mode as u32, PREFILL | ATTENTION)
            || (self.wide && !self.recorded_wide) || count == 0 || rounds.iter().any(Vec::is_empty)
            || !(1..=self.capacity as usize + 1).contains(&total) || self.prepare_mtp_pool() == 0
        {
            return Err(Error::InvalidPrompt);
        }
        let rows = self.batch_rows();
        if self.wide && self.rows && !rows { return Err(Error::InvalidPrompt); }
        let target = self.target.0.as_ptr();
        let draft = self.draft.0.as_ptr();
        let quad = self.pooled_mode();
        if self.wide { unsafe { bs_item_members(target, if self.items_of_four { 4 } else { 8 }) }; }
        let (mut history, mut runs, mut past) = (Vec::new(), Vec::new(), Past::default());
        for (i, round) in rounds.iter().enumerate() {
            let begin = std::time::Instant::now();
            history.extend_from_slice(round);
            unsafe {
                if i == 0 {
                    bs_reset(target, self.initial.as_ptr(), self.initial.len(), mode as u32);
                    bs_mtp_reset_mode(draft, self.mtp_initial.as_ptr(), self.mtp_initial.len(), quad);
                    if self.attended { bs_mtp_attention(draft, 1); }
                }
                let frames = bs_frames(target, size_of::<[Frame; 3]>() as u32).cast::<[Frame; 3]>();
                let row = bs_frames(draft, size_of::<Row>() as u32).cast::<Row>();
                assert!(!frames.is_null() && !row.is_null());
                let reset_ns = begin.elapsed().as_nanos();
                let run = super::resume(target, draft, &mut *frames, &mut *row, gather, &history, count,
                                        true, &mut past, self.copy, self.wide, rows)?;
                history.push(run.first);
                history.extend_from_slice(&run.tokens);
                runs.push(Run { reset_ns, ..run });
            }
        }
        Ok((runs, history))
    }

    /// Serial greedy reference for a prompted run, outside any timing: the
    /// first prediction and `count` more tokens from the one-position FP16
    /// list. It checks the prefill and the speculative path against the
    /// serial path of this runtime, not against another implementation.
    pub fn reference<G: Gather>(&mut self, gather: &mut G, prompt: &[u32], count: usize)
        -> Result<Vec<u32>, Error<G::Error>>
    {
        let mut winners = self.serial_winners(gather, prompt, count)?;
        Ok(winners.split_off(prompt.len() - 1))
    }

    /// The same serial run with the winner after every input, so entry `n-1`
    /// is the first prediction for the first `n` prompt tokens.
    pub fn serial_winners<G: Gather>(&mut self, gather: &mut G, prompt: &[u32], count: usize)
        -> Result<Vec<u32>, Error<G::Error>>
    {
        if prompt.is_empty() || prompt.len().saturating_add(count) > self.capacity as usize {
            return Err(Error::InvalidPrompt);
        }
        let target = self.target.0.as_ptr();
        let base = prompt.len() - 1;
        let mut inputs = prompt.to_vec();
        let mut winners = Vec::with_capacity(prompt.len() + count);
        let mut frame = [0; 3456];
        unsafe { bs_reset(target, self.initial.as_ptr(), self.initial.len(), KV16); }
        for i in 0..=base + count {
            gather.frame(&inputs[..=i], &mut frame).map_err(Error::Gather)?;
            let mut next = u32::MAX;
            unsafe {
                super::bs_step(target, 1, u32::MAX, frame.as_ptr(), &mut next, std::ptr::null_mut());
            }
            if next >= super::VOCAB { return Err(Error::InvalidToken); }
            winners.push(next);
            if i >= base { inputs.push(next); }
        }
        Ok(winners)
    }

    fn run_variant<G: Gather>(&mut self, gather: &mut G, variant: u32, draft_mode: u32) -> Result<Trial, Error<G::Error>> {
        let target = self.target.0.as_ptr();
        let draft = self.draft.0.as_ptr();
        // The two distinct synchronous engines own their ingress buffers.
        // The exclusive session borrow keeps both alive until decode returns.
        unsafe {
            bs_reset(target, self.initial.as_ptr(), self.initial.len(), variant);
            bs_mtp_reset_mode(draft, self.mtp_initial.as_ptr(), self.mtp_initial.len(), draft_mode);
            let frames = bs_frames(target, size_of::<[Frame; 3]>() as u32).cast::<[Frame; 3]>();
            let row = bs_frames(draft, size_of::<Row>() as u32).cast::<Row>();
            assert!(!frames.is_null() && !row.is_null());
            decode(target, draft, &mut *frames, &mut *row, gather)
        }
    }
}

/// An arena operation before resolving ordered GGUF matrix indices.
pub struct Op<'a> {
    pub code: u32,
    pub grid: [u32; 3],
    pub params: &'a [u32],
    pub matrices: &'a [&'a str],
}

fn encode(op: &Op, weights: &[&str], draft: bool) -> io::Result<Command> {
    let expected = match op.code {
        16 => 1,
        96 | 18 if draft => 0,
        89 if !draft && op.params.len() == 17 => 4,
        90 | 91 if !draft => 1,
        0..=15 => 0,
        _ => return Err(invalid()),
    };
    if op.matrices.len() != expected || op.params.len() > 32 { return Err(invalid()); }
    let [x, y, z] = op.grid;
    let mut cmd = Command { op: op.code, x, y, z, ..Command::default() };
    cmd.params[..op.params.len()].copy_from_slice(op.params);
    for (i, name) in op.matrices.iter().enumerate() {
        let index = weights.iter().position(|w| w == name).ok_or_else(invalid)?;
        if i == 0 {
            cmd.weight = index as u32;
        } else {
            cmd.params[16 + i] = index as u32;
        }
    }
    Ok(cmd)
}

pub fn target_commands(ops: &[Op], weights: &[&str], batch: u32, hidden: u32,
                       lookup: u32, winners: u32, scale: f32) -> io::Result<Vec<Command>> {
    if !matches!(batch, 1 | 3) || ops.len() > 4094 || weights.len() > 1024
        || !scale.is_finite() || scale <= 0.0
        || ops.iter().filter(|op| op.code == 5).count() != 40
        || ops.last().map(|op| op.code) != Some(15)
    {
        return Err(invalid());
    }
    let mut result = Vec::with_capacity(ops.len() + 2);
    let mut first = Command { op: 17, x: 16, y: batch, z: 1, ..Command::default() };
    first.params[..3].copy_from_slice(&[hidden, lookup, scale.to_bits()]);
    result.push(first);
    for op in ops { result.push(encode(op, weights, false)?); }
    let mut last = Command { op: 18, x: 1, y: batch, z: 1, ..Command::default() };
    last.params[0] = winners;
    result.push(last);
    Ok(result)
}

pub fn draft_commands(ops: &[Op], weights: &[&str]) -> io::Result<Vec<Command>> {
    if ops.len() != 41 || ops[0].code != 96 || ops[11].code != 11
        || ops[40].code != 18 || weights.len() != 20 { return Err(invalid()); }
    ops.iter().map(|op| encode(op, weights, true)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_fused_weights_and_batch_boundaries() {
        let mut ops: Vec<_> = (0..40).map(|_| Op {
            code: 5, grid: [1; 3], params: &[], matrices: &[],
        }).collect();
        ops.push(Op { code: 89, grid: [1; 3], params: &[8; 17], matrices: &["d", "a", "c", "b"] });
        ops.push(Op { code: 15, grid: [1; 3], params: &[], matrices: &[] });
        let weights = ["a", "b", "c", "d"];
        let cmds = target_commands(&ops, &weights, 3, 24, 12, 84, 1.5).unwrap();
        assert_eq!(size_of::<Command>(), 37 * 4);
        assert_eq!(&cmds[0].params[..3], &[24, 12, 1.5f32.to_bits()]);
        assert_eq!(cmds[41].weight, 3);
        assert_eq!(&cmds[41].params[16..21], &[8, 0, 2, 1, 0]);
        assert_eq!((cmds[43].op, cmds[43].y, cmds[43].params[0]), (18, 3, 84));
        assert!(target_commands(&ops, &weights[..3], 1, 24, 12, 84, 1.5).is_err());
    }
}

#[test]
fn draft_accepts_pair_and_winner_only_on_the_draft_path() {
    let mut ops: Vec<_> = (0..41).map(|_| Op {
        code: 0, grid: [1; 3], params: &[], matrices: &[],
    }).collect();
    ops[0].code = 96;
    ops[11].code = 11;
    ops[40].code = 18;
    let weights = ["w"; 20];
    let program = draft_commands(&ops, &weights).unwrap();
    assert_eq!((program[0].op, program[40].op), (96, 18));
    assert!(encode(&ops[0], &weights, false).is_err());
    ops[11].code = 0;
    assert!(draft_commands(&ops, &weights).is_err());
}

extern "C" {
    fn bs_state(e: *mut c_void, offset: u32, count: u32) -> *const u8;
}

impl Session<'_> {
    /// Greedy control, outside the timed B3 trials. The one-position path
    /// uses a host frame, since direct shared ingress is B3-only.
    pub fn greedy<G: Gather>(&mut self, gather: &mut G, fp16: bool) -> Result<[u32; 65], Error<G::Error>> {
        let target = self.target.0.as_ptr();
        let mut inputs = [super::SEED; 66];
        let mut frame = [0; 3456];
        unsafe { bs_reset(target, self.initial.as_ptr(), self.initial.len(), if fp16 { KV16 } else { TUNED }); }
        for i in 0..65 {
            gather.frame(&inputs[..=i], &mut frame).map_err(Error::Gather)?;
            let mut next = u32::MAX;
            unsafe {
                super::bs_step(target, 1, u32::MAX, frame.as_ptr(), &mut next, std::ptr::null_mut());
            }
            if next >= super::VOCAB { return Err(Error::InvalidToken); }
            inputs[i + 1] = next;
        }
        Ok(inputs[1..].try_into().unwrap())
    }

    /// Compare complete B3 replays only. Rejected future rows can differ
    /// between greedy and speculative schedules, even with identical tokens.
    pub fn state_matches(&self, spans: &[(u32, usize)], expected: &mut Vec<u8>) -> io::Result<bool> {
        if spans.is_empty() { return Err(invalid()); }
        let capture = expected.is_empty();
        let mut pos = 0usize;
        for &(offset, n) in spans {
            let end = (offset as usize).checked_add(n).ok_or_else(invalid)?;
            if offset < 2 || n == 0 || end > self.initial.len() { return Err(invalid()); }
            let bytes = unsafe {
                let p = bs_state(self.target.0.as_ptr(), offset, n as u32);
                if p.is_null() { return Err(invalid()); }
                std::slice::from_raw_parts(p, n * 4)
            };
            if capture { expected.extend_from_slice(bytes); }
            else if expected.get(pos..pos + bytes.len()) != Some(bytes) { return Ok(false); }
            pos += bytes.len();
        }
        Ok(expected.len() == pos)
    }
}

impl Session<'_> {
    /// Rebuild the draft cache from verified predecessor states outside timing.
    pub fn teacher<G: Gather>(&mut self, gather: &mut G) -> Result<(Trial,[u32;64]), Error<G::Error>> {
        let target = self.target.0.as_ptr();
        let draft = self.draft.0.as_ptr();
        let mut states = Vec::with_capacity(65);
        let replay = unsafe {
            bs_reset(target,self.initial.as_ptr(),self.initial.len(),TRIPLE_DELTA_MIXER);
            bs_mtp_reset_mode(draft,self.mtp_initial.as_ptr(),self.mtp_initial.len(),1);
            let frames=bs_frames(target,size_of::<[Frame;3]>() as u32).cast::<[Frame;3]>();
            let row=bs_frames(draft,size_of::<Row>() as u32).cast::<Row>();
            assert!(!frames.is_null() && !row.is_null());
            super::decode_inner(target,draft,&mut *frames,&mut *row,gather,Some(&mut states))?
        };
        unsafe { bs_mtp_reset_mode(draft,self.mtp_initial.as_ptr(),self.mtp_initial.len(),0); }
        let mut ids=[u32::MAX;64];
        let mut row=[0;1280];
        let mut output=[0f32;8192];
        for i in 0..64 {
            let token=if i==0 { replay.first } else { replay.tokens[i-1] };
            gather.row(token,&mut row).map_err(Error::Gather)?;
            unsafe {
                super::bs_mtp_step(draft,i as u32,0,row.as_ptr(),states[i].as_ptr(),
                                   &mut ids[i],output.as_mut_ptr());
            }
            if ids[i]>=super::VOCAB { return Err(Error::InvalidToken); }
        }
        Ok((replay,ids))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(u32)]
pub enum WaitMode { Synchronous, Immediate, Sleep45 }

extern "C" {
    fn bs_wait_mode(e: *mut c_void, mode: u32);
}

impl Session<'_> {
    pub fn wait_mode(&mut self, mode: WaitMode) {
        unsafe { bs_wait_mode(self.target.0.as_ptr(), mode as u32); }
    }
}

#[cfg(verify8)]
#[path = "verify8.rs"]
mod verify8;
