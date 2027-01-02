use super::*;

struct Source;

impl Gather for Source {
    type Error = ();

    fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), ()> {
        let token = *history.last().unwrap();
        assert_eq!(history[0], SEED);
        if history.len() >= 3 && token == 15 {
            assert_eq!(history, &[SEED, 10, 15]);
        }
        if token == 21 {
            assert_eq!(history, &[SEED, 10, 15, 16, 21]);
        }
        dst[..4].copy_from_slice(&token.to_ne_bytes());
        Ok(())
    }

    fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), ()> {
        dst[..4].copy_from_slice(&token.to_ne_bytes());
        Ok(())
    }
}

#[derive(Default)]
struct Mock {
    ingress: Vec<u8>,
    recorded: Vec<(u32, u32)>,
    cursor: u32,
    calls: Vec<(u32, u32, u32, i32)>,
    bad: bool,
    pooled: bool,
    kv_prime: bool,
    headless: u32,
    attention_twin: bool,
    /// Accept the serial tail at any cursor, not only at the end of TG64.
    any_tail: bool,
    /// Predict with `cycle` and accept any proposals that match it.
    cyclic: bool,
    /// Commands of the wide list, once recorded.
    wide: u32,
    /// Windows of draft rows primed by one submission, and their list.
    windows: u32,
    rows_list: bool,
    /// The wide profile is on, and the windows it has seen.
    profile: bool,
    profiled: u32,
    /// The rows profile is on, and the windows it has seen.
    rows_profile: bool,
    rows_profiled: u32,
    steps_list: bool,
    item_members: u32,
    steps_kv: bool,
    steps_attention: bool,
    attention_list: bool,
    attended: bool,
    steps_from: Option<u32>,
    steps_profiled: [u32; 2],
    /// The mode of the block profile, and the blocks of three seen in 1 and 2.
    block_mode: u32,
    block_seen: [u32; 2],
    /// Commands of the group list, once recorded, and its profile: on, and
    /// the groups it has seen.
    group: u32,
    group_profile: bool,
    group_profiled: u32,
}

// A model that repeats 600..=606 for ever. Other tokens count up.
fn cycle(token: u32) -> u32 {
    if token == 606 { 600 } else { token + 1 }
}

#[no_mangle]
unsafe extern "C" fn bs_step(_: *mut c_void, batch: u32, draft: u32, raw: *const u8,
                             ids: *mut u32, hidden: *mut f32) -> u64 {
    let token = raw.cast::<u32>().read_unaligned();
    *ids = match (batch, draft) {
        (1, u32::MAX) if token == SEED => 10,
        (1, u32::MAX) if token < 1000 => token + 1, // Serial reference of a prompt.
        _ => VOCAB,
    };
    if !hidden.is_null() { *hidden = 10.; }
    1
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_step(e: *mut c_void, pos: u32, prime: u32, raw: *const u8,
                                 hc: *const f32, id: *mut u32, out: *mut f32) -> u64 {
    let draft = &mut *e.cast::<Mock>();
    let token = raw.cast::<u32>().read_unaligned();
    draft.calls.push((pos, prime, token, *hc as i32));
    if draft.steps_from.is_some_and(|first| pos >= first) { draft.steps_profiled[prime as usize] += 1; }
    if prime == 0 {
        *id = token + 1;
        *out = -(*id as f32);
    } else if !id.is_null() || !out.is_null() {
        draft.bad = true;
    }
    2
}

// One submission for WINDOW rows: the calls of WINDOW primes, in order.
#[no_mangle]
unsafe extern "C" fn bs_mtp_prime_rows(e: *mut c_void, pos: u32, rows: *const u8, hc: *const f32) -> u64 {
    let draft = &mut *e.cast::<Mock>();
    for j in 0..WINDOW {
        let token = rows.add(j * 1280).cast::<u32>().read_unaligned();
        draft.calls.push((pos + j as u32, 1, token, *hc.add(j * 8192) as i32));
    }
    draft.windows += 1;
    draft.rows_profiled += draft.rows_profile as u32;
    5
}

#[no_mangle]
unsafe extern "C" fn bs_verify4(e: *mut c_void, batch: u32, drafts: *const u32, raw: *const u8,
                                ids: *mut u32, hidden: *mut f32, accepted: *mut u32) -> u64 {
    let target = &mut *e.cast::<Mock>();
    if batch == 3 && target.block_mode != 0 { target.block_seen[target.block_mode as usize - 1] += 1; }
    let pos = target.cursor;
    let token = raw.cast::<u32>().read_unaligned();
    if target.cyclic {
        let mut n = 0;
        for j in 0..batch as usize {
            let input = raw.add(j * 3456).cast::<u32>().read_unaligned();
            target.bad |= j > 0 && *drafts.add(j - 1) != input;
            target.calls.push((batch, j as u32, input, 0));
            *ids.add(j) = cycle(input);
            *hidden.add(j * 8192) = cycle(input) as f32;
            if n == j && (j == 0 || input == *ids.add(j - 1)) { n += 1; }
        }
        *accepted = n as u32;
        target.cursor += n as u32;
        return 3;
    }
    let tail = if target.any_tail { batch == 1 } else { pos == 63 };
    let n = match pos {
        _ if tail => 1,
        0 => 1,
        1 => 2,
        _ => 3,
    };
    target.bad |= batch != if tail { 1 } else { 3 };
    target.bad |= drafts.is_null() != (batch == 1);
    for j in 0..batch as usize {
        let input = raw.add(j * 3456).cast::<u32>().read_unaligned();
        target.bad |= input != token + j as u32;
        if j > 0 && !drafts.is_null() {
            target.bad |= *drafts.add(j - 1) != input;
        }
        let winner = input + if j + 1 == n && n < 3 { 5 } else { 1 };
        *ids.add(j) = winner;
        *hidden.add(j * 8192) = winner as f32;
    }
    *accepted = if target.bad { 0 } else { n as u32 };
    target.cursor += *accepted;
    3
}

// Commit every prompt position. Each winner is its input plus one.
#[no_mangle]
unsafe extern "C" fn bs_prefill(e: *mut c_void, batch: u32, raw: *const u8,
                                ids: *mut u32, hidden: *mut f32) -> u64 {
    let target = &mut *e.cast::<Mock>();
    // Only a full window can use the headless list, which returns no winner.
    target.bad |= ids.is_null() && (batch != 3 || target.headless == 0);
    if ids.is_null() && !target.recorded.is_empty() { SKIPPED.fetch_add(1, Ordering::Relaxed); }
    for j in 0..batch as usize {
        let input = raw.add(j * 3456).cast::<u32>().read_unaligned();
        target.calls.push((batch, j as u32, input, ids.is_null() as i32));
        if !ids.is_null() { *ids.add(j) = input + 1; }
        *hidden.add(j * 8192) = (input + 1) as f32;
    }
    4
}

// A wide window commits WINDOW known positions and returns no winner.
#[no_mangle]
unsafe extern "C" fn bs_prefill_wide(e: *mut c_void, raw: *const u8, hidden: *mut f32) -> u64 {
    let target = &mut *e.cast::<Mock>();
    target.bad |= target.headless == 0;
    target.profiled += target.profile as u32;
    for j in 0..WINDOW {
        let input = raw.add(j * 3456).cast::<u32>().read_unaligned();
        target.calls.push((WINDOW as u32, j as u32, input, 1));
        *hidden.add(j * 8192) = (input + 1) as f32;
    }
    16
}

// A group commits GROUP known positions and returns no winner.
#[no_mangle]
unsafe extern "C" fn bs_prefill_group(e: *mut c_void, raw: *const u8, hidden: *mut f32) -> u64 {
    let target = &mut *e.cast::<Mock>();
    target.bad |= target.headless == 0;
    target.group_profiled += target.group_profile as u32;
    for j in 0..GROUP {
        let input = raw.add(j * 3456).cast::<u32>().read_unaligned();
        target.calls.push((GROUP as u32, j as u32, input, 1));
        *hidden.add(j * 8192) = (input + 1) as f32;
    }
    100
}

struct Prompted(Vec<Vec<u32>>);

impl Gather for Prompted {
    type Error = ();

    fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), ()> {
        self.0.push(history.to_vec());
        dst[..4].copy_from_slice(&history.last().unwrap().to_ne_bytes());
        Ok(())
    }

    fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), ()> {
        Source.row(token, dst)
    }
}

const PROMPT: [u32; 6] = [SEED, 100, 200, 300, 400, 500];
const PROMPTED: [u32; 9] = [506, 507, 512, 513, 514, 515, 516, 517, 518];

#[test]
fn prompt_prefill_commits_windows_and_primes_the_draft() {
    let (mut target, mut draft) = (Mock::default(), Mock::default());
    let mut gather = Prompted(Vec::new());
    let result = unsafe {
        generate(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                 &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &PROMPT, 9, false)
    }.unwrap();
    // One seed, a full window, then single positions for the prompt tail.
    assert_eq!(target.calls, [(3, 0, 100, 0), (3, 1, 200, 0), (3, 2, 300, 0),
                              (1, 0, 400, 0), (1, 0, 500, 0)]);
    assert_eq!((result.first, target.cursor), (501, 9));
    assert_eq!(result.tokens, PROMPTED);
    assert_eq!(result.steps.iter().map(|s| (s.cursor, s.batch, s.committed)).collect::<Vec<_>>(),
               [(0, 3, 1), (1, 3, 2), (3, 3, 3), (6, 3, 3)]);
    // Draft row q holds the verified state of position q and token q+1.
    // Decoding continues at the position of the last prompt token.
    assert!(!draft.bad);
    assert_eq!(draft.calls, [
        (0, 1, 100, 10), (1, 1, 200, 101), (2, 1, 300, 201), (3, 1, 400, 301), (4, 1, 500, 401),
        (5, 0, 501, 501), (6, 0, 502, -502),
        (6, 0, 506, 506), (7, 0, 507, -507), (7, 1, 507, 507),
        (8, 0, 512, 512), (9, 0, 513, -513), (9, 1, 513, 513), (10, 1, 514, 514),
        (11, 0, 515, 515), (12, 0, 516, -516), (12, 1, 516, 516), (13, 1, 517, 517),
    ]);
    // Every frame sees its causal prefix of prompt and committed tokens.
    let frames = &gather.0;
    assert_eq!(frames.len(), 6 + 4 * 3);
    for (q, history) in frames[..6].iter().enumerate() { assert_eq!(history, &PROMPT[..=q]); }
    assert_eq!(frames[6], [&PROMPT[..], &[501]].concat());
    assert_eq!(frames[8], [&PROMPT[..], &[501, 502, 503]].concat());
    assert_eq!(frames[9], [&PROMPT[..], &[501, 506]].concat());
    assert_eq!(frames[17], [&PROMPT[..], &[501], &PROMPTED[..8]].concat());
    // A prompt that ends on a full window decodes from its last state.
    let (mut target, mut draft) = (Mock::default(), Mock::default());
    let result = unsafe {
        generate(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                 &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &PROMPT[..4], 9, false)
    }.unwrap();
    assert_eq!((result.first, result.tokens[0], target.calls.len()), (301, 306, 3));
    // Its last two draft rows are primed after the first token is known.
    assert!(result.first_token_ns < result.warm_ns);
    assert!(result.draft_ns > 0 && result.late_draft_ns > 0);
    assert!(u128::from(result.draft_ns) <= result.first_token_ns);
    assert_eq!(draft.calls[..5], [(0, 1, 100, 10), (1, 1, 200, 101), (2, 1, 300, 201),
                                  (3, 0, 301, 301), (4, 0, 302, -302)]);
    let empty = unsafe {
        generate(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                 &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &[], 9, false)
    };
    assert!(matches!(empty, Err(Error::InvalidPrompt)));
}

// Three rounds must leave the same calls as one prompt that holds the whole
// conversation, apart from how the inputs are grouped.
#[test]
fn a_conversation_reads_every_position_once() {
    let long: Vec<u32> = (0..40).map(|i| 1000 + 10 * i).collect();
    for (count, order, wide, batched) in [1, 2, 3, 7, 8, 9].into_iter()
        .flat_map(|count| [(count, 0, false, false), (count, 0, true, false), (count, 2, false, false),
                           (count, 2, true, false), (count, 0, true, true), (count, 2, true, true)]) {
        let (mut target, mut draft) = (Mock { headless: 1, any_tail: true, ..Mock::default() }, Mock::default());
        let (mut past, mut history, mut gather) = (Past::default(), Vec::new(), Prompted(Vec::new()));
        for (i, round) in [&PROMPT[..], &[700, 800], &long, &[900], &[800]].into_iter().enumerate() {
            history.extend_from_slice(round);
            let (calls, rows, held) = (target.calls.len(), draft.calls.len(), past.read);
            let run = unsafe {
                resume(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                       &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &history, count, true, &mut past,
                       order, wide, batched)
            }.unwrap();
            assert_eq!((run.first, run.tokens.len()), (round.last().unwrap() + 1, count));
            assert_eq!(past.read, history.len() + count);
            // The last message repeats one token, so its answer repeats an earlier one.
            assert_eq!(run.steps.iter().any(|s| s.copied), i == 4 && order > 0 && count >= 3);
            if i > 0 {
                // The last token of the reply comes first, then the new ones.
                let read: Vec<_> = target.calls[calls..].iter().map(|c| c.2).collect();
                assert_eq!(read, history[held..]);
                // The draft continues with the row of the last held position.
                let (pos, prime, token, _) = draft.calls[rows];
                assert_eq!((pos as usize, prime, token), (held - 1, 1, history[held]));
            }
            history.push(run.first);
            history.extend_from_slice(&run.tokens);
        }
        // Every draft row up to the last held position has its final token.
        assert!(!draft.bad);
        // Batched rows take one submission for each wide window.
        let windows = target.calls.iter().filter(|c| (c.0, c.1) == (WINDOW as u32, 0)).count();
        assert_eq!((windows > 0, draft.windows as usize), (wide, if batched { windows } else { 0 }));
        for at in 0..past.read - 1 {
            let last = draft.calls.iter().rev().find(|c| c.0 as usize == at).unwrap();
            assert_eq!(last.2, history[at + 1], "row {at}, count {count}, order {order}, wide {wide}");
        }
        let stale = unsafe {
            resume(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(), &mut [[0; 3456]; 3],
                   &mut [0; 1280], &mut gather, &history[..past.read], count, true, &mut past, order, wide, batched)
        };
        assert!(matches!(stale, Err(Error::InvalidPrompt)));
    }
}

// Headless windows change neither the tokens nor any draft call. Every
// window that holds the last prompt token keeps its prediction.
#[test]
fn prefill_skips_the_output_head_before_the_last_window() {
    for (len, windows) in [(1, vec![]), (2, vec![(1, 0)]), (4, vec![(3, 0)]), (5, vec![(3, 1), (1, 0)]),
                           (6, vec![(3, 1), (1, 0), (1, 0)]), (7, vec![(3, 1), (3, 0)]),
                           (1000, [vec![(3, 1); 332], vec![(3, 0)]].concat())] {
        let prompt: Vec<u32> = (0..len).map(|i| if i == 0 { SEED } else { 10 * i }).collect();
        let run = |headless| {
            let mut target = Mock { headless: 1, ..Mock::default() };
            let mut draft = Mock::default();
            let result = unsafe {
                generate(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                         &mut [[0; 3456]; 3], &mut [0; 1280], &mut Prompted(Vec::new()), &prompt, 9, headless)
            }.unwrap();
            assert!(!target.bad && !draft.bad);
            let seen: Vec<_> = target.calls.iter().filter(|c| c.1 == 0).map(|c| (c.0, c.3)).collect();
            (seen, (result.first, result.tokens, result.prefill_queue_ns, draft.calls))
        };
        let (seen, short) = run(true);
        assert_eq!(seen, windows);
        assert_eq!(short.0, if len == 1 { 10 } else { prompt[len as usize - 1] + 1 });
        assert_eq!(short.2, 1 + 4 * windows.len() as u64);
        let (seen, full) = run(false);
        assert!(seen.iter().all(|w| w.1 == 0) && seen.len() == windows.len());
        assert_eq!(short, full);
    }
    // The last prediction is still validated, even if nothing is decoded.
    let (mut target, mut draft) = (Mock { headless: 1, ..Mock::default() }, Mock::default());
    let prompt = [SEED, 100, 200, 300, 400, 500, VOCAB - 1];
    let result = unsafe {
        generate(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
                 &mut [[0; 3456]; 3], &mut [0; 1280], &mut Prompted(Vec::new()), &prompt, 0, true)
    };
    assert!(matches!(result, Err(Error::InvalidToken)));
}

// Wide windows change neither the tokens nor any draft call. They stop
// while a position is left, and the B3 lists read the rest of the prompt.
#[test]
fn wide_windows_read_sixteen_positions_before_the_tail() {
    let tail = |headless: usize, single: usize| [vec![(3, 1); headless], vec![(1, 0); single]].concat();
    for (len, wide, rest) in [(1, 0, vec![]), (2, 0, tail(0, 1)), (17, 0, tail(5, 1)), (18, 1, tail(0, 1)),
                              (19, 1, tail(0, 2)), (21, 1, vec![(3, 1), (1, 0)]), (33, 1, tail(5, 1)),
                              (34, 2, tail(0, 1)), (1000, 62, tail(2, 1))] {
        let prompt: Vec<u32> = (0..len).map(|i| if i == 0 { SEED } else { 10 * i }).collect();
        let run = |window: bool, rows: bool| {
            let mut target = Mock { headless: 1, ..Mock::default() };
            let (mut draft, mut gather) = (Mock::default(), Prompted(Vec::new()));
            let (t, d) = (ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast());
            let result = unsafe {
                if window { generate_wide(t, d, &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &prompt, 9, 0, rows) }
                else { generate(t, d, &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &prompt, 9, true) }
            }.unwrap();
            assert!(!target.bad && !draft.bad);
            // Batched rows take one submission for each wide window.
            assert_eq!(draft.windows as usize, if rows { wide } else { 0 });
            // Every frame sees its causal prefix, in a window of any width.
            for (q, history) in gather.0[..len as usize].iter().enumerate() { assert_eq!(history, &prompt[..=q]); }
            let inputs: Vec<_> = target.calls.iter().map(|c| c.2).collect();
            assert_eq!(inputs, prompt[1..]);
            let seen: Vec<_> = target.calls.iter().filter(|c| c.1 == 0).map(|c| (c.0, c.3)).collect();
            (seen, result.prefill_queue_ns, (result.first, result.tokens, draft.calls))
        };
        let (seen, queue, windows) = run(true, false);
        // Batched draft rows leave the same draft calls, in the same order.
        assert!(run(true, true) == (seen.clone(), queue, windows.clone()));
        assert_eq!(seen, [vec![(WINDOW as u32, 1); wide], rest.clone()].concat(), "prompt of {len}");
        assert_eq!(queue, if len == 1 { 1 } else { 1 + 16 * wide as u64 + 4 * rest.len() as u64 });
        let (seen, _, control) = run(false, false);
        assert!(seen.iter().all(|w| w.0 != WINDOW as u32));
        assert_eq!(windows, control);
    }
}

#[test]
fn copies_need_an_earlier_occurrence_with_two_successors() {
    assert_eq!(copied(&[1, 2, 3, 4, 1, 2], 2), Some([3, 4]));
    // The latest occurrence wins, and it may overlap the end.
    assert_eq!(copied(&[1, 2, 3, 4, 1, 2, 5, 6, 1, 2], 2), Some([5, 6]));
    assert_eq!(copied(&[1, 2, 3, 1, 2, 9, 1, 2], 2), Some([9, 1]));
    assert_eq!(copied(&[5, 5], 1), None);
    assert_eq!(copied(&[5, 5, 5], 1), Some([5, 5]));
    // The last successor must already be in the context.
    assert_eq!(copied(&[3, 1, 2, 2], 1), None);
    assert_eq!(copied(&[1, 2, 3, 1, 2], 2), Some([3, 1]));
    assert_eq!(copied(&[1, 2, 1, 2], 2), Some([1, 2]));
    assert_eq!(copied(&[1, 2, 3, 4, 1, 2], 0), None);
    assert_eq!(copied(&[1, 2, 3, 4, 1, 2], 3), None);
    assert_eq!(copied(&[1, 2, 3, 4, 1, 2], usize::MAX), None);
    assert_eq!(copied(&[1], 1), None);
    assert_eq!(copied(&[1, 2, 3, 4, 9, 2], 2), None);
    assert_eq!(copied(&[1, 2, VOCAB, 4, 1, 2], 2), None);
    assert_eq!(copied(&[1, 2, 3, VOCAB, 1, 2], 2), None);
    assert_eq!(copied(&[], 2), None);
    assert_eq!(copied(&[1, 2], 9), None);
}

// A group of 128 positions stands for eight windows (GUI-248): the same
// inputs, first token, tokens and draft rows, with or without batched rows.
#[test]
fn groups_read_128_positions_before_the_windows_and_the_tail() {
    for (len, groups, wide) in [(129, 0, 7), (130, 1, 0), (146, 1, 1), (147, 1, 1), (257, 1, 7), (258, 2, 0),
                                (400, 3, 0), (1000, 7, 6)] {
        let prompt: Vec<u32> = (0..len).map(|i| if i == 0 { SEED } else { 10 * i }).collect();
        let run = |layers: bool, rows: bool| {
            let mut target = Mock { headless: 1, ..Mock::default() };
            let (mut draft, mut gather) = (Mock::default(), Prompted(Vec::new()));
            let (t, d) = (ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast());
            let result = unsafe {
                if layers { generate_layers(t, d, &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &prompt, 9, 0, rows) }
                else { generate_wide(t, d, &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather, &prompt, 9, 0, rows) }
            }.unwrap();
            assert!(!target.bad && !draft.bad);
            // Batched rows take one submission for each window, also inside a group.
            assert_eq!(draft.windows as usize, if rows { 8 * groups + wide } else { 0 });
            for (q, history) in gather.0[..len as usize].iter().enumerate() { assert_eq!(history, &prompt[..=q]); }
            let inputs: Vec<_> = target.calls.iter().map(|c| c.2).collect();
            assert_eq!(inputs, prompt[1..]);
            let count = |width: usize| target.calls.iter().filter(|c| c.0 == width as u32 && c.1 == 0).count();
            assert_eq!((count(GROUP), count(WINDOW)), if layers { (groups, wide) } else { (0, 8 * groups + wide) });
            (result.prefill_queue_ns, (result.first, result.tokens, draft.calls))
        };
        let (queue, windows) = run(false, false);
        for rows in [false, true] {
            let (grouped, layers) = run(true, rows);
            assert_eq!(grouped + 28 * groups as u64, queue, "prompt of {len}");
            assert!(layers == windows, "prompt of {len}");
        }
    }
}

// The prompt misleads the first copy, then holds a stretch of the cycle
// that the draft, which only counts up, cannot cross.
#[test]
fn copied_proposals_keep_the_tokens_and_every_draft_row() {
    let prompt = [SEED, 601, 602, 603, 650, 601, 602, 9, 604, 605, 606, 600, 601, 602];
    let run = |order, count| {
        let mut target = Mock { cyclic: true, ..Mock::default() };
        let mut draft = Mock::default();
        let (mut gather, mut past) = (Prompted(Vec::new()), Past::default());
        let result = unsafe {
            run_inner(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(), &mut [[0; 3456]; 3],
                      &mut [0; 1280], &mut gather, &prompt, count, false, None, Some(&mut past), order, false, false, false)
        }.unwrap();
        assert!(!target.bad && !draft.bad);
        assert_eq!(past.read, prompt.len() + count);
        // The row of each position is what the draft last wrote there: its
        // token and the state that came with it.
        let rows: Vec<_> = (0..(prompt.len() + count - 1) as u32).map(|q| {
            let last = draft.calls.iter().rev().find(|c| c.0 == q).expect("a draft row was never written");
            (last.2, last.3)
        }).collect();
        let drafted = draft.calls.iter().filter(|c| c.1 == 0).count();
        (result, rows, drafted, gather.0)
    };
    for count in [1, 2, 3, 19, 20, 21] {
        let (plain, rows, drafted, _) = run(0, count);
        let serial: Vec<u32> = (0..count as u32).map(|i| 600 + (4 + i) % 7).collect();
        assert_eq!((plain.first, &plain.tokens), (603, &serial));
        assert!(plain.steps.iter().all(|s| !s.copied));
        assert_eq!(drafted, 2 * plain.steps.iter().filter(|s| s.batch == 3).count());
        // Every row holds the token that followed its position and the
        // verified state of that position, never a draft's own state.
        let context = [&prompt[..], &[603], &serial[..]].concat();
        for (q, &(token, state)) in rows.iter().enumerate() {
            assert_eq!(token, context[q + 1], "row {q}, count {count}");
            assert!(state > 0, "row {q}, count {count}");
        }
        for order in [1, 2, 3, 5] {
            let (copy, copy_rows, copy_drafted, frames) = run(order, count);
            assert_eq!((copy.first, &copy.tokens), (plain.first, &plain.tokens), "order {order}, count {count}");
            assert_eq!(copy_rows, rows, "order {order}, count {count}");
            let blocks = |copied| copy.steps.iter().filter(|s| s.batch == 3 && s.copied == copied).count();
            assert_eq!(copy_drafted, 2 * blocks(false));
            assert!(copy.steps.iter().all(|s| s.batch == 3 || !s.copied));
            // Each frame holds the committed context, then this block's proposals.
            let mut frame = frames.len() - copy.steps.iter().map(|s| s.batch).sum::<usize>();
            let mut cursor = 0;
            for s in &copy.steps {
                for j in 0..s.batch {
                    let seen = [&context[..prompt.len() + 1 + cursor], &s.proposals[..j]].concat();
                    assert_eq!(frames[frame], seen, "order {order}, count {count}");
                    frame += 1;
                }
                assert_eq!(s.cursor, cursor);
                assert_eq!(s.winners[..s.committed], copy.tokens[cursor..cursor + s.committed]);
                assert!(s.proposals[..s.committed - 1] == s.winners[..s.committed - 1]);
                cursor += s.committed;
            }
            assert_eq!(cursor, count);
        }
    }
    // With two tokens of context the first copy is wrong, the draft fills
    // in once, and every later block copies the cycle correctly. The last
    // two tokens are single positions.
    let (copy, _, drafted, _) = run(2, 21);
    let trace: Vec<_> = copy.steps.iter().map(|s| (s.cursor, s.copied, s.proposals, s.committed)).collect();
    assert_eq!(trace[..4], [(0, true, [650, 601], 1), (1, false, [605, 606], 3),
                            (4, true, [601, 602], 3), (7, true, [604, 605], 3)]);
    assert!(copy.steps[2..].iter().all(|s| s.batch == 1 || (s.copied && s.committed == 3)));
    assert_eq!((drafted, copy.steps.len()), (2, 9));
}

fn run(target: &mut Mock, draft: &mut Mock) -> Result<Trial, Error<()>> {
    unsafe {
        decode(ptr::from_mut(target).cast(), ptr::from_mut(draft).cast(),
               &mut [[0; 3456]; 3], &mut [0; 1280], &mut Source)
    }
}

#[test]
fn rollback_repair_and_serial_tail() {
    let (mut target, mut draft) = (Mock::default(), Mock::default());
    let result = run(&mut target, &mut draft).unwrap();
    assert_eq!(target.cursor, 64);
    assert!(target.calls.is_empty());
    assert_eq!(result.steps.len(), 23);
    assert_eq!(result.steps.last().unwrap().batch, 1);
    assert_eq!(&result.tokens[..6], &[15, 16, 21, 22, 23, 24]);
    assert_eq!(result.tokens[63], 86);
    assert!(!draft.bad);
    assert_eq!(draft.calls.len(), 85);
    assert_eq!(&draft.calls[..10], &[
        (0, 0, 10, 10), (1, 0, 11, -11),
        (1, 0, 15, 15), (2, 0, 16, -16), (2, 1, 16, 16),
        (3, 0, 21, 21), (4, 0, 22, -22), (4, 1, 22, 22),
        (5, 1, 23, 23), (6, 0, 24, 24),
    ]);
}

#[test]
fn accepted_ingress_rows_match_the_fallback_repair_trace() {
    #[derive(Default)]
    struct Reuse {
        repairs: Vec<u32>,
        reads: usize,
    }
    impl Gather for Reuse {
        type Error = ();
        fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), ()> {
            Source.frame(history, dst)
        }
        fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), ()> {
            self.reads += 1;
            Source.row(token, dst)
        }
        fn verified_row<'a>(&mut self, token: u32, frame: &'a Frame, _scratch: &'a mut Row)
            -> Result<&'a Row, ()>
        {
            assert_eq!(u32::from_ne_bytes(frame[..4].try_into().unwrap()), token);
            self.repairs.push(token);
            Ok(frame[..1280].try_into().unwrap())
        }
    }
    let (mut control_target, mut control_draft) = (Mock::default(), Mock::default());
    let control = run(&mut control_target, &mut control_draft).unwrap();
    let (mut target, mut draft) = (Mock::default(), Mock::default());
    let mut gather = Reuse::default();
    let result = unsafe {
        decode(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
               &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather)
    }.unwrap();
    assert!(control.matches_replay(&result));
    assert_eq!(draft.calls, control_draft.calls);
    assert!(!target.bad && !draft.bad);
    let repairs: Vec<_> = control.steps.iter()
        .flat_map(|s| s.winners[..s.committed - 1].iter().copied()).collect();
    assert_eq!(gather.repairs, repairs);
    assert_eq!(gather.reads + gather.repairs.len(), draft.calls.len());
    assert!(!gather.repairs.is_empty());
}

#[test]
fn staged_proposal_rows_preserve_rejected_and_committed_frames() {
    #[derive(Default)]
    struct Staged {
        pending: Vec<u32>,
        completed: usize,
    }
    impl Gather for Staged {
        type Error = ();
        fn frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), ()> {
            Source.frame(history, dst)
        }
        fn row(&mut self, token: u32, dst: &mut Row) -> Result<(), ()> {
            Source.row(token, dst)
        }
        fn stage_row<'a>(&mut self, token: u32, frame: &'a mut Frame, _scratch: &'a mut Row)
            -> Result<&'a Row, ()>
        {
            let row: &mut Row = (&mut frame[..1280]).try_into().unwrap();
            Source.row(token, row)?;
            self.pending.push(token);
            Ok(row)
        }
        fn finish_staged_frame(&mut self, history: &[u32], dst: &mut Frame) -> Result<(), ()> {
            let token = *history.last().unwrap();
            assert_eq!(self.pending.remove(0), token);
            assert_eq!(u32::from_ne_bytes(dst[..4].try_into().unwrap()), token);
            self.completed += 1;
            Source.frame(history, dst)
        }
    }
    let (mut control_target, mut control_draft) = (Mock::default(), Mock::default());
    let control = run(&mut control_target, &mut control_draft).unwrap();
    let (mut target, mut draft) = (Mock::default(), Mock::default());
    let mut gather = Staged::default();
    let result = unsafe {
        decode(ptr::from_mut(&mut target).cast(), ptr::from_mut(&mut draft).cast(),
               &mut [[0; 3456]; 3], &mut [0; 1280], &mut gather)
    }.unwrap();
    assert!(control.matches_replay(&result));
    assert_eq!(draft.calls, control_draft.calls);
    assert!(!target.bad && !draft.bad);
    assert!(gather.pending.is_empty());
    assert_eq!(gather.completed, control.steps.iter().map(|s| s.batch - 1).sum::<usize>());
    assert!(gather.completed > 0);
}

#[test]
fn rejects_invalid_commit_before_repair() {
    let mut target = Mock { bad: true, ..Mock::default() };
    let mut draft = Mock::default();
    assert!(matches!(run(&mut target, &mut draft), Err(Error::InvalidPrefix)));
    assert_eq!(draft.calls.len(), 2);
}

use engine::{Command, Graph, Session};
use std::sync::atomic::{AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);
// Headless windows of the one test that owns a session.
static SKIPPED: AtomicUsize = AtomicUsize::new(0);
static ARM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[no_mangle]
unsafe extern "C" fn bs_create(_: u32, _: u32, info: *mut u64) -> *mut c_void {
    LIVE.fetch_add(1, Ordering::Relaxed);
    *info = 0x8086;
    Box::into_raw(Box::new(Mock::default())).cast()
}

#[no_mangle]
unsafe extern "C" fn bs_destroy(e: *mut c_void) {
    drop(Box::from_raw(e.cast::<Mock>()));
    LIVE.fetch_sub(1, Ordering::Relaxed);
}

#[no_mangle]
extern "C" fn bs_weight(_: *mut c_void, _: i32, _: u64, _: u64, _: u32,
                        _: u32, _: u32, _: u32) -> u64 {
    987_115_520
}

static CONTEXT: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());
static SPANS: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

#[no_mangle]
unsafe extern "C" fn bs_context(_: *mut c_void, rows: u32, extra: u32) {
    CONTEXT.lock().unwrap().push((rows, extra));
}

#[no_mangle]
unsafe extern "C" fn bs_record(e: *mut c_void, arm: u32, count: u32, program: *const Command) -> u32 {
    (*e.cast::<Mock>()).recorded.push((arm, count));
    for cmd in std::slice::from_raw_parts(program, count as usize) {
        match cmd.op {
            11 => SPANS.lock().unwrap().push((arm, cmd.params[7] - cmd.params[6])),
            12 => SPANS.lock().unwrap().push((arm, cmd.params[3] - cmd.params[2])),
            _ => {}
        }
    }
    40
}

#[no_mangle]
unsafe extern "C" fn bs_record_prefill(e: *mut c_void, arm: u32, keep: u32, count: u32, program: *const Command) -> u32 {
    let m = &mut *e.cast::<Mock>();
    // Long contexts only, once on the narrow list and then once on the
    // attention list, with the same head.
    if CONTEXT.lock().unwrap().is_empty() { return 0; }
    match arm {
        88 if m.headless == 0 => m.headless = keep,
        92 if m.headless == keep && !m.attention_twin => m.attention_twin = true,
        _ => return 0,
    }
    bs_record(e, arm, count, program)
}

#[no_mangle]
unsafe extern "C" fn bs_record_wide(e: *mut c_void, hidden: u32, count: u32, program: *const Command) -> u32 {
    let m = &mut *e.cast::<Mock>();
    // Long contexts only, once, with the rows of the wide program.
    if CONTEXT.lock().unwrap().is_empty() || m.wide != 0 || (*program).op != 17 || (*program).params[0] != hidden {
        return 0;
    }
    m.wide = count;
    40
}

#[no_mangle]
unsafe extern "C" fn bs_record_group(e: *mut c_void, hidden: u32, count: u32, program: *const Command) -> u32 {
    let m = &mut *e.cast::<Mock>();
    // After the wide list, once, with the rows of the group program.
    if m.wide == 0 || m.group != 0 || (*program).op != 17 || (*program).params[0] != hidden { return 0; }
    m.group = count;
    40
}

#[no_mangle]
unsafe extern "C" fn bs_group_profile(e: *mut c_void, on: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= m.group == 0 || on > 1;
    m.group_profile = on == 1;
    if m.group_profile { m.group_profiled = 0; }
}

// Shape class i takes 3i ticks a group in i launches, a group 100 ns.
#[no_mangle]
unsafe extern "C" fn bs_group_profile_read(e: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32 {
    let m = &*e.cast::<Mock>();
    for i in 0..31 {
        *ticks.add(i) = 3 * i as u64 * u64::from(m.group_profiled);
        *launches.add(i) = i as u32;
    }
    *ticks.add(31) = 100 * u64::from(m.group_profiled);
    m.group_profiled
}

// Only after the wide list, with four or eight.
#[no_mangle]
unsafe extern "C" fn bs_item_members(e: *mut c_void, most: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= m.wide == 0 || (most != 4 && most != 8);
    m.item_members = most;
    ITEM_MEMBERS.store(most as usize, Ordering::Relaxed);
}

// Turning the profile on clears its sums.
#[no_mangle]
unsafe extern "C" fn bs_wide_profile(e: *mut c_void, on: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= m.wide == 0 || on > 1;
    m.profile = on == 1;
    if m.profile { m.profiled = 0; }
}

// Shape class i takes 2i ticks a window, and only the even ones launch.
#[no_mangle]
unsafe extern "C" fn bs_wide_shapes_read(e: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32 {
    let m = &*e.cast::<Mock>();
    for i in 0..31 {
        *ticks.add(i) = 2 * i as u64 * u64::from(m.profiled);
        *launches.add(i) = (i % 2 == 0) as u32;
    }
    31
}

#[no_mangle]
unsafe extern "C" fn bs_rows_profile(e: *mut c_void, on: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= !m.rows_list || on > 1;
    m.rows_profile = on == 1;
    if m.rows_profile { m.rows_profiled = 0; }
}

// Command i takes i+1 ticks a window, the stage 13, a window 9 ns.
#[no_mangle]
unsafe extern "C" fn bs_rows_profile_read(e: *mut c_void, ticks: *mut u64) -> u32 {
    let m = &*e.cast::<Mock>();
    for i in 0..13 { *ticks.add(i) = (i as u64 + 1) * u64::from(m.rows_profiled); }
    *ticks.add(13) = 9 * u64::from(m.rows_profiled);
    m.rows_profiled
}

// Turning the block profile on clears its sums.
#[no_mangle]
unsafe extern "C" fn bs_block_profile(e: *mut c_void, mode: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= mode > 2;
    m.block_mode = mode;
    if mode != 0 { m.block_seen = [0; 2]; }
}

// Class i takes i+1 ticks a traced block, in 20+i levels and 40+i launches.
// A traced block takes 7 ns and a plain one 5 ns.
#[no_mangle]
unsafe extern "C" fn bs_block_profile_read(e: *mut c_void, blocks: *mut u32, queue: *mut u64, ticks: *mut u64,
                                           levels: *mut u32, launches: *mut u32) -> u32 {
    let m = &*e.cast::<Mock>();
    for (i, ns) in [7, 5].into_iter().enumerate() {
        *blocks.add(i) = m.block_seen[i];
        *queue.add(i) = ns * u64::from(m.block_seen[i]);
    }
    for i in 0..10 {
        *ticks.add(i) = (i as u64 + 1) * u64::from(m.block_seen[0]);
        *levels.add(i) = 20 + i as u32;
        *launches.add(i) = 40 + i as u32;
    }
    245
}

// Sample i takes 100+i ns with barriers and 10+i ns without.
#[no_mangle]
unsafe extern "C" fn bs_launch_cost(_: *mut c_void, samples: u32, wall: *mut u64, barriers: *mut u32) -> u32 {
    for i in 0..samples as usize {
        *wall.add(i) = 100 + i as u64;
        *wall.add(samples as usize + i) = 10 + i as u64;
    }
    *barriers = 30;
    50
}

// Class i takes i+1 ticks a window and 10+i launches, a window 16 ns.
#[no_mangle]
unsafe extern "C" fn bs_wide_profile_read(e: *mut c_void, ticks: *mut u64, launches: *mut u32) -> u32 {
    let m = &*e.cast::<Mock>();
    for i in 0..6 {
        *ticks.add(i) = (i as u64 + 1) * u64::from(m.profiled);
        *launches.add(i) = 10 + i as u32;
    }
    *ticks.add(6) = 16 * u64::from(m.profiled);
    m.profiled
}

// After the pooled draft lists: 40 and 11 timestamps, and once more for
// the 10 of the query-free prime and the 40 of the step with the attention
// kernels, after the list of each.
#[no_mangle]
unsafe extern "C" fn bs_mtp_record_steps(e: *mut c_void) -> u32 {
    let m = &mut *e.cast::<Mock>();
    let twins = (true, m.kv_prime, m.attention_list);
    if !m.pooled || (m.steps_list && (m.steps_kv, m.steps_attention) == (twins.1, twins.2)) { return 0; }
    (m.steps_list, m.steps_kv, m.steps_attention) = twins;
    51 + 10 * u32::from(m.kv_prime) + 40 * u32::from(m.attention_list)
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_prepare_attention(e: *mut c_void) -> u32 {
    let m = &mut *e.cast::<Mock>();
    m.attention_list = m.pooled;
    if m.pooled { 41 } else { 0 }
}

// Only after a reset of the pooled draft, which turns it off again.
#[no_mangle]
unsafe extern "C" fn bs_mtp_attention(e: *mut c_void, on: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= on != 1 || !m.attention_list || m.attended;
    m.attended = true;
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_step_profile(e: *mut c_void, on: u32, first: u32) {
    let m = &mut *e.cast::<Mock>();
    m.bad |= !m.steps_list || on > 1;
    m.steps_from = (on == 1).then_some(first);
    if on == 1 { m.steps_profiled = [0; 2]; }
}

// Command i of a full step takes i+1 ticks and of a prime 2i+2. A full
// step takes 7 ns and a prime 3 ns.
#[no_mangle]
unsafe extern "C" fn bs_mtp_step_profile_read(e: *mut c_void, steps: *mut u32, ticks: *mut u64) {
    let m = &*e.cast::<Mock>();
    for kind in 0..2 {
        let n = u64::from(m.steps_profiled[kind]);
        *steps.add(kind) = m.steps_profiled[kind];
        for i in 0..41 { *ticks.add(42 * kind + i) = (kind as u64 + 1) * (i as u64 + 1) * n; }
        *ticks.add(42 * kind + 41) = if kind == 0 { 7 } else { 3 } * n;
    }
}

// Once, after the pooled draft lists.
#[no_mangle]
unsafe extern "C" fn bs_mtp_record_rows(e: *mut c_void) -> u32 {
    let m = &mut *e.cast::<Mock>();
    if m.rows_list || !m.pooled { return 0; }
    m.rows_list = true;
    11 * WINDOW as u32
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_record_both(e: *mut c_void, prime: u32, count: u32, _: *const Command) -> u32 {
    (*e.cast::<Mock>()).recorded.push((prime, count));
    count - 1
}

#[no_mangle]
unsafe extern "C" fn bs_reset(e: *mut c_void, _: *const f32, _: usize, arm: u32) {
    ARM.store(arm, Ordering::Relaxed);
    let m = &mut *e.cast::<Mock>();
    m.cursor = 0;
    LAST_TARGET_MODE.store(arm as usize, Ordering::Relaxed);
    let n = if m.headless == 0 { 3 } else { m.headless + 11 };
    let base = [(2, 2), (4, 2), (66, 3), (68, 3), (84, 3), (85, n), (88, n), (90, n), (91, n), (92, n), (86, 3)];
    let extra = m.recorded.strip_prefix(&base[..]);
    m.bad = !matches!(arm,66|68|84|85|86|87|88|89|90|91|92) ||
        !(extra == Some(&[(87, 3), (89, 3)][..]) || (arm != 87 && arm != 89 && extra == Some(&[][..])));
}

static LAST_DRAFT_MODE: AtomicUsize = AtomicUsize::new(0);
static ITEM_MEMBERS: AtomicUsize = AtomicUsize::new(0);
static LAST_TARGET_MODE: AtomicUsize = AtomicUsize::new(0);

#[no_mangle]
unsafe extern "C" fn bs_mtp_prepare_pool(e: *mut c_void) -> usize {
    let m = &mut *e.cast::<Mock>();
    m.pooled = m.recorded == [(0, 41), (1, 12)];
    if m.pooled { 4096 } else { 0 }
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_prepare_kv_prime(e: *mut c_void) -> u32 {
    let m = &mut *e.cast::<Mock>();
    m.kv_prime = m.pooled;
    if m.kv_prime { 10 } else { 0 }
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_reset_mode(e: *mut c_void, _: *const f32, _: usize, quad: u32) {
    let m = &mut *e.cast::<Mock>();
    LAST_DRAFT_MODE.store(quad as usize, Ordering::Relaxed);
    m.attended = false;
    m.bad = !(quad == 1 || (quad == 2 && m.pooled) || (quad == 3 && m.kv_prime)) ||
        m.recorded != [(0, 41), (1, 12)];
}

#[no_mangle]
unsafe extern "C" fn bs_frames(e: *mut c_void, bytes: u32) -> *mut u8 {
    let m = &mut *e.cast::<Mock>();
    if m.bad { return ptr::null_mut(); }
    m.ingress.resize(bytes as usize, 0);
    m.ingress.as_mut_ptr()
}

#[test]
fn session_records_both_widths_resets_and_releases() {
    let file = std::fs::File::open("/dev/null").unwrap();
    let tensor = || gguf::Tensor { kind: 66, offset: 0, bytes: 84, shape: vec![128] };
    let dir = gguf::Directory {
        base: 0, metadata: Default::default(),
        tensors: schedule::HEAD_NAMES.iter().chain(&["weight"]).map(|n| (n.to_string(), tensor())).collect(),
    };
    let commands = [Command::default(); 41];
    let prepare = |fused| unsafe {
        let main = Graph { hidden: 2, winners: 4, weights: &["weight"],
                           initial: &[0.; 16], program: &commands[..2] };
        let mtp = Graph { weights: &["weight"; 20], program: &commands, ..main };
        Session::prepare(&file, &dir, main, mtp, &commands[..3], [&commands[..3]; 2], fused)
    };
    assert!(prepare(39).is_err());
    assert_eq!(LIVE.load(Ordering::Relaxed), 0);
    let mut session = prepare(40).unwrap();
    assert_eq!(session.device[0], 0x8086);
    let (teacher_replay, teacher) = session.teacher(&mut Source).unwrap();
    assert_eq!(teacher[0], 11);
    assert_eq!(teacher[1], 16);
    assert_eq!(teacher[63], teacher_replay.tokens[62]+1);
    let first = session.trial(&mut Source).unwrap();
    assert_eq!(session.prepare_mtp_pool(), 4096);
    let modes = || (LAST_TARGET_MODE.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed));
    let pooled = session.pooled_mtp_trial(&mut Source).unwrap();
    assert_eq!(modes(), (85, 2));
    let control = session.qkv_trial(&mut Source, engine::Qkv::Overlap).unwrap();
    assert_eq!(modes(), (85, 1));
    assert!(pooled.matches_replay(&control));
    let router = session.router_trial(&mut Source).unwrap();
    assert_eq!(modes(), (87, 1));
    let narrow = session.qkv_trial(&mut Source, engine::Qkv::NarrowBlock).unwrap();
    assert_eq!(modes(), (88, 1));
    assert!(narrow.matches_replay(&control));
    let split = session.qkv_trial(&mut Source, engine::Qkv::NarrowSplit).unwrap();
    assert_eq!(modes(), (90, 1));
    assert!(split.matches_replay(&control));
    let prefetch = session.qkv_trial(&mut Source, engine::Qkv::Prefetch).unwrap();
    assert_eq!(modes(), (91, 1));
    assert!(prefetch.matches_replay(&control));
    let attention = session.qkv_trial(&mut Source, engine::Qkv::LongAttention).unwrap();
    assert_eq!(modes(), (92, 1));
    assert!(attention.matches_replay(&control));
    assert!(router.matches_replay(&control));
    use engine::PooledVerifier::{Narrow, NarrowRouter, NarrowSplit, Overlap, Prefetch, Router};
    for (mode, target) in [(Router, 87), (NarrowRouter, 89), (Narrow, 88), (Overlap, 85), (NarrowSplit, 90), (Prefetch, 91), (NarrowRouter, 89)] {
        let run = session.pooled_trial(&mut Source, mode).unwrap();
        assert_eq!(modes(), (target, 2));
        assert!(run.matches_replay(&control));
    }
    session.prepare_mtp_kv_prime().unwrap();
    let pooled_again = session.pooled_trial(&mut Source, Narrow).unwrap();
    assert_eq!(modes(), (88, 2));
    assert!(pooled_again.matches_replay(&control));
    let mut draft_cache = Vec::new();
    assert!(session.draft_cache_matches(&pooled_again, &mut draft_cache).unwrap());
    let last = pooled_again.steps.iter().rev().find(|step| step.batch == 3).unwrap();
    assert_eq!(draft_cache.len(), (last.cursor + last.committed) * 512 * 4 * 2);
    let fast_prime = session.pooled_kv_prime_trial(&mut Source, Narrow).unwrap();
    assert_eq!(modes(), (88, 3));
    assert!(fast_prime.matches_replay(&control));
    assert!(session.draft_cache_matches(&fast_prime, &mut draft_cache).unwrap());
    draft_cache[0] ^= 1;
    assert!(!session.draft_cache_matches(&fast_prime, &mut draft_cache).unwrap());
    let restored = session.qkv_trial(&mut Source, engine::Qkv::Overlap).unwrap();
    assert_eq!(modes(), (85, 1));
    assert!(restored.matches_replay(&control));
    let mut snapshot = Vec::new();
    assert!(session.state_matches(&[(2, 4)], &mut snapshot).unwrap());
    assert_eq!(snapshot, vec![42; 16]);
    snapshot[3] ^= 1;
    assert!(!session.state_matches(&[(2, 4)], &mut snapshot).unwrap());
    assert!(session.state_matches(&[(15, 2)], &mut snapshot).is_err());
    let mut second = session.paired_trial(&mut Source,true).unwrap();
    assert_eq!(first.tokens, second.tokens);
    assert!(second.start_ns >= first.start_ns + first.elapsed_ns as u64);
    for s in &first.steps {
        assert!(s.wall_ns >= u128::from(s.draft_wall_ns + s.gather_ns + s.prime_wall_ns));
    }
    assert!(first.matches_replay(&second));
    second.steps[0].winners[2] += 1;
    assert!(!first.matches_replay(&second));
    second.elapsed_ns = 2_000_000_000;
    assert_eq!(second.tokens_per_second(), Some(32.0));
    drop(session);
    assert_eq!(LIVE.load(Ordering::Relaxed), 0);
    assert!(CONTEXT.lock().unwrap().is_empty() && SPANS.lock().unwrap().is_empty());

    // A long context sizes both engines before recording. The FP32 control
    // doubles the FP16 K/V span of the serial program.
    let kv16 = |span: u32| {
        let mut serial = [Command::default(); 2];
        (serial[0].op, serial[1].op) = (11, 12);
        serial[0].params[6..8].copy_from_slice(&[900, 900 + span]);
        serial[1].params[2..4].copy_from_slice(&[900, 900 + span]);
        serial
    };
    let (serial, short) = (kv16(131 * 256), kv16(16640));
    let overlapped = schedule::head_sample();
    let sized = |apart: &[Command], capacity, extra| unsafe {
        let main = Graph { hidden: 2, winners: 4, weights: &schedule::HEAD_NAMES,
                           initial: &[0.; 16], program: &serial };
        let mtp = Graph { weights: &["weight"; 20], program: &commands, ..main };
        Session::prepare_context(&file, &dir, main, mtp, &commands[..3], [apart, &commands[..3]], 40, capacity, extra)
    };
    let long = |capacity, extra| sized(&overlapped, capacity, extra);
    assert!(long(64, 0).is_err() && long(2049, 0).is_err() && long(65, 1).is_err());
    // An unknown output head stops a long session before any engine exists.
    assert!(sized(&overlapped[..overlapped.len() - 1], 131, 7).is_err());
    assert!(CONTEXT.lock().unwrap().is_empty());
    let mut session = long(131, 7).unwrap();
    assert!(matches!(session.router_trial(&mut Source), Err(Error::InvalidPrompt)));
    assert!(matches!(session.pooled_trial(&mut Source, Router), Err(Error::InvalidPrompt)));
    assert_eq!(*CONTEXT.lock().unwrap(), [(131, 7), (131, 0)]);
    assert_eq!(*SPANS.lock().unwrap(), [(2, 131 * 512), (2, 131 * 512), (4, 131 * 256), (4, 131 * 256)]);
    let run = session.generate(&mut Source, engine::Qkv::Control, &PROMPT, 9).unwrap();
    assert_eq!((run.first, run.tokens.as_slice()), (501, &PROMPTED[..]));
    assert!(run.reset_ns > 0 && run.first_token_ns <= run.warm_ns);
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (66, 1));
    // The prompt has five target lists of queue time 1 or 4 and five draft rows.
    assert_eq!(run.prefill_queue_ns, 1 + 3 * 4);
    assert!(run.draft_ns > 0 && u128::from(run.draft_ns) <= run.first_token_ns);
    assert_eq!(run.late_draft_ns, 0);
    assert_eq!(SKIPPED.swap(0, Ordering::Relaxed), 0);
    // The narrow arm runs the same prompt with one headless window and the pooled draft.
    let skipped = session.generate(&mut Source, engine::Qkv::NarrowBlock, &PROMPT, 9).unwrap();
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (88, 2));
    assert_eq!((skipped.first, &skipped.tokens, skipped.prefill_queue_ns), (run.first, &run.tokens, run.prefill_queue_ns));
    assert_eq!(SKIPPED.swap(0, Ordering::Relaxed), 1);
    // So does the attention arm, on its own headless list.
    let attention = session.generate(&mut Source, engine::Qkv::LongAttention, &PROMPT, 9).unwrap();
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (92, 2));
    assert_eq!((attention.first, &attention.tokens, attention.prefill_queue_ns), (run.first, &run.tokens, run.prefill_queue_ns));
    assert_eq!(SKIPPED.swap(0, Ordering::Relaxed), 1);
    // The wide list is opt-in: recorded once, then selected, on the narrow arm only.
    let mut window = [Command::default(); 3];
    (window[0].op, window[0].params[0]) = (17, 900);
    let long_prompt: Vec<u32> = (0..40).map(|i| if i == 0 { SEED } else { 10 * i }).collect();
    let narrow = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    session.wide = true;
    assert!(matches!(session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9), Err(Error::InvalidPrompt)));
    assert!(unsafe { session.record_wide(901, &window) }.is_err());
    assert!(unsafe { session.record_wide(900, &window[..1]) }.is_err());
    unsafe { session.record_wide(900, &window) }.unwrap();
    assert!(unsafe { session.record_wide(900, &window) }.is_err());
    assert!(matches!(session.generate(&mut Source, engine::Qkv::Control, &long_prompt, 9), Err(Error::InvalidPrompt)));
    let both = session.generate(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (92, 2));
    assert_eq!((both.first, &both.tokens, both.prefill_queue_ns), (narrow.first, &narrow.tokens, 1 + 2 * 16 + 3 * 4));
    let wide = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (88, 2));
    assert_eq!((wide.first, &wide.tokens), (narrow.first, &narrow.tokens));
    // One seed, two windows of 16, two headless windows of three and one position.
    assert_eq!((narrow.prefill_queue_ns, wide.prefill_queue_ns), (1 + 13 * 4, 1 + 2 * 16 + 3 * 4));
    // Batched draft rows are opt-in on top of the wide list and change nothing.
    session.rows = true;
    let batched = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!((batched.first, &batched.tokens, batched.prefill_queue_ns),
               (wide.first, &wide.tokens, wide.prefill_queue_ns));
    // The profile reads the prompt on the twin list, whatever is selected,
    // and leaves the selection and the next run as they were.
    session.wide = false;
    let (read, profile) = session.profile_wide(&mut Source, engine::Qkv::NarrowBlock, &long_prompt).unwrap();
    assert_eq!((read.first, read.tokens.len(), read.prefill_queue_ns), (wide.first, 0, wide.prefill_queue_ns));
    assert_eq!((profile.windows, profile.queue_ns, profile.ticks, profile.launches),
               (2, 32, [2, 4, 6, 8, 10, 12], [10, 11, 12, 13, 14, 15]));
    assert!(!session.wide && session.rows);
    assert_eq!((profile.shape_ticks[30], profile.shape_launches[30], profile.shape_launches[29]), (120, 1, 0));
    // The rows profile reads it with batched draft rows on their twin.
    let (read, rows) = session.profile_rows(&mut Source, engine::Qkv::NarrowBlock, &long_prompt).unwrap();
    assert_eq!((read.first, read.tokens.len(), read.prefill_queue_ns), (wide.first, 0, wide.prefill_queue_ns));
    assert_eq!((rows.windows, rows.queue_ns, rows.ticks[0], rows.ticks[11], rows.stage_ticks), (2, 18, 2, 24, 26));
    assert!(!session.wide && session.rows);
    // The block profile decodes twice on the attention list, first plain
    // and then traced, with the tokens of any other run, and turns itself off.
    let ([plain, traced], blocks) = session.profile_block(&mut Source, &long_prompt, 9).unwrap();
    assert_eq!(ARM.load(Ordering::Relaxed), 92);
    assert_eq!((plain.first, &plain.tokens, traced.first, &traced.tokens),
               (wide.first, &wide.tokens, wide.first, &wide.tokens));
    let seen = plain.steps.iter().filter(|s| s.batch == 3).count() as u32;
    assert!(seen > 0);
    assert_eq!((blocks.blocks, blocks.queue_ns), ([seen; 2], [7 * u64::from(seen), 5 * u64::from(seen)]));
    assert_eq!((blocks.ticks[0], blocks.ticks[9], blocks.levels[9], blocks.launches[0]),
               (u64::from(seen), 10 * u64::from(seen), 29, 40));
    let cost = session.launch_cost();
    assert_eq!((cost.launches, cost.barriers, cost.wall_ns[0].len(), cost.wall_ns[0][10], cost.wall_ns[1][0]),
               (50, 30, 11, 110, 10));
    // The steps profile decodes with the options of the session and counts
    // the draft steps of the decode only, not the rows of the prompt.
    let (traced, steps) = session.profile_steps(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert_eq!((traced.first, &traced.tokens), (wide.first, &wide.tokens));
    let full = traced.steps.iter().filter(|s| !s.copied).map(|s| s.batch as u32 - 1).sum::<u32>();
    let primes = traced.steps.iter().map(|s| s.committed as u32 - 1 + (s.row_ns != 0) as u32).sum::<u32>();
    assert!(full > 0 && primes > 0);
    assert_eq!((steps.steps, steps.queue_ns), ([full, primes], [7 * u64::from(full), 3 * u64::from(primes)]));
    assert_eq!((steps.ticks[0][40], steps.ticks[1][11]), (41 * u64::from(full), 24 * u64::from(primes)));
    // Query-free single primes are opt-in (GUI-165): the draft runs in
    // mode 3, the profile gains their twin, and nothing else changes.
    assert!(!session.query_free());
    session.kv_primes = true;
    let (free, free_steps) = session.profile_steps(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert!(session.query_free());
    assert_eq!((free.first, &free.tokens, free_steps.steps), (wide.first, &wide.tokens, steps.steps));
    assert_eq!(free.steps.iter().map(|s| (s.batch, s.committed, s.copied)).collect::<Vec<_>>(),
               traced.steps.iter().map(|s| (s.batch, s.committed, s.copied)).collect::<Vec<_>>());
    session.kv_primes = false;
    let (again, _) = session.profile_steps(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert!(!session.query_free() && again.tokens == wide.tokens);
    // So are the attention kernels in the full steps, alone or with them.
    session.draft_attention = true;
    let (kernels, kernel_steps) = session.profile_steps(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert!(session.attended() && !session.query_free());
    assert_eq!((kernels.first, &kernels.tokens, kernel_steps.steps), (wide.first, &wide.tokens, steps.steps));
    session.kv_primes = true;
    let both = session.generate(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert!(session.attended() && session.query_free() && both.tokens == wide.tokens);
    (session.kv_primes, session.draft_attention) = (false, false);
    let off = session.generate(&mut Source, engine::Qkv::LongAttention, &long_prompt, 9).unwrap();
    assert!(!session.attended() && !session.query_free() && off.tokens == wide.tokens);
    session.wide = true;
    let after = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!((after.first, &after.tokens, after.prefill_queue_ns), (wide.first, &wide.tokens, wide.prefill_queue_ns));
    // Layer-major groups are opt-in on top of the wide list (GUI-248): a
    // group of 128 positions stands for eight windows and changes nothing.
    let group_prompt: Vec<u32> = (0..130).map(|i| if i == 0 { SEED } else { 10 * i }).collect();
    let eight = session.generate(&mut Source, engine::Qkv::NarrowBlock, &group_prompt, 0).unwrap();
    assert_eq!(eight.prefill_queue_ns, 1 + 8 * 16 + 4);
    session.layers = true;
    assert!(matches!(session.generate(&mut Source, engine::Qkv::NarrowBlock, &group_prompt, 0), Err(Error::InvalidPrompt)));
    assert!(session.profile_layers(&mut Source, engine::Qkv::NarrowBlock, &group_prompt).is_err());
    assert!(unsafe { session.record_layers(901, &window) }.is_err());
    unsafe { session.record_layers(900, &window) }.unwrap();
    assert!(unsafe { session.record_layers(900, &window) }.is_err());
    let grouped = session.generate(&mut Source, engine::Qkv::NarrowBlock, &group_prompt, 0).unwrap();
    assert_eq!((grouped.first, &grouped.tokens, grouped.prefill_queue_ns), (eight.first, &eight.tokens, 1 + 100 + 4));
    // A prompt without a whole group keeps its windows.
    let windowed = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!((windowed.first, &windowed.tokens, windowed.prefill_queue_ns), (wide.first, &wide.tokens, wide.prefill_queue_ns));
    session.wide = false;
    assert!(matches!(session.generate(&mut Source, engine::Qkv::NarrowBlock, &group_prompt, 0), Err(Error::InvalidPrompt)));
    // Its profile reads the prompt on the twin of the group list and
    // leaves the selection as it was.
    session.layers = false;
    let (read, profile) = session.profile_layers(&mut Source, engine::Qkv::NarrowBlock, &group_prompt).unwrap();
    assert_eq!((read.first, read.tokens.len(), read.prefill_queue_ns), (eight.first, 0, grouped.prefill_queue_ns));
    assert_eq!((profile.groups, profile.queue_ns, profile.ticks[30], profile.launches[30]), (1, 100, 90, 30));
    assert!(!session.wide && !session.layers && session.rows);
    // Items of four are opt-in (GUI-248) and change nothing that is read.
    session.items_of_four = true;
    let (four, _) = session.profile_layers(&mut Source, engine::Qkv::NarrowBlock, &group_prompt).unwrap();
    assert_eq!((four.first, four.prefill_queue_ns, ITEM_MEMBERS.load(Ordering::Relaxed)), (read.first, read.prefill_queue_ns, 4));
    session.items_of_four = false;
    session.wide = true;
    let after = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!(ITEM_MEMBERS.load(Ordering::Relaxed), 8);
    assert_eq!((after.first, &after.tokens, after.prefill_queue_ns), (wide.first, &wide.tokens, wide.prefill_queue_ns));
    // Without the wide list they are not used.
    session.wide = false;
    let again = session.generate(&mut Source, engine::Qkv::NarrowBlock, &long_prompt, 9).unwrap();
    assert_eq!(again.prefill_queue_ns, narrow.prefill_queue_ns);
    SKIPPED.store(0, Ordering::Relaxed);
    // The serial reference feeds each winner back through the one-position list.
    assert_eq!(session.reference(&mut Source, &PROMPT, 9).unwrap(), (501..=510).collect::<Vec<_>>());
    assert_eq!(ARM.load(Ordering::Relaxed), 4);
    // Its winner after each prompt prefix is the first token of that prefix.
    let winners = session.serial_winners(&mut Source, &PROMPT, 9).unwrap();
    assert_eq!(winners, [&[10, 101, 201, 301, 401][..], &(501..=510).collect::<Vec<_>>()].concat());
    for n in 1..=PROMPT.len() {
        let run = session.generate(&mut Source, engine::Qkv::NarrowBlock, &PROMPT[..n], 0).unwrap();
        assert_eq!(run.first, winners[n - 1]);
        assert!(run.tokens.is_empty() && run.steps.is_empty());
    }
    assert_eq!(session.reference(&mut Source, &PROMPT[..1], 0).unwrap(), [10]);
    // A conversation resets the engines once and returns its transcript.
    let rounds = [PROMPT.to_vec(), vec![700, 800]];
    let (runs, transcript) = session.chat(&mut Source, engine::Qkv::NarrowBlock, &rounds, 9).unwrap();
    assert_eq!((runs.len(), transcript.len()), (2, 8 + 2 * 10));
    assert_eq!((runs[0].first, &runs[0].tokens[..], runs[1].first), (501, &PROMPTED[..], 801));
    assert_eq!((&transcript[..6], transcript[6], &transcript[16..18]), (&PROMPT[..], 501, &[700, 800][..]));
    assert_eq!((ARM.load(Ordering::Relaxed), LAST_DRAFT_MODE.load(Ordering::Relaxed)), (88, 2));
    for (rounds, count) in [(vec![], 9), (vec![vec![]], 9), (vec![vec![100]], 0), (vec![vec![100; 123]], 9), (vec![vec![100]], usize::MAX)] {
        assert!(matches!(session.chat(&mut Source, engine::Qkv::NarrowBlock, &rounds, count), Err(Error::InvalidPrompt)));
    }
    // The same conversation on the attention arm, with a wide window in its second message.
    let rounds = [PROMPT.to_vec(), long_prompt.clone()];
    let (plain, expected) = session.chat(&mut Source, engine::Qkv::NarrowBlock, &rounds, 9).unwrap();
    session.wide = true;
    let (wide, transcript) = session.chat(&mut Source, engine::Qkv::LongAttention, &rounds, 9).unwrap();
    assert_eq!((transcript, ARM.load(Ordering::Relaxed)), (expected, 92));
    assert_eq!(wide[0].prefill_queue_ns, plain[0].prefill_queue_ns);
    assert!(wide[1].prefill_queue_ns < plain[1].prefill_queue_ns);
    (session.wide, session.rows) = (false, false);
    assert!(matches!(session.chat(&mut Source, engine::Qkv::Control, &rounds, 9), Err(Error::InvalidPrompt)));
    SKIPPED.store(0, Ordering::Relaxed);
    assert!(matches!(session.reference(&mut Source, &[], 9), Err(Error::InvalidPrompt)));
    assert!(matches!(session.reference(&mut Source, &PROMPT, 126), Err(Error::InvalidPrompt)));
    assert!(matches!(session.generate(&mut Source, engine::Qkv::Control, &[], 9), Err(Error::InvalidPrompt)));
    assert!(matches!(session.generate(&mut Source, engine::Qkv::Control, &PROMPT, 126), Err(Error::InvalidPrompt)));
    // The default session keeps the 33280-float FP32 span of TG64.
    SPANS.lock().unwrap().clear();
    let tg64 = unsafe {
        let main = Graph { hidden: 2, winners: 4, weights: &["weight"],
                           initial: &[0.; 16], program: &short };
        let mtp = Graph { weights: &["weight"; 20], program: &commands, ..main };
        Session::prepare(&file, &dir, main, mtp, &commands[..3], [&commands[..3]; 2], 40)
    };
    let mut tg64 = tg64.unwrap();
    assert!(unsafe { tg64.record_wide(900, &window) }.is_err());
    assert!(matches!(tg64.profile_wide(&mut Source, engine::Qkv::NarrowBlock, &PROMPT), Err(Error::InvalidPrompt)));
    assert_eq!(*SPANS.lock().unwrap(), [(2, 33280), (2, 33280), (4, 16640), (4, 16640)]);
    assert_eq!(CONTEXT.lock().unwrap().len(), 2);
    drop((session, tg64));
    assert_eq!(LIVE.load(Ordering::Relaxed), 0);
}

#[no_mangle]
extern "C" fn bs_mtp_cache(_: *mut c_void, plane: u32, rows: u32) -> *const u8 {
    static KEY: [u8; 65 * 512 * 4] = [17; 65 * 512 * 4];
    static VALUE: [u8; 65 * 512 * 4] = [29; 65 * 512 * 4];
    if rows == 0 || rows >= 65 { return ptr::null(); }
    match plane { 0 => KEY.as_ptr(), 1 => VALUE.as_ptr(), _ => ptr::null() }
}

#[no_mangle]
extern "C" fn bs_state(_: *mut c_void, _: u32, _: u32) -> *const u8 {
    static STATE: [u8;64] = [42;64];
    STATE.as_ptr()
}
