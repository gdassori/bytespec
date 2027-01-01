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
    cursor: u32,
    calls: Vec<(u32, u32, u32, i32)>,
    bad: bool,
}

#[no_mangle]
unsafe extern "C" fn bs_step(_: *mut c_void, batch: u32, draft: u32, raw: *const u8,
                             ids: *mut u32, hidden: *mut f32) -> u64 {
    *ids = if (batch, draft, raw.cast::<u32>().read_unaligned()) == (1, u32::MAX, SEED) {
        10
    } else {
        VOCAB
    };
    *hidden = 10.;
    1
}

#[no_mangle]
unsafe extern "C" fn bs_mtp_step(e: *mut c_void, pos: u32, prime: u32, raw: *const u8,
                                 hc: *const f32, id: *mut u32, out: *mut f32) -> u64 {
    let draft = &mut *e.cast::<Mock>();
    let token = raw.cast::<u32>().read_unaligned();
    draft.calls.push((pos, prime, token, *hc as i32));
    if prime == 0 {
        *id = token + 1;
        *out = -(*id as f32);
    } else if !id.is_null() || !out.is_null() {
        draft.bad = true;
    }
    2
}

#[no_mangle]
unsafe extern "C" fn bs_verify4(e: *mut c_void, batch: u32, drafts: *const u32, raw: *const u8,
                                ids: *mut u32, hidden: *mut f32, accepted: *mut u32) -> u64 {
    let target = &mut *e.cast::<Mock>();
    let pos = target.cursor;
    let token = raw.cast::<u32>().read_unaligned();
    let n = match pos {
        0 | 63 => 1,
        1 => 2,
        _ => 3,
    };
    target.bad |= batch != if pos == 63 { 1 } else { 3 };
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
fn rejects_invalid_commit_before_repair() {
    let mut target = Mock { bad: true, ..Mock::default() };
    let mut draft = Mock::default();
    assert!(matches!(run(&mut target, &mut draft), Err(Error::InvalidPrefix)));
    assert_eq!(draft.calls.len(), 2);
}
