//! Overlap the shared expert with the router and the routed experts.
//! Both branches read the same hidden vector and meet only in the reduction.
//! Transform buffers normally share one scratch address, so every transform
//! of this schedule gets a private buffer. target.c checks all joined spans.
use super::engine::Command;
use std::io;

const INPUT: u32 = 3 * 2048;
const SHARED: u32 = 3 * 512;
const SLOTS: u32 = 24 * 512;
/// Floats needed by the private transforms of one layer.
pub const PRIVATE: u32 = 4 * INPUT + SHARED + SLOTS;
/// Recorder hint: launch without a barrier after the previous command.
const JOIN: usize = 29;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "unexpected feed-forward schedule")
}

// Lowered order of one B3 feed-forward layer: operation, then launch width Y.
const LAYER: [(u32, u32); 18] = [
    (4, 3), (16, 1), (5, 3), (93, 1), (4, 3), (89, 1), (6, 24), (4, 24), (16, 1),
    (4, 3), (16, 1), (16, 1), (6, 3), (4, 3), (16, 1), (4, 3), (16, 1), (7, 3),
];

fn same_transform(a: &Command, b: &Command) -> bool {
    (a.x, a.y, a.z, a.params[0]) == (b.x, b.y, b.z, b.params[0]) && a.params[2..] == b.params[2..]
}

fn level(out: &mut Vec<Command>, commands: &[Command]) {
    for (i, mut c) in commands.iter().copied().enumerate() {
        c.params[JOIN] = u32::from(i != 0);
        out.push(c);
    }
}

fn layer(ops: &[Command], base: u32, once: bool, out: &mut Vec<Command>) -> io::Result<()> {
    // PRISM transforms exist only for weights named by the GGUF. Do not
    // synthesize a transform for a projection that consumes x directly.
    let mut layout = [Command::default(); 18];
    let mut stream = ops.iter().peekable();
    for (slot, expected) in layout.iter_mut().zip(LAYER) {
        if expected.0 == 4 && stream.peek().map(|c| c.op) != Some(4) { continue; }
        *slot = *stream.next().ok_or_else(bad)?;
        if (slot.op, slot.y) != expected { return Err(bad()); }
    }
    if stream.next().is_some() { return Err(bad()); }
    let [mut router_in, mut router, selection, groups, mut expert_in, mut expert, activation,
         mut down_in, mut down, mut shared_in, mut gate, mut up, common, mut common_in,
         mut shared_down, mut score_in, mut score, reduce] = layout;
    up.params[31] = 0;
    let x = if router_in.op == 4 { router_in.params[0] } else { router.params[0] };
    let mut inputs: Vec<Command> = Vec::new();
    for (index, (transform, users)) in [
        (&mut router_in, vec![&mut router]), (&mut expert_in, vec![&mut expert]),
        (&mut shared_in, vec![&mut gate, &mut up]), (&mut score_in, vec![&mut score]),
        (&mut common_in, vec![&mut shared_down]), (&mut down_in, vec![&mut down]),
    ].into_iter().enumerate() {
        let (offset, size, src) = match index {
            0..=3 => (index as u32 * INPUT, INPUT, x),
            4 => (4 * INPUT, SHARED, common.params[2]),
            _ => (4 * INPUT + SHARED, SLOTS, activation.params[2]),
        };
        if transform.op == 0 {
            if users.iter().any(|u| u.params[0] != src) { return Err(bad()); }
            continue;
        }
        if transform.params[2].checked_mul(transform.y) != Some(size)
            || transform.params[0] != src
            || users.iter().any(|u| u.params[0] != transform.params[1]) { return Err(bad()); }
        let mut dst = base.checked_add(offset).ok_or_else(bad)?;
        transform.params[1] = dst;
        if index < 4 {
            if let Some(previous) = inputs.iter().find(|p| once && same_transform(p, transform)) {
                dst = previous.params[1];
            } else {
                inputs.push(*transform);
            }
        }
        for user in users { user.params[0] = dst; }
    }
    level(out, &inputs);
    level(out, &[router, gate, up, score]);
    // Grouping must directly follow the selection it consumes.
    level(out, &[common, selection]);
    if common_in.op == 4 { level(out, &[groups, common_in]); }
    else { level(out, &[groups]); }
    level(out, &[expert, shared_down]);
    level(out, &[activation]);
    if down_in.op == 4 { level(out, &[down_in]); }
    level(out, &[down]);
    level(out, &[reduce]);
    Ok(())
}

/// Reorder all feed-forward layers of a lowered B3 program. `base` addresses
/// `PRIVATE` floats that no other command uses. `once` also shares transforms
/// that apply the same signs and block size to the same input.
pub fn overlap(program: &[Command], base: u32, once: bool) -> io::Result<Vec<Command>> {
    let mut out = Vec::with_capacity(program.len());
    let (mut done, mut layers) = (0, 0);
    for (i, _) in program.iter().enumerate().filter(|(_, c)| c.op == 5) {
        let router = i.checked_sub(1).filter(|&r| r >= done).ok_or_else(bad)?;
        let start = if router > done && program[router-1].op == 4 { router-1 } else { router };
        let end = program[start..].iter().take(LAYER.len()).position(|c| c.op == 7)
            .map(|n| start+n+1).ok_or_else(bad)?;
        out.extend_from_slice(&program[done..start]);
        layer(&program[start..end], base, once, &mut out).map_err(|err| {
            eprintln!("FFN layer {layers} layout {:?}", program[start..end].iter()
                .map(|c| (c.op,c.y,c.params[2],c.params[3])).collect::<Vec<_>>());
            err
        })?;
        done = end;
        layers += 1;
    }
    out.extend_from_slice(&program[done..]);
    if layers != 40 { return Err(bad()); }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn sample() -> Vec<Command> {
    let x = 100_000;
    let op = |op, x, y, p: &[u32]| {
        let mut c = Command { op, x, y, z: 1, ..Command::default() };
        c.params[..p.len()].copy_from_slice(p);
        c
    };
    let had = |src, dst, width, y| op(4, width / 128, y, &[src, dst, width, 128, 50]);
    let mat = |src, dst, width, rows| op(16, rows, 1, &[src, dst, width, rows, 3, 66]);
    let mut ops = vec![op(17, 16, 3, &[])];
    for i in 0..40 {
        let mut gu = op(89, 512, 1, &[300_000, 120_000, 2048, 512, 3, 67, 0, 8, 110_000, 2100]);
        gu.z = 24;
        gu.params[13] = 2400;
        gu.params[16] = 140_000;
        let mut down = mat(300_000, 180_000, 512, 2048);
        down.z = 24;
        down.params[7..11].copy_from_slice(&[8, 110_000, 2700, 1]);
        let mut up = mat(300_000, 232_000, 2048, 512);
        up.params[31] = 1;
        ops.extend([
            had(x, 300_000, 2048, 3), mat(300_000, 108_000, 2048, 256),
            op(5, 1, 3, &[108_000, 110_000, 110_100, 256, 8]), op(93, 1, 1, &[110_000, i, 24]),
            had(x, 300_000, 2048, 3), gu, op(6, 4, 24, &[120_000, 140_000, 160_000, 512, 512]),
            had(160_000, 300_000, 512, 24), down,
            had(x, 300_000, 2048, 3), mat(300_000, 230_000, 2048, 512), up,
            op(6, 4, 3, &[230_000, 232_000, 234_000, 512, 512]),
            had(234_000, 300_000, 512, 3), mat(300_000, 236_000, 512, 2048),
            had(x, 300_000, 2048, 3), mat(300_000, 243_000, 2048, 1),
            op(7, 16, 3, &[180_000, 110_100, 236_000, 243_000, 244_000, 2048, 8]),
        ]);
    }
    ops.push(op(18, 1, 3, &[]));
    ops
}

#[test]
fn overlaps_all_layers_with_private_transforms() {
    let program = sample();
    for (once, commands) in [(false, 18), (true, 15)] {
        let out = overlap(&program, 400_000, once).unwrap();
        assert_eq!(out.len(), 2 + 40 * commands);
        let first = &out[1..1 + commands];
        assert_eq!(first.iter().filter(|c| c.params[JOIN] == 0).count(), 9);
        // Every transform result stays in the private range.
        let private = |v: u32| (400_000..400_000 + PRIVATE).contains(&v);
        for c in first {
            if c.op == 4 { assert!(private(c.params[1])); }
            if matches!(c.op, 16 | 89) { assert!(private(c.params[0])); }
            assert_eq!(c.params[31], 0);
        }
        let at = first.iter().position(|c| c.op == 5).unwrap();
        assert_eq!(first[at + 1].op, 93);
        // The same projections write the same outputs as before.
        let outputs = |ops: &[Command]| {
            let mut v: Vec<_> = ops.iter().filter(|c| matches!(c.op, 16 | 89))
                .map(|c| (c.op, c.params[1], c.params[2], c.params[3])).collect();
            v.sort();
            v
        };
        assert_eq!(outputs(first), outputs(&program[1..19]));
    }
}

#[test]
fn keeps_transforms_that_differ_and_rejects_other_layouts() {
    let mut program = sample();
    program[5].params[3] = 256;
    assert_eq!(overlap(&program, 400_000, true).unwrap().len(), 2 + 40 * 15 + 1);
    program[6].params[0] += 1;
    assert!(overlap(&program, 400_000, true).is_err());
    let program = sample();
    assert!(overlap(&program[..program.len() - 30], 400_000, false).is_err());
}

#[test]
fn raw_routers_keep_original_input_and_other_transforms_can_share() {
    let mut program = sample();
    for i in (0..40).rev() {
        let start = 1 + i*18;
        for offset in [15, 0] {
            let input = program.remove(start + offset).params[0];
            program[start + offset].params[0] = input;
        }
    }
    for once in [false, true] {
        let result = overlap(&program, 400_000, once).unwrap();
        assert_eq!(result.len(), 2+40*if once {15} else {16});
        assert_eq!(result.iter().filter(|c| c.op == 16 && c.params[0] == 100_000).count(), 80);
    }
    program[1].params[0] += 1;
    assert!(overlap(&program, 400_000, true).is_err());
}
