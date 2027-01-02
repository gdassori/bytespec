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
    if ops.len() != LAYER.len() || ops.iter().zip(LAYER).any(|(c, want)| (c.op, c.y) != want) {
        return Err(bad());
    }
    let [mut router_in, mut router, selection, groups, mut expert_in, mut expert, activation,
         mut down_in, mut down, mut shared_in, mut gate, mut up, common, mut common_in,
         mut shared_down, mut score_in, mut score, reduce]: [Command; 18] =
        ops.try_into().map_err(|_| bad())?;
    if router.params[0] != router_in.params[1] || expert.params[0] != expert_in.params[1]
        || down.params[0] != down_in.params[1] || gate.params[0] != shared_in.params[1]
        || up.params[0] != shared_in.params[1] || shared_down.params[0] != common_in.params[1]
        || score.params[0] != score_in.params[1] || common_in.params[0] != common.params[2]
        || down_in.params[0] != activation.params[2] { return Err(bad()); }
    up.params[31] = 0;
    for (index, (transform, users)) in [
        (&mut router_in, vec![&mut router]), (&mut expert_in, vec![&mut expert]),
        (&mut shared_in, vec![&mut gate, &mut up]), (&mut score_in, vec![&mut score]),
        (&mut common_in, vec![&mut shared_down]), (&mut down_in, vec![&mut down]),
    ].into_iter().enumerate() {
        let (offset, size) = match index {
            0..=3 => (index as u32 * INPUT, INPUT),
            4 => (4 * INPUT, SHARED),
            _ => (4 * INPUT + SHARED, SLOTS),
        };
        if transform.params[2] * transform.y != size { return Err(bad()); }
        transform.params[1] = base + offset;
        for user in users { user.params[0] = base + offset; }
    }
    let mut inputs = vec![router_in];
    for (transform, users) in [(expert_in, vec![&mut expert]),
                               (shared_in, vec![&mut gate, &mut up]),
                               (score_in, vec![&mut score])] {
        if once && same_transform(&router_in, &Command {
            params: { let mut p = transform.params; p[1] = router_in.params[1]; p }, ..transform }) {
            for user in users { user.params[0] = router_in.params[1]; }
        } else {
            inputs.push(transform);
        }
    }
    level(out, &inputs);
    level(out, &[router, gate, up, score]);
    // Grouping must directly follow the selection it consumes.
    level(out, &[common, selection]);
    level(out, &[groups, common_in]);
    level(out, &[expert, shared_down]);
    level(out, &[activation]);
    level(out, &[down_in]);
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
        let start = i.checked_sub(2).filter(|&s| s >= done).ok_or_else(bad)?;
        let end = start + LAYER.len();
        out.extend_from_slice(&program[done..start]);
        layer(program.get(start..end).ok_or_else(bad)?, base, once, &mut out)?;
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
