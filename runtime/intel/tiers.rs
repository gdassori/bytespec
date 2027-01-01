//! Validate logical-to-physical expert mappings before recording any dispatches.
use super::gguf::Directory;
use std::{fs::File, io, os::unix::fs::FileExt};

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Qwen4 expert tier mapping")
}

pub struct Tier {
    pub suffix: &'static str,
    pub depth: usize,
    pub ids: Vec<f32>,
}

fn validate(ids: &[f32], depth: usize) -> io::Result<()> {
    if depth == 0 || depth > ids.len() { return Err(bad()); }
    let mut seen = vec![false; depth];
    for &value in ids {
        if value == -1. { continue; }
        if value.fract() != 0. || value < 0. || value >= depth as f32 { return Err(bad()); }
        if std::mem::replace(&mut seen[value as usize], true) { return Err(bad()); }
    }
    if seen.contains(&false) { return Err(bad()); }
    Ok(())
}

pub fn load(file: &File, dir: &Directory, layer: usize, down: bool) -> io::Result<Vec<Tier>> {
    let prefix = format!("blk.{layer}.ffn_");
    let stack = if down { "down_exps" } else { "gate_exps" };
    let mapping = if down { "down_map_" } else { "gu_map_" };
    let tensors = &dir.tensors;
    let high = tensors.contains_key(&format!("{prefix}{stack}_hi.weight"));
    let names = ["lo", "hi"].map(|s| format!("{prefix}{mapping}{s}.weight"));
    if names.iter().any(|key| tensors.contains_key(key) != high)
        || (!down && tensors.contains_key(&format!("{prefix}up_exps_hi.weight")) != high)
    {
        return Err(bad());
    }
    if !high {
        return Ok(vec![Tier {
            suffix: ".weight", depth: 256, ids: (0..256).map(|i| i as f32).collect(),
        }]);
    }
    let mut tiers = Vec::new();
    for (suffix, name) in [".weight", "_hi.weight"].into_iter().zip(names) {
        let stack = tensors.get(&format!("{prefix}{stack}{suffix}")).ok_or_else(bad)?;
        let t = tensors.get(&name).ok_or_else(bad)?;
        if stack.shape.len() != 3 || stack.shape[2] > 256 || !matches!(t.kind, 0 | 26)
            || t.shape != [1, 256] || t.bytes != 1024 { return Err(bad()); }
        let depth = stack.shape[2] as usize;
        let mut raw = [0; 1024];
        file.read_exact_at(&mut raw, dir.base.checked_add(t.offset).ok_or_else(bad)?)?;
        let mut ids = Vec::with_capacity(256);
        for bytes in raw.chunks_exact(4) {
            let word = bytes.try_into().map_err(|_| bad())?;
            ids.push(if t.kind == 0 { f32::from_le_bytes(word) } else { i32::from_le_bytes(word) as f32 });
        }
        validate(&ids, depth)?;
        tiers.push(Tier { suffix, depth, ids });
    }
    if tiers[0].ids.iter().zip(&tiers[1].ids).any(|(&a, &b)| (a == -1.) == (b == -1.)) {
        return Err(bad());
    }
    Ok(tiers)
}

#[test]
fn maps_each_physical_expert_once() {
    assert!(validate(&[2., 1., -1., 0.], 3).is_ok());
    for ids in [[0., 0.], [0., -1.], [0., 2.], [0., 0.5], [0., f32::NAN]] {
        assert!(validate(&ids, 2).is_err());
    }
}

#[test]
fn split_experts_require_disjoint_coverage() -> io::Result<()> {
    use super::gguf::Tensor;
    use std::{env, fs, process};
    let path = env::temp_dir().join(format!("b3-tiers-{}", process::id()));
    let file = File::options().create_new(true).read(true).write(true).open(&path)?;
    fs::remove_file(path)?;
    let mut dir = Directory { tensors: Default::default(), metadata: Default::default(), base: 0 };
    for (suffix, map, offset) in [("", "lo", 0), ("_hi", "hi", 1024)] {
        dir.tensors.insert(format!("blk.0.ffn_down_exps{suffix}.weight"), Tensor {
            kind: 8, shape: vec![512, 2048, 128], offset: 0, bytes: 0,
        });
        dir.tensors.insert(format!("blk.0.ffn_down_map_{map}.weight"), Tensor {
            kind: 26, shape: vec![1, 256], offset, bytes: 1024,
        });
        let ids: Vec<_> = (0i32..256).flat_map(|i| {
            let present = (i < 128) == (offset == 0);
            (if present { i % 128 } else { -1 }).to_le_bytes()
        }).collect();
        file.write_all_at(&ids, offset)?;
    }
    let tiers = load(&file, &dir, 0, true)?;
    assert_eq!((tiers[0].ids[127], tiers[1].ids[128]), (127., 0.));
    file.write_all_at(&0i32.to_le_bytes(), 1024)?;
    file.write_all_at(&(-1i32).to_le_bytes(), 1536)?;
    assert!(load(&file, &dir, 0, true).is_err());
    Ok(())
}
