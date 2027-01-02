//! Fixed unrotated block 40 graph for the pinned Qwen4 draft.
use super::{arena::Arena, engine::Command, gguf::Directory, MAX_CONTEXT, SLOTS, VOCAB};
use std::{fs::File, io, os::unix::fs::FileExt};

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "incompatible block 40 layout")
}

pub struct Draft {
    pub arena: Arena,
    pub hidden: u32,
    pub winners: u32,
    pub weights: Vec<String>,
    pub program: Vec<Command>,
}

struct Builder<'a> {
    file: &'a File,
    dir: &'a Directory,
    graph: Draft,
    eps: u32,
    scale: u32,
    capacity: usize,
}

impl Builder<'_> {
    fn temp(&mut self, n: u32) -> io::Result<u32> {
        self.graph.arena.scratch(n as usize, 1, 1)
    }

    fn op(&mut self, op: u32, x: u32, y: u32, params: &[u32]) {
        let mut cmd = Command { op, x, y, z: 1, ..Command::default() };
        cmd.params[..params.len()].copy_from_slice(params);
        self.graph.program.push(cmd);
    }

    fn norm(&mut self, stem: &str, count: u32) -> io::Result<u32> {
        let name = format!("blk.40.{stem}.weight");
        let t = self.dir.tensors.get(&name).ok_or_else(bad)?;
        if t.kind != 0 || t.shape != [u64::from(count)] { return Err(bad()); }
        self.graph.arena.vector(self.file, self.dir, &name, count as usize)
    }

    fn project(&mut self, stem: &str, input: u32, width: u32, rows: u32,
               selection: u32, pair: Option<u32>) -> io::Result<u32> {
        let (name, kind) = match stem {
            "output_hi" => ("output_hi.weight".to_owned(), 68),
            "ffn_gate_inp" | "ffn_gate_inp_shexp" => (format!("blk.40.{stem}.weight"), 0),
            _ => (format!("blk.40.{stem}.weight"), 8),
        };
        let t = self.dir.tensors.get(&name).ok_or_else(bad)?;
        let mut shape = vec![u64::from(width), u64::from(rows)];
        let mut mapping = 0;
        let mut active = 0;
        if selection != 0 {
            shape.push(256);
            let ids: Vec<_> = (0..256).map(|i| i as f32).collect();
            mapping = self.graph.arena.constant(&format!("map/{name}"), &ids)?;
            active = 8;
        }
        let mut actual = t.shape.clone();
        if actual.len() > 3 { return Err(bad()); }
        actual.resize(3, 1);
        shape.resize(3, 1);
        if t.kind != kind || actual != shape || t.bytes > u32::MAX as u64 { return Err(bad()); }
        let stride = t.bytes as u32 / rows / if active == 0 { 1 } else { 256 };
        let (output, batch) = match pair {
            Some(y) => (y, 2),
            None => (self.temp(rows * active.max(1))?, 1),
        };
        let index = self.graph.weights.iter().position(|w| w == &name).unwrap_or_else(|| {
            self.graph.weights.push(name);
            self.graph.weights.len() - 1
        });
        let mut cmd = Command { op: 16, x: rows, y: 1, z: 1.max(active * batch),
                                weight: index as u32, ..Command::default() };
        cmd.params[..11].copy_from_slice(&[input, output, width, rows, batch, kind, stride,
            active, selection, mapping, u32::from(stem == "ffn_down_exps")]);
        self.graph.program.push(cmd);
        Ok(output)
    }

    fn dense(&mut self, stem: &str, input: u32, width: u32, rows: u32) -> io::Result<u32> {
        self.project(stem, input, width, rows, 0, None)
    }

    fn mix(&mut self, stem: &str, head: bool) -> io::Result<(u32, u32)> {
        let rows = if head { 256 } else { 260 };
        let flat = self.temp(8192)?;
        let norm = self.norm(&format!("{stem}norm"), 8192)?;
        self.op(0, 4, 1, &[self.graph.hidden, flat, norm, 2048, 4, self.eps]);
        let suffix = if head { "down" } else { "down_inject" };
        let down = self.dense(&format!("{stem}{suffix}"), flat, 8192, rows)?;
        let low = self.temp(256)?;
        self.op(1, 2, 1, &[down, low, 256, rows, 4]);
        let up = self.dense(&format!("{stem}up"), low, 256, 8192)?;
        let x = self.temp(2048)?;
        self.op(2, 16, 1, &[flat, up, x, 2048, 4]);
        Ok((x, down))
    }

    fn inject(&mut self, result: u32, down: u32) {
        self.op(3, 64, 1, &[self.graph.hidden, result, down, 2048, 4, 256]);
        self.graph.arena.recycle();
    }

    fn attention(&mut self) -> io::Result<()> {
        let (x, down) = self.mix("hc_attn_", false)?;
        let q = self.dense("attn_q", x, 2048, 8192)?;
        let k = self.dense("attn_k", x, 2048, 512)?;
        let v = self.dense("attn_v", x, 2048, 512)?;
        let keys = self.graph.arena.state("blk.40.keys", self.capacity * 512)?;
        let values = self.graph.arena.state("blk.40.values", self.capacity * 512)?;
        let rot = self.temp(4096)?;
        let out = self.temp(4096)?;
        let qn = self.norm("attn_q_norm", 256)?;
        let kn = self.norm("attn_k_norm", 256)?;
        self.op(11, 18, 1, &[q, k, v, qn, kn, rot, keys, values, 256, 16, 2, 64,
                              1e7f32.to_bits(), self.eps]);
        self.op(12, 16, 1, &[rot, q, keys, values, out, 256, 16, 2]);
        let result = self.dense("attn_output", out, 4096, 2048)?;
        self.inject(result, down);
        Ok(())
    }

    fn experts(&mut self) -> io::Result<()> {
        let (x, down) = self.mix("hc_ffn_", false)?;
        let logits = self.dense("ffn_gate_inp", x, 2048, 256)?;
        let selection = self.temp(8)?;
        let mass = self.temp(8)?;
        self.op(5, 1, 1, &[logits, selection, mass, 256, 8, self.scale]);
        let active = self.temp(4096)?;
        let gate = self.project("ffn_gate_exps", x, 2048, 512, selection, None)?;
        let up = self.project("ffn_up_exps", x, 2048, 512, selection, None)?;
        self.op(6, 4, 8, &[gate, up, active, 512, 512]);
        let routed = self.project("ffn_down_exps", active, 512, 2048, selection, None)?;
        let gate = self.dense("ffn_gate_shexp", x, 2048, 512)?;
        let up = self.dense("ffn_up_shexp", x, 2048, 512)?;
        let common = self.temp(512)?;
        self.op(6, 4, 1, &[gate, up, common, 512, 512]);
        let shared = self.dense("ffn_down_shexp", common, 512, 2048)?;
        let score = self.dense("ffn_gate_inp_shexp", x, 2048, 1)?;
        let result = self.temp(2048)?;
        self.op(7, 16, 1, &[routed, mass, shared, score, result, 2048, 8]);
        self.inject(result, down);
        Ok(())
    }

    fn record(mut self, perm: u32) -> io::Result<Draft> {
        let hidden = self.graph.hidden;
        let concat = self.temp(16384)?;
        let en = self.norm("nextn.enorm", 2048)?;
        let hn = self.norm("nextn.hnorm", 8192)?;
        self.op(96, 4, 1, &[hidden, concat, en, hn, self.eps]);
        for lane in [0, 2] {
            self.project("nextn.eh_proj", concat + lane * 4096, 4096, 2048, 0,
                         Some(hidden + lane * 2048))?;
        }
        self.graph.arena.recycle();
        self.attention()?;
        self.experts()?;
        let (x, _) = self.mix("nextn.hc_head_", true)?;
        let upper = self.dense("output_hi", x, 2048, 40960)?;
        self.op(15, 256, 1, &[upper, 0, perm, self.graph.winners, VOCAB, 40960, 1]);
        self.op(18, 1, 1, &[self.graph.winners]);
        if self.graph.program.len() != 41 || self.graph.program[11].op != 11
            || self.graph.weights.len() != 20 { return Err(bad()); }
        Ok(self.graph)
    }
}

impl Draft {
    /// Requires the pinned unrotated MTP geometry and RoPE configuration.
    fn build(file: &File, dir: &Directory, epsilon: f32, scale: f32, capacity: u32) -> io::Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0. || !scale.is_finite()
            || !(SLOTS..=MAX_CONTEXT).contains(&capacity) { return Err(bad()); }
        let mut arena = Arena::default();
        let hidden = arena.reserve(8192 * 4)?;
        arena.reserve(2048 * 4)?;
        let winners = arena.reserve(512 * 4)?;
        let perm = permutation(file, dir, &mut arena)?;
        let graph = Self { arena, hidden, winners, weights: Vec::new(), program: Vec::new() };
        Builder { file, dir, graph, eps: epsilon.to_bits(), capacity: capacity as usize,
                  scale: (if scale == 0. { 1. } else { scale }).to_bits() }.record(perm)
    }
}

#[test]
fn block_40_program() -> io::Result<()> {
    use super::gguf::Tensor;
    use std::{env, fs, process};
    let path = env::temp_dir().join(format!("b3-draft-{}", process::id()));
    let file = File::options().create_new(true).read(true).write(true).open(&path)?;
    fs::remove_file(path)?;
    let ids: Vec<_> = (0..VOCAB).flat_map(u32::to_le_bytes).collect();
    file.write_all_at(&ids, 0)?;
    file.set_len(ids.len() as u64 + 32768)?;
    let mut dir = Directory { tensors: Default::default(), metadata: Default::default(), base: 0 };
    dir.tensors.insert("output_inv_perm".into(), Tensor {
        kind: 26, shape: vec![VOCAB as u64], offset: 0, bytes: ids.len() as u64,
    });
    for (stem, n) in [
        ("nextn.enorm", 2048), ("nextn.hnorm", 8192), ("hc_attn_norm", 8192),
        ("hc_ffn_norm", 8192), ("nextn.hc_head_norm", 8192),
        ("attn_q_norm", 256), ("attn_k_norm", 256),
    ] {
        dir.tensors.insert(format!("blk.40.{stem}.weight"), Tensor {
            kind: 0, shape: vec![n], offset: ids.len() as u64, bytes: n * 4,
        });
    }
    for (stem, width, rows) in [
        ("nextn.eh_proj", 4096, 2048), ("hc_attn_down_inject", 8192, 260),
        ("hc_attn_up", 256, 8192), ("attn_q", 2048, 8192), ("attn_k", 2048, 512),
        ("attn_v", 2048, 512), ("attn_output", 4096, 2048),
        ("hc_ffn_down_inject", 8192, 260), ("hc_ffn_up", 256, 8192),
        ("ffn_gate_inp", 2048, 256), ("ffn_gate_exps", 2048, 512),
        ("ffn_up_exps", 2048, 512), ("ffn_down_exps", 512, 2048),
        ("ffn_gate_shexp", 2048, 512), ("ffn_up_shexp", 2048, 512),
        ("ffn_down_shexp", 512, 2048), ("ffn_gate_inp_shexp", 2048, 1),
        ("nextn.hc_head_down", 8192, 256), ("nextn.hc_head_up", 256, 8192),
        ("output_hi", 2048, 40960),
    ] {
        let (key, kind, stride) = if stem == "output_hi" {
            ("output_hi.weight".into(), 68, width / 128 * 108)
        } else if stem.contains("gate_inp") {
            (format!("blk.40.{stem}.weight"), 0, width * 4)
        } else {
            (format!("blk.40.{stem}.weight"), 8, width / 32 * 34)
        };
        let mut shape = vec![width, rows];
        let mut bytes = stride * rows;
        if stem.ends_with("_exps") { shape.push(256); bytes *= 256; }
        dir.tensors.insert(key, Tensor { kind, shape, bytes, offset: 0 });
    }
    for (key, value) in [
        ("block_count", 41u32), ("nextn_predict_layers", 1), ("embedding_length", 2048),
        ("hyper_connection.count", 4), ("hyper_connection.low_rank", 256),
        ("expert_count", 256), ("expert_used_count", 8), ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512), ("attention.head_count", 16),
        ("attention.head_count_kv", 2), ("attention.key_length", 256),
    ] {
        dir.metadata.insert(format!("qwen4exp.{key}"), (4, value.to_le_bytes().to_vec()));
    }
    for (key, value) in [("rope.freq_base", 1e7f32), ("attention.layer_norm_rms_epsilon", 1e-6)] {
        dir.metadata.insert(format!("qwen4exp.{key}"), (6, value.to_le_bytes().to_vec()));
    }
    let g = Draft::load(&file, &dir)?;
    assert_eq!(g.weights[19], "output_hi.weight");
    assert_eq!(g.arena.states().len(), 2);
    assert_eq!(g.program[1].weight, g.program[2].weight);
    assert_eq!(g.program[11].op, 11);
    assert_eq!(g.program[39].params[5], 40960);
    // A prime ends at command 11. Its query projection (8) and the rotated
    // queries of command 11 are scratch that only command 12 reads, after
    // both have run in the same step: the query-free rows may skip them.
    let (q, rot) = (g.program[8].params[1], g.program[11].params[5]);
    assert_eq!((g.program[11].params[0], &g.program[12].params[..2]), (q, &[rot, q][..]));
    let (keys, x) = (g.program[11].params[6], g.program[8].params[0]);
    assert_eq!((g.program[9].params[0], g.program[10].params[0]), (x, x));
    for (at, n) in [(q, 8192), (rot, 4096)] {
        let apart = |s: u32, len: u32| s + len <= at || at + n <= s;
        assert!(apart(x, 2048) && apart(g.program[9].params[1], 512) && apart(g.program[10].params[1], 512));
        assert!(apart(g.hidden, 8192 * 4) && apart(g.winners, 512 * 4) && apart(keys, 2 * 65 * 512));
    }
    // The draft keeps a long context inside its base arena.
    let wide = Draft::load_context(&file, &dir, 1280)?;
    assert_eq!(wide.arena.extra(), 0);
    assert_eq!(wide.arena.states(), &[(g.program[11].params[6], 1280 * 512),
                                      (g.program[11].params[6] + 1280 * 512, 1280 * 512)]);
    assert_eq!(g.arena.states()[1], (g.program[11].params[7], 65 * 512));
    assert_eq!(wide.program[12].params[3], wide.program[11].params[6] + 1280 * 512);
    assert_eq!(wide.program.len(), g.program.len());
    assert!(Draft::load_context(&file, &dir, 64).is_err());
    assert!(Draft::load_context(&file, &dir, 2049).is_err());
    file.write_all_at(&0u32.to_le_bytes(), 4)?;
    assert!(Draft::build(&file, &dir, 1e-6, 1., 65).is_err());
    Ok(())
}

pub(crate) fn scalar(dir: &Directory, name: &str, default: Option<f32>) -> io::Result<f32> {
    let key = format!("qwen4exp.{name}");
    match dir.metadata.get(&key) {
        None => default.ok_or_else(bad),
        Some((6, bytes)) => Ok(f32::from_le_bytes(bytes.as_slice().try_into().map_err(|_| bad())?)),
        Some(_) => Ok(dir.number(&key)? as f32),
    }
}

impl Draft {
    pub fn load(file: &File, dir: &Directory) -> io::Result<Self> {
        Self::load_context(file, dir, SLOTS)
    }

    /// The block 40 cache holds one K/V row per context position.
    pub fn load_context(file: &File, dir: &Directory, capacity: u32) -> io::Result<Self> {
        for (key, expected) in [
            ("block_count", 41), ("nextn_predict_layers", 1), ("embedding_length", 2048),
            ("hyper_connection.count", 4), ("hyper_connection.low_rank", 256),
            ("expert_count", 256), ("expert_used_count", 8), ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512), ("attention.head_count", 16),
            ("attention.head_count_kv", 2), ("attention.key_length", 256),
        ] {
            if dir.number(&format!("qwen4exp.{key}"))? != expected { return Err(bad()); }
        }
        if scalar(dir, "rope.freq_base", None)? != 1e7
            || scalar(dir, "rope.scaling.factor", Some(1.))? != 1.
            || ![0., 1. / 16.].contains(&scalar(dir, "attention.scale", Some(0.))?)
        {
            return Err(bad());
        }
        if let Some((ty, raw)) = dir.metadata.get("qwen4exp.rope.scaling.type") {
            if *ty != 8 || raw != b"\x04\0\0\0\0\0\0\0none" { return Err(bad()); }
        }
        for name in dir.tensors.keys().filter(|k| k.starts_with("blk.40.") || *k == "output_hi.weight") {
            dir.check_rotation(name)?;
        }
        for stem in ["gate_up_exps", "gate_exps_hi", "up_exps_hi", "down_exps_hi"] {
            if dir.tensors.contains_key(&format!("blk.40.ffn_{stem}.weight")) { return Err(bad()); }
        }
        Self::build(file, dir, scalar(dir, "attention.layer_norm_rms_epsilon", None)?,
                    scalar(dir, "expert_weights_scale", Some(1.))?, capacity)
    }
}
pub(crate) fn permutation(file: &File, dir: &Directory, arena: &mut Arena) -> io::Result<u32> {
    let t = dir.tensors.get("output_inv_perm").ok_or_else(bad)?;
    if t.kind != 26 || t.shape != [u64::from(VOCAB)] { return Err(bad()); }
    let mut bytes = vec![0; VOCAB as usize * 4];
    file.read_exact_at(&mut bytes, dir.base.checked_add(t.offset).ok_or_else(bad)?)?;
    let mut seen = vec![false; VOCAB as usize];
    let mut ids = Vec::with_capacity(seen.len());
    for raw in bytes.chunks_exact(4) {
        let id = u32::from_le_bytes(raw.try_into().map_err(|_| bad())?);
        if id >= VOCAB || seen[id as usize] { return Err(bad()); }
        seen[id as usize] = true;
        ids.push(id as f32);
    }
    arena.constant("output_inv_perm", &ids)
}
