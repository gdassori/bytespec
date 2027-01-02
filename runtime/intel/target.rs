//! Qwen4 target graph. Offsets use FP32 arena elements, not bytes.
use super::{arena::Arena, draft::scalar, engine::Command, gguf::Directory, prism::Basis,
            projection::{Projection, Recorder}, tiers, GROUP, MAX_CONTEXT, SLOTS, VOCAB, WINDOW};
use std::{fs::File, io};

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid fixed B3 target graph")
}

pub struct Target {
    pub arena: Arena,
    pub hidden: u32,
    pub lookup: u32,
    pub winners: u32,
    pub weights: Vec<String>,
    pub serial: Vec<Command>,
    pub triple: Vec<Command>,
    /// The decoder layers for a prompt window of WINDOW positions, without
    /// the output head, and their hidden and n-gram rows. Empty unless
    /// `load_wide` recorded them.
    pub wide: Vec<Command>,
    pub wide_hidden: u32,
    pub wide_lookup: u32,
    /// The same layers for a group of GROUP positions (GUI-248), with rows
    /// and scratch above the position rows. Empty unless `load_layers`
    /// recorded them.
    pub group: Vec<Command>,
    pub group_hidden: u32,
    pub group_lookup: u32,
    /// Scratch for the transforms of the overlapped schedule.
    pub private: u32,
    pub capacity: u32,
    /// attention.indexer.top_k: dense attention is exact up to this context.
    pub top_k: u32,
}

struct Builder<'a> {
    r: Recorder<'a>,
    file: &'a File,
    hidden: u32,
    lookup: u32,
    winners: u32,
    perm: u32,
    eps: u32,
    scale: u32,
    taps: u32,
    width: u32,
    kernel: u32,
    order: u32,
    ple: usize,
    recurrent: Vec<u8>,
    capacity: u32,
}

impl Builder<'_> {
    fn temp(&mut self, width: u32) -> io::Result<u32> {
        self.r.arena.scratch(width as usize, self.r.batch as usize, 1)
    }

    fn vector(&mut self, name: &str, n: u32) -> io::Result<u32> {
        self.r.arena.vector(self.file, self.r.dir, name, n as usize)
    }

    fn op(&mut self, op: u32, x: u32, y: u32, args: &[u32]) {
        let mut cmd = Command { op, x, y, z: 1, ..Command::default() };
        cmd.params[..args.len()].copy_from_slice(args);
        self.r.program.push(cmd);
    }

    // One row per context position. TG64 keeps its 65 rows in place.
    fn rows(&mut self, name: &str, width: u32) -> io::Result<u32> {
        let n = (self.capacity * width) as usize;
        if self.capacity == SLOTS { self.r.arena.state(name, n) } else { self.r.arena.high(name, n) }
    }

    fn dense(&mut self, stem: &str, input: u32, width: u32, rows: u32) -> io::Result<u32> {
        let output = self.temp(rows)?;
        self.r.project(Projection { name: &format!("{stem}.weight"), input, output, width,
            rows, depth: 1, selection: 0, mapping: 0, per_slot: false })?;
        Ok(output)
    }

    fn mix(&mut self, stem: &str, head: bool) -> io::Result<(u32, u32)> {
        let batch = self.r.batch;
        let rows = if head { 256 } else { 260 };
        let flat = self.temp(8192)?;
        let norm = self.vector(&format!("{stem}norm.weight"), 8192)?;
        self.op(0, 4, batch, &[self.hidden, flat, norm, 2048, 4, self.eps]);
        let suffix = if head { "down" } else { "down_inject" };
        let down = self.dense(&format!("{stem}{suffix}"), flat, 8192, rows)?;
        let low = self.temp(256)?;
        self.op(1, 2, batch, &[down, low, 256, rows, 4]);
        let up = self.dense(&format!("{stem}up"), low, 256, 8192)?;
        let x = self.temp(2048)?;
        self.op(2, 16, batch, &[flat, up, x, 2048, 4]);
        Ok((x, down))
    }

    fn inject(&mut self, result: u32, down: u32) {
        self.op(3, 64, self.r.batch, &[self.hidden, result, down, 2048, 4, 256]);
        self.r.arena.recycle();
    }

    fn ple(&mut self, p: &str) -> io::Result<()> {
        let key = self.dense(&format!("{p}key"), self.lookup, 2048, 8192)?;
        let value = self.dense(&format!("{p}value"), self.lookup, 2048, 2048)?;
        let gated = self.temp(8192)?;
        let rows = self.rows("ple", 8192)?;
        let kn = self.vector(&format!("{p}norm_key.weight"), 8192)?;
        let qn = self.vector(&format!("{p}norm_query.weight"), 8192)?;
        let cn = self.vector(&format!("{p}norm_conv.weight"), 8192)?;
        self.op(13, 4, self.r.batch, &[key, self.hidden, value, kn, qn, gated, rows, 2048, 4, self.eps, cn]);
        let conv = self.vector(&format!("{p}conv1d.weight"), 8192 * self.kernel)?;
        self.op(14, 64, self.r.batch, &[self.hidden, gated, rows, conv, 8192, self.kernel, self.order]);
        self.r.arena.recycle();
        Ok(())
    }

    fn attention(&mut self, p: &str, x: u32) -> io::Result<u32> {
        let q = self.dense(&format!("{p}attn_q"), x, 2048, 8192)?;
        let k = self.dense(&format!("{p}attn_k"), x, 2048, 512)?;
        let v = self.dense(&format!("{p}attn_v"), x, 2048, 512)?;
        let keys = self.rows(&format!("{p}keys"), 512)?;
        let values = self.rows(&format!("{p}values"), 512)?;
        let rot = self.temp(4096)?;
        let result = self.temp(4096)?;
        let qn = self.vector(&format!("{p}attn_q_norm.weight"), 256)?;
        let kn = self.vector(&format!("{p}attn_k_norm.weight"), 256)?;
        self.op(11, 18, self.r.batch, &[q,k,v,qn,kn,rot,keys,values,256,16,2,64,1e7f32.to_bits(),self.eps]);
        self.op(12, 16, self.r.batch, &[rot,q,keys,values,result,256,16,2]);
        self.dense(&format!("{p}attn_output"), result, 4096, 2048)
    }

    fn recurrent(&mut self, p: &str, x: u32) -> io::Result<u32> {
        let (w, g, h, taps, batch) = (self.width,self.r.groups,self.r.ssm_heads,self.taps,self.r.batch);
        let inner = h * w;
        let channels = 2 * g * w + inner;
        let combined = self.r.dir.tensors.contains_key(&format!("{p}attn_qkv_gate.weight"));
        let stride = channels + if combined { inner } else { 0 };
        let qname = if combined { "attn_qkv_gate" } else { "attn_qkv" };
        let qkv = self.dense(&format!("{p}{qname}"), x, 2048, stride)?;
        let z = if combined { qkv + channels } else { self.dense(&format!("{p}attn_gate"), x, 2048, inner)? };
        let fused = self.r.dir.tensors.contains_key(&format!("{p}ssm_beta_alpha.weight"));
        let ba = if fused { 2*h } else { h };
        let bname = if fused { "ssm_beta_alpha" } else { "ssm_beta" };
        let beta = self.dense(&format!("{p}{bname}"), x, 2048, ba)?;
        let alpha = if fused { beta + h } else { self.dense(&format!("{p}ssm_alpha"), x, 2048, h)? };
        let conv = self.temp(channels)?;
        let raw = self.temp(inner)?;
        let result = self.temp(inner)?;
        let coeff = self.vector(&format!("{p}ssm_conv1d.weight"), taps * channels)?;
        let ring = self.r.arena.state(&format!("{p}history"), ((taps + super::ROLLBACK - 2) * channels) as usize)?;
        self.op(8, 2*g+h, 1, &[qkv,stride,coeff,ring,conv,w,g,h,taps,batch,self.eps]);
        let rates = self.vector(&format!("{p}ssm_a"), h)?;
        if self.r.arena.initial()[rates as usize..(rates+h) as usize].iter().any(|&v| v > 0.) {
            return Err(bad());
        }
        let bias = self.vector(&format!("{p}ssm_dt.bias"), h)?;
        let memory = self.r.arena.state(&format!("{p}memory"), (super::ROLLBACK * inner * w) as usize)?;
        self.op(9, inner, 1, &[conv,beta,alpha,ba,bias,rates,memory,raw,w,g,h,batch]);
        let norm = self.vector(&format!("{p}ssm_norm.weight"), w)?;
        self.op(10, h, batch, &[raw,z,if combined { stride } else { inner },norm,result,w,h,self.eps]);
        self.dense(&format!("{p}ssm_out"), result, inner, 2048)
    }

    fn expert(&mut self, stem: &str, input: u32, width: u32, rows: u32,
              selection: u32, planes: &[tiers::Tier], per_slot: bool) -> io::Result<u32> {
        let output = self.temp(rows * 8)?;
        for tier in planes {
            let name = format!("{stem}_exps{}", tier.suffix);
            let mapping = self.r.arena.constant(&format!("map/{name}"), &tier.ids)?;
            self.r.project(Projection { name: &name, input, output, width, rows,
                depth: tier.depth as u32, selection, mapping, per_slot })?;
        }
        Ok(output)
    }

    fn ffn(&mut self, i: usize, p: &str, x: u32) -> io::Result<u32> {
        let batch = self.r.batch;
        let logits = self.dense(&format!("{p}gate_inp"), x, 2048, 256)?;
        let selection = self.temp(8)?;
        let mass = self.temp(8)?;
        self.op(5, 1, batch, &[logits,selection,mass,256,8,self.scale]);
        let gu = tiers::load(self.file, self.r.dir, i, false)?;
        let down = tiers::load(self.file, self.r.dir, i, true)?;
        let active = self.temp(4096)?;
        let (gate, up, stride) = if self.r.dir.tensors.contains_key(&format!("{p}gate_up_exps.weight")) {
            if ["gate_exps", "up_exps", "gate_exps_hi"].iter()
                .any(|s| self.r.dir.tensors.contains_key(&format!("{p}{s}.weight"))) { return Err(bad()); }
            let gate = self.expert(&format!("{p}gate_up"), x, 2048, 1024, selection, &gu, false)?;
            (gate, gate+512, 1024)
        } else {
            (self.expert(&format!("{p}gate"), x, 2048, 512, selection, &gu, false)?,
             self.expert(&format!("{p}up"), x, 2048, 512, selection, &gu, false)?, 512)
        };
        self.op(6, 4, batch*8, &[gate,up,active,512,stride]);
        let routed = self.expert(&format!("{p}down"), active, 512, 2048, selection, &down, true)?;
        let gate = self.dense(&format!("{p}gate_shexp"), x, 2048, 512)?;
        let up = self.dense(&format!("{p}up_shexp"), x, 2048, 512)?;
        let common = self.temp(512)?;
        self.op(6, 4, batch, &[gate,up,common,512,512]);
        let y = self.dense(&format!("{p}down_shexp"), common, 512, 2048)?;
        let score = self.dense(&format!("{p}gate_inp_shexp"), x, 2048, 1)?;
        let result = self.temp(2048)?;
        self.op(7, 16, batch, &[routed,mass,y,score,result,2048,8]);
        Ok(result)
    }

    // Without `head` the program ends at the last injection.
    fn record(&mut self, batch: u32, head: bool) -> io::Result<Vec<Command>> {
        self.r.batch = batch;
        for i in 0..40 {
            let p = format!("blk.{i}.");
            if i == self.ple { self.ple(&format!("{p}ple_"))?; }
            let (x, down) = self.mix(&format!("{p}hc_attn_"), false)?;
            let y = if self.recurrent[i] == 1 { self.recurrent(&p, x)? } else { self.attention(&p, x)? };
            self.inject(y, down);
            let (x, down) = self.mix(&format!("{p}hc_ffn_"), false)?;
            let y = self.ffn(i, &format!("{p}ffn_"), x)?;
            self.inject(y, down);
        }
        if !head { return Ok(std::mem::take(&mut self.r.program)); }
        let (x, _) = self.mix("output_hc_", true)?;
        let hi = self.dense("output_hi", x, 2048, 40960)?;
        let lo = self.dense("output_lo", x, 2048, VOCAB-40960)?;
        self.op(15, 256, batch, &[hi,lo,self.perm,self.winners,VOCAB,40960]);
        self.r.arena.recycle();
        Ok(std::mem::take(&mut self.r.program))
    }
}

impl Target {
    pub fn load(file: &File, dir: &Directory, basis: &Basis) -> io::Result<Self> {
        Self::load_context(file, dir, basis, SLOTS)
    }

    /// Record the graph for `capacity` context positions. Attention stays
    /// dense, which is exact only while every position fits the indexer.
    pub fn load_context(file: &File, dir: &Directory, basis: &Basis, capacity: u32) -> io::Result<Self> {
        Self::record(file, dir, basis, capacity, false, false)
    }

    /// As `load_context` for a long context, with a third program for prompt
    /// windows of WINDOW positions. It shares every state and constant, so
    /// the other programs keep their offsets. Its scratch is larger and must
    /// still fit below the states.
    pub fn load_wide(file: &File, dir: &Directory, basis: &Basis, capacity: u32) -> io::Result<Self> {
        if capacity == SLOTS { return Err(bad()); }
        Self::record(file, dir, basis, capacity, true, false)
    }

    /// As `load_wide`, with a fourth program for groups of GROUP positions.
    /// Every operation of a layer then covers the whole group, so the group
    /// passes through the layers in layer-major order. Its rows and scratch
    /// lie above the position rows and add to `Arena::extra`. The other
    /// programs keep their offsets. Not for the eight-position build.
    pub fn load_layers(file: &File, dir: &Directory, basis: &Basis, capacity: u32) -> io::Result<Self> {
        if capacity == SLOTS || cfg!(verify8) { return Err(bad()); }
        Self::record(file, dir, basis, capacity, true, true)
    }

    fn record(file: &File, dir: &Directory, basis: &Basis, capacity: u32, window: bool, layers: bool)
        -> io::Result<Self>
    {
        if !(SLOTS..=MAX_CONTEXT).contains(&capacity) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                format!("context capacity {capacity} is outside {SLOTS}..={MAX_CONTEXT}")));
        }
        let dim = |key: &str, max: u64| -> io::Result<u32> {
            let v = dir.number(&format!("qwen4exp.{key}"))?;
            if v == 0 || v > max { return Err(bad()); }
            Ok(v as u32)
        };
        let width = dim("ssm.state_size",256)?;
        let groups = dim("ssm.group_count",65536)?;
        let heads = dim("ssm.time_step_rank",16384)?;
        let order = dim("ple.ngram_size",8)?;
        let ple = dir.array("qwen4exp.ple.layers",1)?[0];
        let (9, raw) = dir.metadata.get("qwen4exp.attention.recurrent_layers").ok_or_else(bad)?
            else { return Err(bad()); };
        let context = dim("context_length",1<<24)?;
        let top = dim("attention.indexer.top_k",context.into())?;
        eprintln!("qwen4exp.attention.indexer.top_k={top} context_length={context}");
        let ratios = dir.array("qwen4exp.attention.compress_ratios",41)?;
        if raw.len()!=53 || raw[..4]!=7u32.to_le_bytes() || raw[4..12]!=41u64.to_le_bytes()
            || raw[12..].iter().any(|&v| v>1) || raw[52]!=0 || ple>=40 || raw[12+ple as usize]!=1
            || heads%groups!=0 || heads*width!=dim("ssm.inner_size",16384)? || order<2
            || dim("attention.value_length",256)?!=256 || dim("rope.dimension_count",64)?!=64
            || dir.array("qwen4exp.rope.dimension_sections",4)?!=[11,11,10,0]
            || top<SLOTS || ratios[40]==0 || ratios.iter().enumerate().any(|(i,&r)| r!=0 &&
                (raw[12+i]!=0 || !(2..=64).contains(&r) || r!=ratios[40] || top as u64%r!=0))
        { return Err(bad()); }
        if capacity > top {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                "context capacity {capacity} exceeds attention.indexer.top_k {top}: \
                 sparse attention selection is not implemented")));
        }
        let mut arena = Arena::default();
        let hidden = arena.reserve(8192*4)?;
        let lookup = arena.reserve(2048*4)?;
        let winners = arena.reserve(512*super::ROLLBACK as usize)?;
        if dir.tensors.contains_key("output.weight") || ["token_embd.weight","output_hi.weight",
            "output_lo.weight","output_inv_perm"].iter().any(|k| basis.blocks.contains_key(*k))
            || dir.tensors.get("output_lo.weight").ok_or_else(bad)?.kind!=66 { return Err(bad()); }
        let perm = super::draft::permutation(file, dir, &mut arena)?;
        let r = Recorder { dir,basis,arena,weights:vec![],program:vec![],batch:3,ssm_heads:heads,groups };
        let scale = scalar(dir,"expert_weights_scale",Some(1.))?;
        let eps = scalar(dir,"attention.layer_norm_rms_epsilon",None)?;
        if !scale.is_finite() || !eps.is_finite() || eps<=0. { return Err(bad()); }
        let mut b = Builder { r,file,hidden,lookup,winners,perm,eps:eps.to_bits(),
            scale:(if scale==0. {1.} else {scale}).to_bits(), taps:dim("ssm.conv_kernel",64)?,
            width,kernel:dim("ple.conv_kernel",1024)?,order,ple:ple as usize,recurrent:raw[12..].to_vec(),
            capacity };
        let triple = b.record(3, true)?;
        let n = b.r.weights.len();
        let serial = b.record(1, true)?;
        if n!=b.r.weights.len() || n>1024 || serial.len()!=triple.len() { return Err(bad()); }
        let (mut wide, mut wide_hidden, mut wide_lookup) = (Vec::new(), 0, 0);
        if window {
            // Rows above every constant and state of the other programs.
            let (states, used) = (b.r.arena.states().len(), b.r.arena.initial().len());
            // The rows and the scratch of 16 positions need room in the arena.
            let room = |e: io::Error| io::Error::new(e.kind(), format!(
                "the prompt list for {WINDOW} positions does not fit the arena or is not valid: {e}"));
            wide_hidden = b.r.arena.reserve(8192*WINDOW).map_err(room)?;
            wide_lookup = b.r.arena.reserve(2048*WINDOW).map_err(room)?;
            (b.hidden, b.lookup) = (wide_hidden, wide_lookup);
            wide = b.record(WINDOW as u32, cfg!(verify8)).map_err(room)?;
            if n!=b.r.weights.len() || states!=b.r.arena.states().len()
                || b.r.arena.initial().len()!=used+(8192+2048)*WINDOW { return Err(bad()); }
        }
        let (mut group, mut group_hidden, mut group_lookup) = (Vec::new(), 0, 0);
        if layers {
            // Every temporary holds one row per position, so a group needs
            // the scratch of a window eight times, and a margin.
            let (states, scratch) = (b.r.arena.states().len(), b.r.arena.scratch_peak() / WINDOW * GROUP + 65536);
            group_hidden = b.r.arena.high("group/hidden", 8192*GROUP)?;
            group_lookup = b.r.arena.high("group/lookup", 2048*GROUP)?;
            b.r.arena.lift(scratch)?;
            (b.hidden, b.lookup) = (group_hidden, group_lookup);
            group = b.record(GROUP as u32, false)?;
            if n!=b.r.weights.len() || states!=b.r.arena.states().len() || group.len()!=wide.len() {
                return Err(bad());
            }
        }
        let private = b.r.arena.private(super::overlap::PRIVATE as usize)?;
        Ok(Self { arena:b.r.arena, hidden,lookup,winners,weights:b.r.weights,serial,triple,wide,wide_hidden,
                  wide_lookup,group,group_hidden,group_lookup,private,capacity,top_k:top })
    }
}

#[test]
fn records_all_layers_in_both_widths() -> io::Result<()> {
    use super::gguf::Tensor;
    use std::{env, fs, process, os::unix::fs::FileExt};
    let path = env::temp_dir().join(format!("b3-main-{}", process::id()));
    let file = File::options().create_new(true).read(true).write(true).open(&path)?;
    fs::remove_file(path)?;
    let perm: Vec<_> = (0..VOCAB).flat_map(u32::to_le_bytes).collect();
    file.write_all_at(&perm,0)?;
    file.set_len(perm.len() as u64 + 65536)?;
    let mut dir = Directory { tensors: Default::default(), metadata: Default::default(), base: 0 };
    for (key,n) in [
        ("ssm.state_size",16u32),("ssm.group_count",2),("ssm.time_step_rank",4),
        ("ssm.inner_size",64),("ple.ngram_size",2),("context_length",8192),
        ("attention.indexer.top_k",128),("attention.value_length",256),
        ("rope.dimension_count",64),("ssm.conv_kernel",4),("ple.conv_kernel",1),
    ] {
        dir.metadata.insert(format!("qwen4exp.{key}"),(4,n.to_le_bytes().to_vec()));
    }
    dir.metadata.insert("qwen4exp.attention.layer_norm_rms_epsilon".into(),(6,1e-6f32.to_le_bytes().to_vec()));
    let mut rec = vec![0;41];
    rec[0] = 1;
    let mut ratios = vec![2;41];
    ratios[0] = 0;
    for (key,kind,values) in [
        ("attention.recurrent_layers",7u32,rec),("attention.compress_ratios",0,ratios),
        ("ple.layers",0,vec![0]),("rope.dimension_sections",0,vec![11,11,10,0]),
    ] {
        let raw = [kind.to_le_bytes().as_slice(), &(values.len() as u64).to_le_bytes(), &values].concat();
        dir.metadata.insert(format!("qwen4exp.{key}"),(9,raw));
    }
    dir.tensors.insert("output_inv_perm".into(), Tensor {
        kind:26, shape:vec![VOCAB.into()], bytes:perm.len() as u64, offset:0,
    });
    let mut insert = |key: String, shape: Vec<u64>, kind: u32| {
        let n = shape.iter().product::<u64>();
        dir.tensors.insert(key,Tensor { shape,kind,offset:perm.len() as u64,
            bytes:match kind { 66=>n/128*80,68=>n/128*108,_=>n*4 } });
    };
    for i in 0..40 {
        let mut vectors = vec![("hc_attn_norm.weight",8192),("hc_ffn_norm.weight",8192)];
        let mut mats = vec![
            ("hc_attn_down_inject",8192,260),("hc_attn_up",256,8192),
            ("hc_ffn_down_inject",8192,260),("hc_ffn_up",256,8192),
            ("ffn_gate_inp",2048,256),("ffn_gate_shexp",2048,512),
            ("ffn_up_shexp",2048,512),("ffn_down_shexp",512,2048),("ffn_gate_inp_shexp",2048,1),
        ];
        if i==0 {
            vectors.extend([("ple_norm_key.weight",8192),("ple_norm_query.weight",8192),
                ("ple_norm_conv.weight",8192),("ple_conv1d.weight",8192),("ssm_conv1d.weight",512),
                ("ssm_a",4),("ssm_dt.bias",4),("ssm_norm.weight",16)]);
            mats.extend([("ple_key",2048,8192),("ple_value",2048,2048),
                ("attn_qkv_gate",2048,192),("ssm_beta_alpha",2048,8),("ssm_out",64,2048)]);
        } else {
            vectors.extend([("attn_q_norm.weight",256),("attn_k_norm.weight",256)]);
            mats.extend([("attn_q",2048,8192),("attn_k",2048,512),("attn_v",2048,512),("attn_output",4096,2048)]);
        }
        for (key,n) in vectors { insert(format!("blk.{i}.{key}"),vec![n],0); }
        for (key,w,h) in mats { insert(format!("blk.{i}.{key}.weight"),vec![w,h],0); }
        for (key,w,h) in [("gate",2048,512),("up",2048,512),("down",512,2048)] {
            insert(format!("blk.{i}.ffn_{key}_exps.weight"),vec![w,h,256],66);
        }
    }
    insert("output_hc_norm.weight".into(),vec![8192],0);
    insert("output_hc_down.weight".into(),vec![8192,256],0);
    insert("output_hc_up.weight".into(),vec![256,8192],0);
    insert("output_hi.weight".into(),vec![2048,40960],68);
    insert("output_lo.weight".into(),vec![2048,207360],66);
    let g = Target::load(&file,&dir,&Basis::default())?;
    assert_eq!(g.arena.states().len(),81);
    assert_eq!(g.weights.len(),645);
    for (a,b) in g.serial.iter().zip(&g.triple) {
        assert_eq!((a.op,a.weight),(b.op,b.weight));
        if a.op==16 { assert_eq!((a.params[4],b.params[4]),(1,3)); }
    }
    assert_eq!(g.serial.iter().filter(|c| c.op==5).count(),40);
    assert_eq!(g.triple.last().unwrap().op,15);
    assert_eq!((g.capacity,g.arena.extra(),g.top_k),(65,0,128));
    // A long context moves only the PLE and K/V rows, above the base arena.
    let base=g.arena.initial().len();
    let same=Target::load_context(&file,&dir,&Basis::default(),65)?;
    assert_eq!(same.arena.initial(),g.arena.initial());
    let wide=Target::load_context(&file,&dir,&Basis::default(),128)?;
    assert_eq!((wide.capacity,wide.arena.extra()),(128,128*(8192+39*2*512)));
    assert_eq!(wide.arena.states().len(),2);
    assert_eq!(wide.arena.initial().len(),base-65*(8192+39*2*512));
    assert_eq!(wide.serial.len(),g.serial.len());
    let top=66*1024*1024;
    for (list,old) in [(&wide.serial,&g.serial),(&wide.triple,&g.triple)] {
        for (a,b) in list.iter().zip(old) {
            assert_eq!((a.op,a.x,a.y,a.z,a.weight),(b.op,b.x,b.y,b.z,b.weight));
            match a.op {
                11 => assert!(a.params[6]>=top && a.params[7]==a.params[6]+128*512
                              && b.params[7]==b.params[6]+65*512),
                12 => assert!(a.params[2]>=top && a.params[3]==a.params[2]+128*512),
                13|14 => assert_eq!(a.params[if a.op==13 {6} else {2}],top),
                _ => {}
            }
        }
    }
    assert_eq!(wide.serial.iter().filter(|c| c.op==12).count(),39);
    // Nothing the output head writes reaches a later list: those spans are
    // no state, hidden, constant or position row, and both widths write
    // them before reading them. The decoder writes everything else.
    let blocks=g.weights.iter().filter(|n| n.starts_with("blk.") || n.starts_with("output_hc_"))
        .filter(|n| dir.tensors[*n].shape[0]%128==0).map(|n| (n.clone(),128)).collect();
    let rotated=Target::load_context(&file,&dir,&Basis { blocks,..Basis::default() },128)?;
    for (graph,head) in [(&g,&[0,16,1,16,2,16,16,15,18][..]),(&wide,&[0,16,1,16,2,16,16,15,18]),
                         (&rotated,&[0,4,16,1,4,16,2,16,16,15,18])] {
        let wrap=|ops: &[Command], y| {
            let mut first=Command {op:17,x:16,y,z:1,..Command::default()};
            first.params[..2].copy_from_slice(&[graph.hidden,graph.lookup]);
            let mut last=Command {op:18,x:1,y,z:1,..Command::default()};
            last.params[0]=graph.winners;
            [&[first],ops,&[last]].concat()
        };
        let (triple,serial)=(wrap(&graph.triple,3),wrap(&graph.serial,1));
        let names: Vec<_>=graph.weights.iter().map(String::as_str).collect();
        let keep=super::schedule::head(&triple,&names)?;
        assert_eq!(triple[keep..].iter().map(|c| c.op).collect::<Vec<_>>(),head);
        let skipped: Vec<_>=triple[keep..].iter().flat_map(|c| spans(c,graph.capacity).1).collect();
        assert_eq!(skipped.len(),head.len());
        let meet=|a: &(u32,u32),b: &(u32,u32)| a.0<b.0+b.1 && b.0<a.0+a.1;
        let base=graph.arena.initial().len() as u32;
        for s in &skipped {
            assert!(s.0==graph.winners || (s.0>=base && s.0+s.1<=top));
            assert!(!meet(s,&(graph.hidden,3*8192)));
            assert!(graph.arena.states().iter().all(|&(at,n)| !meet(s,&(at,n as u32))));
            for program in [&triple[..],&triple[..keep],&serial] {
                // Parts of the span that this list has not written yet.
                let mut stale=vec![*s];
                for c in program {
                    let (reads,writes)=spans(c,graph.capacity);
                    assert!(reads.iter().all(|r| stale.iter().all(|s| !meet(s,r))), "op {} reads the old head",c.op);
                    for w in writes {
                        stale=stale.iter().flat_map(|&(at,n)| {
                            let (end,stop)=(at+n,w.0+w.1);
                            if !meet(&(at,n),&w) { return vec![(at,n)]; }
                            vec![(at,w.0.saturating_sub(at)),(stop.min(end),end.saturating_sub(stop))]
                        }).filter(|s| s.1!=0).collect();
                    }
                }
            }
        }
        // Every state is written by an operation that is kept.
        for &(at,n) in graph.arena.states() {
            assert!(triple[..keep].iter().any(|c| spans(c,graph.capacity).1.iter().any(|w| meet(w,&(at,n as u32)))));
        }
    }
    // The opt-in program for windows of 16 leaves every other offset alone.
    assert!(Target::load_wide(&file,&dir,&Basis::default(),65).is_err());
    assert!(wide.wide.is_empty() && g.wide.is_empty());
    let window=Target::load_wide(&file,&dir,&Basis::default(),128)?;
    let used=wide.arena.initial().len();
    assert_eq!(window.arena.initial()[..used],*wide.arena.initial());
    assert_eq!((window.wide_hidden as usize,window.wide_lookup as usize),(used,used+16*8192));
    assert_eq!(window.arena.initial().len(),used+16*(8192+2048));
    assert_eq!((window.arena.states(),window.arena.extra(),&window.weights),
               (wide.arena.states(),wide.arena.extra(),&wide.weights));
    let fields=|c: &Command| (c.op,c.x,c.y,c.z,c.weight,c.params);
    for (list,old) in [(&window.serial,&wide.serial),(&window.triple,&wide.triple)] {
        assert!(list.iter().map(fields).eq(old.iter().map(fields)));
    }
    // The same operations as a B3 window up to the last injection, each
    // with 16 positions, and hidden rows of their own.
    let body=window.triple.iter().rposition(|c| c.op==3).unwrap()+1;
    assert_eq!((window.wide.len(),window.wide[body-1].params[0]),(body,window.wide_hidden));
    for (a,b) in window.wide.iter().zip(&window.triple) {
        assert_eq!((a.op,a.x,a.weight,a.y*3,a.z*3),(b.op,b.x,b.weight,b.y*if b.y==1 {3} else {16},
                                                    b.z*if b.z==1 {3} else {16}));
        match a.op {
            16 => assert_eq!((a.params[4],b.params[4]),(16,3)),
            8 => assert_eq!((a.params[9],b.params[9]),(16,3)),
            9 => assert_eq!((a.params[11],b.params[11],a.params[6]),(16,3,b.params[6])),
            11 => assert_eq!(a.params[6..8],b.params[6..8]),
            13 => assert_eq!((a.params[6],a.params[1]),(b.params[6],window.wide_hidden)),
            _ => {}
        }
    }
    // It writes its own rows, the states and scratch between them and the
    // end of the base arena, and reads nothing outside the arena.
    let rows=(window.wide_hidden,16*(8192+2048));
    let (low,meet)=(window.arena.initial().len() as u32,|a: &(u32,u32),b: &(u32,u32)| a.0<b.0+b.1 && b.0<a.0+a.1);
    let inside=|s: &(u32,u32),at: &(u32,u32)| s.0>=at.0 && s.0+s.1<=at.0+at.1;
    for c in &window.wide {
        let (reads,writes)=spans(c,window.capacity);
        assert!(reads.iter().chain(&writes).all(|s| s.0>=2 && (s.0+s.1) as usize<=top as usize+window.arena.extra()));
        assert!(reads.iter().all(|s| !meet(s,&(window.hidden,4*8192))));
        for w in &writes {
            let state=window.arena.states().iter().any(|&(at,n)| inside(w,&(at,n as u32)));
            assert!(state || inside(w,&rows) || w.0>=top || (w.0>=low && w.0+w.1<=top), "op {}",c.op);
        }
    }
    // The group program repeats the window program with 128 positions, on
    // rows and scratch above the position rows. Nothing else moves.
    let layers=Target::load_layers(&file,&dir,&Basis::default(),128)?;
    assert_eq!((layers.arena.initial(),layers.arena.states(),&layers.weights,layers.private),
               (window.arena.initial(),window.arena.states(),&window.weights,window.private));
    for (list,old) in [(&layers.serial,&window.serial),(&layers.triple,&window.triple),(&layers.wide,&window.wide)] {
        assert!(list.iter().map(fields).eq(old.iter().map(fields)));
    }
    let high=top as usize+window.arena.extra();
    assert_eq!((layers.group_hidden as usize,layers.group_lookup as usize),(high,high+128*8192));
    let scratch=layers.arena.extra()-window.arena.extra()-128*(8192+2048);
    // The watermark of `window` includes the private scratch taken last.
    assert_eq!(scratch,(window.arena.scratch_peak()-super::overlap::PRIVATE as usize)/16*128+65536);
    assert_eq!(layers.group.len(),layers.wide.len());
    for (a,b) in layers.group.iter().zip(&layers.wide) {
        assert_eq!((a.op,a.x,a.weight,a.y*if b.y==1 {1} else {16},a.z*if b.z==1 {1} else {16}),
                   (b.op,b.x,b.weight,b.y*if b.y==1 {1} else {128},b.z*if b.z==1 {1} else {128}));
        match a.op {
            16 => assert_eq!((a.params[4],b.params[4]),(128,16)),
            8 => assert_eq!((a.params[9],b.params[9],a.params[3]),(128,16,b.params[3])),
            9 => assert_eq!((a.params[11],b.params[11],a.params[6]),(128,16,b.params[6])),
            11 => assert_eq!(a.params[6..8],b.params[6..8]),
            13 => assert_eq!((a.params[6],a.params[1]),(b.params[6],layers.group_hidden)),
            _ => {}
        }
        // It writes states, its rows and its scratch, and reads nothing
        // of the other programs but states and constants.
        let (reads,writes)=spans(a,layers.capacity);
        assert!(reads.iter().chain(&writes).all(|s| s.0>=2 && (s.0+s.1) as usize<=top as usize+layers.arena.extra()));
        for w in &writes {
            let state=layers.arena.states().iter().any(|&(at,n)| inside(w,&(at,n as u32)));
            assert!(state || w.0>=top, "op {}",a.op);
        }
        assert!(reads.iter().all(|s| (s.0+s.1) as usize<=layers.arena.initial().len() || s.0>=top));
    }
    assert!(Target::load_layers(&file,&dir,&Basis::default(),65).is_err());
    let error=Target::load_context(&file,&dir,&Basis::default(),129).err().unwrap();
    assert!(error.to_string().contains("exceeds attention.indexer.top_k 128"));
    for capacity in [0,64,2049] {
        let error=Target::load_context(&file,&dir,&Basis::default(),capacity).err().unwrap();
        assert!(error.to_string().contains("outside 65..=2048"));
    }
    Ok(())
}

/// Arena spans that an operation of `record` reads and writes, as in ops.cl
/// and io.cl. The expert mapping and the sign vectors are constants.
#[cfg(test)]
#[allow(clippy::type_complexity)]
fn spans(c: &Command, rows: u32) -> (Vec<(u32,u32)>, Vec<(u32,u32)>) {
    let p=&c.params;
    let y=c.y;
    match c.op {
        0 => (vec![(p[0],y*8192),(p[2],8192)],vec![(p[1],y*8192)]),
        1 => (vec![(p[0],y*p[3])],vec![(p[1],y*p[2])]),
        2 => (vec![(p[0],y*8192),(p[1],y*8192)],vec![(p[2],y*2048)]),
        3 => (vec![(p[0],y*8192),(p[1],y*2048),(p[2],y*260)],vec![(p[0],y*8192)]),
        4 => (vec![(p[0],y*p[2])],vec![(p[1],y*p[2])]),
        5 => (vec![(p[0],y*p[3])],vec![(p[1],y*p[4]),(p[2],y*p[4])]),
        6 => (vec![(p[0],(y-1)*p[4]+p[3]),(p[1],(y-1)*p[4]+p[3])],vec![(p[2],y*p[3])]),
        7 => (vec![(p[0],y*8*2048),(p[1],y*8),(p[2],y*2048),(p[3],y)],vec![(p[4],y*2048)]),
        8 => { let n=(2*p[6]+p[7])*p[5];
               (vec![(p[0],(p[9]-1)*p[1]+n),(p[2],p[8]*n),(p[3],(p[8]+2)*n)],
                vec![(p[3],(p[8]+2)*n),(p[4],p[9]*n)]) }
        9 => { let (inner,n)=(p[10]*p[8],p[11]);
               (vec![(p[0],n*(2*p[9]*p[8]+inner)),(p[1],(n-1)*p[3]+p[10]),(p[2],(n-1)*p[3]+p[10]),
                     (p[4],p[10]),(p[5],p[10]),(p[6],4*inner*p[8])],
                vec![(p[6],4*inner*p[8]),(p[7],n*inner)]) }
        10 => { let n=p[5]*p[6];
                (vec![(p[0],y*n),(p[1],(y-1)*p[2]+n),(p[3],p[5])],vec![(p[4],y*n)]) }
        11 => (vec![(p[0],y*8192),(p[1],y*512),(p[2],y*512),(p[3],256),(p[4],256)],
               vec![(p[5],y*4096),(p[6],rows*512),(p[7],rows*512)]),
        12 => (vec![(p[0],y*4096),(p[1],y*8192),(p[2],rows*512),(p[3],rows*512)],vec![(p[4],y*4096)]),
        13 => (vec![(p[0],y*8192),(p[1],y*8192),(p[2],y*2048),(p[3],8192),(p[4],8192),(p[10],8192)],
               vec![(p[5],y*8192),(p[6],rows*8192)]),
        14 => (vec![(p[0],y*8192),(p[1],y*8192),(p[2],rows*8192),(p[3],8192*p[5])],vec![(p[0],y*8192)]),
        15 => (vec![(p[0],y*p[5]),(p[1],y*(p[4]-p[5])),(p[2],p[4])],vec![(p[3],y*512)]),
        16 => { let n=p[4]*p[7].max(1);
                let input=if p[10]==0 {p[4]} else {n};
                let mut reads=vec![(p[0],input*p[2])];
                if p[7]!=0 { reads.push((p[8],n)); }
                (reads,vec![(p[1],n*p[3])]) }
        17 => (vec![],vec![(p[0],y*8192),(p[1],y*2048)]),
        18 => (vec![(p[0],y*512)],vec![(p[0],y*512)]),
        op => panic!("operation {op}"),
    }
}
