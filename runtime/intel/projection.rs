//! Record target matrix operations with optional signed input transforms.
use super::{arena::Arena, engine::Command, gguf::Directory, prism::Basis};
use std::io;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid target projection")
}

pub struct Projection<'a> {
    pub name: &'a str,
    pub input: u32,
    pub output: u32,
    pub width: u32,
    pub rows: u32,
    pub depth: u32,
    pub selection: u32,
    pub mapping: u32,
    pub per_slot: bool,
}

pub struct Recorder<'a> {
    pub dir: &'a Directory,
    pub basis: &'a Basis,
    pub arena: Arena,
    pub weights: Vec<String>,
    pub program: Vec<Command>,
    pub batch: u32,
    pub ssm_heads: u32,
    pub groups: u32,
}

impl Recorder<'_> {
    pub fn project(&mut self, p: Projection) -> io::Result<()> {
        let t = self.dir.tensors.get(p.name).ok_or_else(bad)?;
        let mut expected = [1; 3];
        if !(1..=3).contains(&t.shape.len()) { return Err(bad()); }
        expected[..t.shape.len()].copy_from_slice(&t.shape);
        if expected != [p.width, p.rows, p.depth].map(u64::from)
            || !matches!(t.kind, 0 | 1 | 8 | 64 | 66 | 67 | 68)
            || t.bytes > u32::MAX as u64 || expected.contains(&0)
            || !((1..=4).contains(&self.batch) || self.batch as usize == super::WINDOW
                 || self.batch as usize == super::GROUP)
        {
            return Err(bad());
        }
        let mut input = p.input;
        if let Some(&block) = self.basis.blocks.get(p.name) {
            if block == 0 || block > 4096 || p.width % block != 0 { return Err(bad()); }
            let sign = if self.basis.signs.is_empty() { 0 } else {
                let signs = self.basis.signs.get(&(p.width as usize)).ok_or_else(bad)?;
                self.arena.constant(&format!("signs/{}", p.width), signs)?
            };
            let grouped = self.basis.grouped && p.name.ends_with(".ssm_out.weight");
            let (heads, groups) = if grouped { (self.ssm_heads, self.groups) } else { (0, 0) };
            let count = if p.per_slot { 8 } else { 1 };
            let base = self.arena.temporary(p.width as usize, self.batch as usize, count)?;
            let mut transform = Command {
                op: 4, x: p.width / block, y: self.batch * count as u32, z: 1, ..Command::default()
            };
            transform.params[..7].copy_from_slice(&[input, base, p.width, block, sign, heads, groups]);
            self.program.push(transform);
            input = base;
        }
        let active = if p.selection != 0 { 8 } else { 0 };
        let stride = t.bytes as u32 / p.rows / p.depth;
        let index = self.weights.iter().position(|name| name == p.name).unwrap_or_else(|| {
            self.weights.push(p.name.to_owned());
            self.weights.len() - 1
        });
        let mut cmd = Command { op: 16, x: p.rows, y: 1, z: (active * self.batch).max(1),
                                weight: index as u32, ..Command::default() };
        cmd.params[..11].copy_from_slice(&[input, p.output, p.width, p.rows, self.batch,
            t.kind, stride, active, p.selection, p.mapping, u32::from(p.per_slot)]);
        self.program.push(cmd);
        Ok(())
    }
}

#[test]
fn grouped_projection_reuses_scratch_and_matrix_index() -> io::Result<()> {
    use super::gguf::Tensor;
    let name = "blk.0.ssm_out.weight";
    let t = Tensor { kind: 8, shape: vec![128, 32], bytes: 4352, offset: 0 };
    let dir = Directory {
        tensors: [(name.to_owned(), t)].into(), base: 0, metadata: Default::default(),
    };
    let basis = Basis {
        blocks: [(name.to_owned(), 64)].into(),
        signs: [(128, vec![1.; 128])].into(),
        grouped: true,
    };
    let mut r = Recorder {
        dir: &dir, basis: &basis, arena: Arena::default(), weights: Vec::new(), program: Vec::new(),
        batch: 3, ssm_heads: 16, groups: 2,
    };
    for _ in 0..2 {
        r.project(Projection {
            name, input: 200, output: 500, width: 128, rows: 32, depth: 1,
            selection: 0, mapping: 0, per_slot: false,
        })?;
    }
    assert_eq!(r.weights.len(), 1);
    assert_eq!(r.program.len(), 4);
    assert_eq!(&r.program[0].params[2..7], &[128, 64, 2, 16, 2]);
    assert_eq!(r.program[0].params[1], r.program[3].params[0]);
    assert_eq!(r.program[1].params[6], 136);
    Ok(())
}
