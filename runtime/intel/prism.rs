//! Named PRISM input transforms and explicit sign vectors.
use super::{gguf::Directory, model::{integer, string}};
use std::{collections::BTreeMap, io};

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "unsupported PRISM binding")
}

#[derive(Default)]
pub struct Basis {
    pub blocks: BTreeMap<String, u32>,
    pub signs: BTreeMap<usize, Vec<f32>>,
    pub grouped: bool,
}

fn key(name: &str) -> String { format!("prism.hadamard.{name}") }

fn text<'a>(dir: &'a Directory, name: &str) -> io::Result<&'a str> {
    let (8, data) = dir.metadata.get(&key(name)).ok_or_else(bad)? else { return Err(bad()); };
    string(&mut data.as_slice())
}

fn array<'a>(dir: &'a Directory, name: &str) -> io::Result<(u32, usize, &'a [u8])> {
    let (9, data) = dir.metadata.get(&key(name)).ok_or_else(bad)? else { return Err(bad()); };
    let mut bytes = data.as_slice();
    let kind = integer(4, &mut bytes)? as u32;
    let count = integer(10, &mut bytes)?;
    if count > 100_000 { return Err(bad()); }
    Ok((kind, count as usize, bytes))
}

impl Basis {
    pub fn load(dir: &Directory) -> io::Result<Self> {
        let mut basis = Self::default();
        if !dir.metadata.keys().any(|k| k.starts_with("prism.hadamard.")) { return Ok(basis); }
        if dir.number(&key("version"))? != 3 || text(dir, "axis")? != "input-last-dimension"
            || text(dir, "transform")? != "normalized-sylvester-walsh-hadamard"
            || dir.metadata.contains_key(&key("inverse_block_sizes"))
            || (dir.metadata.contains_key(&key("inverse_weight_names"))
                && array(dir, "inverse_weight_names")?.1 != 0)
        {
            return Err(bad());
        }
        let default = dir.number(&key("block_size"))?;
        let (ty, count, mut bytes) = array(dir, "weight_names")?;
        if !default.is_power_of_two() || default > 65536 || ty != 8 || count == 0 {
            return Err(bad());
        }
        let sizes = if dir.metadata.contains_key(&key("block_sizes")) {
            dir.array(&key("block_sizes"), count)?
        } else { vec![0; count] };
        for size in sizes {
            let name = string(&mut bytes)?;
            let block = if size == 0 { default } else { size };
            if name.is_empty() || !block.is_power_of_two() || block > 65536
                || basis.blocks.insert(name.into(), block as u32).is_some()
            {
                return Err(bad());
            }
        }
        match text(dir, "sign_mode")? {
            "identity" => {}
            "explicit" => {
                let widths = array(dir, "sign_widths")?.1;
                let (ty, count, mut bytes) = array(dir, "sign_values")?;
                let n = match ty { 0 | 1 => 1, 2 | 3 => 2, 4 | 5 => 4, 10 | 11 => 8, _ => return Err(bad()) };
                if widths == 0 || bytes.len() != count * n { return Err(bad()); }
                for width in dir.array(&key("sign_widths"), widths)? {
                    if width == 0 || width > (bytes.len() / n) as u64 { return Err(bad()); }
                    let mut signs = Vec::new();
                    for _ in 0..width {
                        if ty % 2 == 1 && bytes[..n].iter().all(|&v| v == 255) {
                            signs.push(-1.);
                            bytes = &bytes[n..];
                        } else if integer(ty, &mut bytes)? == 1 {
                            signs.push(1.);
                        } else { return Err(bad()); }
                    }
                    if basis.signs.insert(width as usize, signs).is_some() { return Err(bad()); }
                }
                if !bytes.is_empty() { return Err(bad()); }
            }
            _ => return Err(bad()),
        }
        if let Some((ty, data)) = dir.metadata.get(&key("gdn_v_grouped")) {
            if *ty != 7 || !matches!(data.as_slice(), [0] | [1]) { return Err(bad()); }
            basis.grouped = data[0] == 1;
        }
        Ok(basis)
    }
}

#[test]
fn explicit_signed_basis() {
    let mut dir = Directory { tensors: Default::default(), metadata: Default::default(), base: 0 };
    let string = |s: &str| [(s.len() as u64).to_le_bytes().as_slice(), s.as_bytes()].concat();
    for (k, v) in [("axis", "input-last-dimension"), ("sign_mode", "explicit"),
                   ("transform", "normalized-sylvester-walsh-hadamard")] {
        dir.metadata.insert(key(k), (8, string(v)));
    }
    for (k, v) in [("version", 3), ("block_size", 2)] {
        dir.metadata.insert(key(k), (0, vec![v]));
    }
    for (k, ty, n, raw) in [("weight_names", 8u32, 1u64, string("w")),
                           ("sign_widths", 0, 1, vec![2]), ("sign_values", 1, 2, vec![255, 1])] {
        let data = [ty.to_le_bytes().as_slice(), &n.to_le_bytes(), &raw].concat();
        dir.metadata.insert(key(k), (9, data));
    }
    let basis = Basis::load(&dir).unwrap();
    assert_eq!(basis.blocks["w"], 2);
    assert_eq!(basis.signs[&2], [-1., 1.]);
    dir.metadata.get_mut(&key("sign_values")).unwrap().1[12] = 0;
    assert!(Basis::load(&dir).is_err());
}
