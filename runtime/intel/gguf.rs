//! Bounded GGUF v3 inventory for the Intel Qwen4 loader.
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};

const CAP: u64 = 128 << 20;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GGUF v3 directory")
}

pub struct Tensor {
    pub shape: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

pub struct Directory {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, (u32, Vec<u8>)>,
    pub base: u64,
}

fn block(kind: u32) -> io::Result<(u64, u64)> {
    Ok(match kind {
        0 | 26 => (1, 4), 1 | 25 | 30 => (1, 2),
        2 => (32, 18), 3 => (32, 20), 6 => (32, 22), 7 => (32, 24),
        8 => (32, 34), 9 => (32, 36), 10 => (256, 84), 11 => (256, 110),
        12 => (256, 144), 13 => (256, 176), 14 => (256, 210), 15 => (256, 292),
        16 => (256, 66), 17 => (256, 74), 18 => (256, 98), 19 => (256, 50),
        20 => (32, 18), 21 => (256, 110), 22 => (256, 82), 23 => (256, 136),
        24 | 43 => (1, 1), 27 | 28 => (1, 8), 29 => (256, 56),
        34 => (256, 54), 35 => (256, 66), 39 => (32, 17), 40 => (64, 36),
        41 => (128, 18), 42 => (64, 18), 60 => (64, 24), 63 => (128, 28),
        64 => (128, 40), 65 => (128, 54), 66 => (128, 80), 67 => (512, 108),
        68 => (128, 108), 69 => (128, 30),
        _ => return Err(bad()),
    })
}

fn word<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn u32le(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(word(r)?))
}

fn u64le(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(word(r)?))
}

fn name(r: &mut impl Read) -> io::Result<String> {
    let n = u64le(r)?;
    if n > 4096 { return Err(bad()); }
    let mut bytes = vec![0; n as usize];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|_| bad())
}

fn value(r: &mut impl Read, kind: u32, keep: bool) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let (ty, count) = if kind == 9 {
        let ty = u32le(r)?;
        let count = u64le(r)?;
        if count > if keep { 100_000 } else { 2_000_000 } { return Err(bad()); }
        if keep {
            bytes.extend(ty.to_le_bytes());
            bytes.extend(count.to_le_bytes());
        }
        (ty, count)
    } else { (kind, 1) };
    let width = match ty {
        0 | 1 | 7 => 1, 2 | 3 => 2, 4..=6 => 4, 10..=12 => 8, 8 => 0,
        _ => return Err(bad()),
    };
    for _ in 0..if ty == 8 { count } else { 1 } {
        let n = if ty == 8 {
            let len = u64le(r)?;
            if len > if keep { 4096 } else { 16 << 20 } { return Err(bad()); }
            if keep { bytes.extend(len.to_le_bytes()); }
            len
        } else { width * count };
        if keep {
            let start = bytes.len();
            bytes.resize(start + n as usize, 0);
            r.read_exact(&mut bytes[start..])?;
        } else if io::copy(&mut r.take(n), &mut io::sink())? != n {
            return Err(bad());
        }
    }
    Ok(bytes)
}

impl Directory {
    /// Read from offset zero of a buffered source, without loading tensor data.
    pub fn read(source: impl Read, file_size: u64) -> io::Result<Self> {
        let cap = CAP.min(file_size);
        let mut r = source.take(cap);
        if word::<4>(&mut r)? != *b"GGUF" || u32le(&mut r)? != 3 { return Err(bad()); }
        let nt = u64le(&mut r)?;
        let nf = u64le(&mut r)?;
        if !(1..=20000).contains(&nt) || nf > 20000 { return Err(bad()); }
        let mut seen = BTreeSet::new();
        let mut metadata = BTreeMap::new();
        for _ in 0..nf {
            let key = name(&mut r)?;
            if !seen.insert(key.clone()) { return Err(bad()); }
            let ty = u32le(&mut r)?;
            let keep = key.starts_with("qwen4exp.") || key.starts_with("prism.hadamard.")
                || matches!(key.as_str(), "general.alignment" | "general.architecture"
                    | "split.no" | "split.count");
            let raw = value(&mut r, ty, keep)?;
            if keep { metadata.insert(key, (ty, raw)); }
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some((4, data)) => u64::from(u32le(&mut data.as_slice())?),
            _ => return Err(bad()),
        };
        if !alignment.is_power_of_two() || alignment > 4096 { return Err(bad()); }
        let mut tensors = BTreeMap::new();
        let mut spans = Vec::new();
        for _ in 0..nt {
            let key = name(&mut r)?;
            let rank = u32le(&mut r)?;
            if key.is_empty() || !(1..=4).contains(&rank) { return Err(bad()); }
            let shape = (0..rank).map(|_| u64le(&mut r)).collect::<io::Result<Vec<_>>>()?;
            let kind = u32le(&mut r)?;
            let offset = u64le(&mut r)?;
            let (elements, size) = block(kind)?;
            if offset % alignment != 0 || shape.contains(&0) || shape[0] % elements != 0 {
                return Err(bad());
            }
            let bytes = shape[1..].iter().try_fold(shape[0] / elements, |n, &d| n.checked_mul(d))
                .and_then(|n| n.checked_mul(size)).ok_or_else(bad)?;
            spans.push((offset, offset.checked_add(bytes).ok_or_else(bad)?));
            if tensors.insert(key, Tensor { shape, kind, offset, bytes }).is_some() {
                return Err(bad());
            }
        }
        let base = (cap - r.limit()).next_multiple_of(alignment);
        let available = file_size.checked_sub(base).ok_or_else(bad)?;
        spans.sort_unstable();
        let mut last = 0;
        for (start, end) in spans {
            if start < last || end > available { return Err(bad()); }
            last = end;
        }
        Ok(Self { tensors, metadata, base })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(offset: u64) -> Vec<u8> {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(8u64.to_le_bytes());
        data.extend(b"split.no");
        data.extend(2u32.to_le_bytes());
        data.extend(1u16.to_le_bytes());
        for (key, pos) in [(b'a', 0), (b'b', offset)] {
            data.extend(1u64.to_le_bytes());
            data.push(key);
            data.extend(1u32.to_le_bytes());
            data.extend(2048u64.to_le_bytes());
            data.extend(66u32.to_le_bytes());
            data.extend(pos.to_le_bytes());
        }
        data
    }

    #[test]
    fn validates_inventory_without_reading_payload() {
        let bytes = sample(1280);
        let size = (bytes.len() as u64).next_multiple_of(32) + 2560;
        let dir = Directory::read(&bytes[..], size).unwrap();
        assert_eq!(dir.base, size - 2560);
        assert_eq!(dir.tensors["b"].bytes, 1280);
        assert_eq!(dir.metadata["split.no"], (2, vec![1, 0]));
        assert!(Directory::read(&bytes[..], size - 1).is_err());
        assert!(Directory::read(&sample(32)[..], size).is_err());
        assert!(Directory::read(&sample(u64::MAX - 31)[..], size).is_err());
        for end in 0..bytes.len() {
            assert!(Directory::read(&bytes[..end], size).is_err());
        }
    }
}
