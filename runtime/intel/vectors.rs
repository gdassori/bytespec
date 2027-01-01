//! Decode small graph constants only. Matrix payloads stay packed.
use super::{arena::Arena, gguf::Directory};
use std::{fs::File, io, os::unix::fs::FileExt};

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid constant vector")
}

fn half(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]) as u32;
    let sign = (bits & 0x8000) << 16;
    let mantissa = bits & 1023;
    match (bits >> 10) & 31 {
        0 => (mantissa as f32) * f32::from_bits(sign | (103 << 23)),
        31 => f32::from_bits(sign | 0x7f800000 | (mantissa << 13)),
        exp => f32::from_bits(sign | ((exp + 112) << 23) | (mantissa << 13)),
    }
}

fn code(block: &[u8], i: usize) -> i32 {
    let (c, j, k) = (i / 32, (i % 32) / 4, i % 4);
    let (byte, digit) = match j {
        0..=4 => (2 + 4 * c + k, j),
        5..=6 => (18 + 2 * c + j - 5, k),
        _ if k < 2 => (18 + 2 * c + k, 4),
        _ => (c / 2, 2 * (c % 2) + k - 2),
    };
    let mut result = 0;
    for &(prefix, body) in [(2, 4), (52, 28), (54, 56), (104, 80)]
        .iter().take(if block.len() == 80 { 3 } else { 4 })
    {
        let slot = if byte < 2 { prefix + byte } else { body + byte - 2 };
        let packed = block[slot].wrapping_mul([1, 3, 9, 27, 81][digit]);
        result = 3 * result + ((i32::from(packed) * 3) >> 8) - 1;
    }
    result
}

fn decode(kind: u32, bytes: &[u8]) -> io::Result<Vec<f32>> {
    let size = match kind {
        0 => 4, 1 | 30 => 2, 8 => 34, 66 => 80, 68 => 108,
        _ => return Err(bad()),
    };
    if bytes.is_empty() || bytes.len() % size != 0 { return Err(bad()); }
    let mut out = Vec::new();
    for b in bytes.chunks_exact(size) {
        match kind {
            0 => out.push(f32::from_le_bytes(b.try_into().map_err(|_| bad())?)),
            1 => out.push(half(b)),
            30 => out.push(f32::from_le_bytes([0, 0, b[0], b[1]])),
            8 => out.extend(b[2..].iter().map(|&x| half(b) * (x as i8) as f32)),
            _ => out.extend((0..128).map(|i| half(b) * code(b, i) as f32)),
        }
    }
    if !out.iter().all(|v| v.is_finite()) { return Err(bad()); }
    Ok(out)
}

impl Arena {
    pub fn vector(&mut self, file: &File, dir: &Directory, name: &str, count: usize)
        -> io::Result<u32>
    {
        let t = dir.tensors.get(name).ok_or_else(bad)?;
        if count == 0 || count > 8_388_608 || t.bytes > 4 * count as u64
            || t.shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d)) != Some(count as u64)
        {
            return Err(bad());
        }
        let mut raw = vec![0; t.bytes as usize];
        file.read_exact_at(&mut raw, dir.base.checked_add(t.offset).ok_or_else(bad)?)?;
        let values = decode(t.kind, &raw)?;
        if values.len() != count { return Err(bad()); }
        self.constant(name, &values)
    }
}

#[test]
fn vector_formats() {
    assert_eq!(decode(1, &[1, 0, 0, 0xbc]).unwrap(), [2f32.powi(-24), -1.]);
    assert_eq!(decode(30, &[128, 63]).unwrap(), [1.]);
    assert!(decode(1, &[0, 124]).is_err());
    assert!(decode(0, &f32::NAN.to_le_bytes()).is_err());
    for (kind, size, count, low, high) in [
        (8, 34, 32, 0., -1.), (66, 80, 128, -13., 13.), (68, 108, 128, -40., 40.),
    ] {
        let mut block = vec![0; size];
        block[1] = 60;
        assert_eq!(decode(kind, &block).unwrap(), vec![low; count]);
        block[2..].fill(255);
        assert_eq!(decode(kind, &block).unwrap(), vec![high; count]);
        assert!(decode(kind, &block[1..]).is_err());
    }
}
