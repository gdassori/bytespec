//! Resolve fixed B3 embedding inputs from two verified Qwen4 files.
use super::{gather::{Layout, Packed}, gguf::Directory, VOCAB};
use std::{fs::File, io::{self, BufReader, Read}, os::unix::fs::FileExt};

const TABLE: &str = "per_layer_token_embd.weight";
const SCALE: &str = "per_layer_token_embd.scale";

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "unexpected Qwen4 embedding metadata")
}

pub(crate) fn integer(kind: u32, bytes: &mut &[u8]) -> io::Result<u64> {
    let n = match kind {
        0 | 1 => 1, 2 | 3 => 2, 4 | 5 => 4, 10 | 11 => 8,
        _ => return Err(bad()),
    };
    let mut buf = [0; 8];
    bytes.read_exact(&mut buf[..n])?;
    if kind % 2 == 1 && buf[n - 1] >= 128 { return Err(bad()); }
    Ok(u64::from_le_bytes(buf))
}

pub(crate) fn string<'a>(bytes: &mut &'a [u8]) -> io::Result<&'a str> {
    let n = usize::try_from(integer(10, bytes)?).map_err(|_| bad())?;
    let (head, tail) = bytes.split_at_checked(n).ok_or_else(bad)?;
    *bytes = tail;
    std::str::from_utf8(head).map_err(|_| bad())
}

impl Directory {
    pub(crate) fn number(&self, key: &str) -> io::Result<u64> {
        let (ty, raw) = self.metadata.get(key).ok_or_else(bad)?;
        integer(*ty, &mut raw.as_slice())
    }

    pub(crate) fn array(&self, key: &str, count: usize) -> io::Result<Vec<u64>> {
        let (9, data) = self.metadata.get(key).ok_or_else(bad)? else { return Err(bad()); };
        let mut bytes = data.as_slice();
        let ty = integer(4, &mut bytes)? as u32;
        if integer(10, &mut bytes)? != count as u64 { return Err(bad()); }
        (0..count).map(|_| integer(ty, &mut bytes)).collect()
    }

    pub(crate) fn check_rotation(&self, tensor: &str) -> io::Result<()> {
        for key in ["prism.hadamard.weight_names", "prism.hadamard.inverse_weight_names"] {
            if let Some((ty, data)) = self.metadata.get(key) {
                let mut bytes = data.as_slice();
                if *ty != 9 || integer(4, &mut bytes)? != 8 { return Err(bad()); }
                for _ in 0..integer(10, &mut bytes)? {
                    if string(&mut bytes)? == tensor { return Err(bad()); }
                }
            }
        }
        Ok(())
    }
}

fn inventory(file: &File) -> io::Result<Directory> {
    let dir = Directory::read(BufReader::new(file), file.metadata()?.len())?;
    if let Some((ty, data)) = dir.metadata.get("general.architecture") {
        if *ty != 8 || string(&mut data.as_slice())? != "qwen4exp" { return Err(bad()); }
    }
    Ok(dir)
}

pub struct Model<'a> {
    pub core: Directory,
    pub gather: Packed<'a>,
    pub scale: f32,
}

impl<'a> Model<'a> {
    /// Both regular files must be positioned at zero and remain immutable.
    pub fn load(core_file: &'a File, table_file: &'a File) -> io::Result<Self> {
        let core = inventory(core_file)?;
        let table = inventory(table_file)?;
        for (key, expected) in [("split.no", 1), ("split.count", 2)] {
            if !matches!(table.metadata.get(key), Some((2, _))) || table.number(key)? != expected {
                return Err(bad());
            }
        }
        table.check_rotation(TABLE)?;
        let token = core.tensors.get("token_embd.weight").ok_or_else(bad)?;
        let ple = table.tensors.get(TABLE).ok_or_else(bad)?;
        let order = core.number("qwen4exp.ple.ngram_size")?;
        let per = core.number("qwen4exp.ple.heads_per_ngram")?;
        let width = core.number("qwen4exp.embedding_length_per_layer_input")?;
        if !(2..=8).contains(&order) || !(1..=64).contains(&per) || !(1..=2048).contains(&width)
            || width * (order - 1) * per != 2048 || token.kind != 66
            || token.shape != [2048, u64::from(VOCAB)] || table.tensors.len() != 1
            || ple.kind != 8 || ple.shape.len() != 2 || ple.shape[0] != width
        {
            return Err(bad());
        }
        let count = ((order - 1) * per) as usize;
        let offsets = core.array("qwen4exp.ple.head_offsets", count)?;
        let sizes = core.array("qwen4exp.ple.head_vocab_sizes", count)?;
        let layout = Layout {
            token_offset: core.base + token.offset,
            table_offset: table.base + ple.offset,
            table_rows: ple.shape[1],
            eos: core.number("qwen4exp.ple.eos_token_id")?.try_into().map_err(|_| bad())?,
            multipliers: core.array("qwen4exp.ple.layer_multipliers", order as usize)?,
            heads_per_order: per as usize,
            heads: offsets.into_iter().zip(sizes).collect(),
        };
        let mut scale = 1.0;
        if let Some(tensor) = core.tensors.get(SCALE) {
            core.check_rotation(SCALE)?;
            if tensor.kind != 0 || tensor.bytes != 4 { return Err(bad()); }
            let mut raw = [0; 4];
            core_file.read_exact_at(&mut raw, core.base + tensor.offset)?;
            scale = f32::from_le_bytes(raw);
            if !scale.is_finite() || scale <= 0.0 { return Err(bad()); }
        }
        Ok(Self { core, gather: Packed::new(core_file, table_file, layout)?, scale })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gather;
    use std::{env, fs, process};

    fn name(data: &mut Vec<u8>, key: &str) {
        data.extend((key.len() as u64).to_le_bytes());
        data.extend(key.as_bytes());
    }

    fn fixture(table: bool) -> io::Result<File> {
        let path = env::temp_dir().join(format!("b3-model-{}-{table}", process::id()));
        let file = File::options().create_new(true).read(true).write(true).open(&path)?;
        fs::remove_file(path)?;
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(if table { 2u64 } else { 7u64 }.to_le_bytes());
        if table {
            for (key, n) in [("split.no", 1u16), ("split.count", 2)] {
                name(&mut data, key);
                data.extend(2u32.to_le_bytes());
                data.extend(n.to_le_bytes());
            }
        } else {
            for (key, n) in [
                ("embedding_length_per_layer_input", 2048u32), ("ple.ngram_size", 2),
                ("ple.heads_per_ngram", 1), ("ple.eos_token_id", 0),
            ] {
                name(&mut data, &format!("qwen4exp.{key}"));
                data.extend(4u32.to_le_bytes());
                data.extend(n.to_le_bytes());
            }
            for (key, values) in [
                ("layer_multipliers", &[1u64, 2][..]), ("head_offsets", &[0]), ("head_vocab_sizes", &[2]),
            ] {
                name(&mut data, &format!("qwen4exp.ple.{key}"));
                data.extend(9u32.to_le_bytes());
                data.extend(10u32.to_le_bytes());
                data.extend((values.len() as u64).to_le_bytes());
                for n in values { data.extend(n.to_le_bytes()); }
            }
        }
        name(&mut data, if table { TABLE } else { "token_embd.weight" });
        data.extend(2u32.to_le_bytes());
        data.extend(2048u64.to_le_bytes());
        let rows = if table { 2 } else { u64::from(VOCAB) };
        data.extend(rows.to_le_bytes());
        data.extend(if table { 8u32 } else { 66u32 }.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        file.write_all_at(&data, 0)?;
        let base = (data.len() as u64).next_multiple_of(32);
        let stride = if table { 2176 } else { 1280 };
        file.set_len(base + rows * stride)?;
        file.write_all_at(&[if table { 42 } else { 17 }], base + stride)?;
        Ok(file)
    }

    #[test]
    fn load_both_shards_and_gather() -> io::Result<()> {
        let core = fixture(false)?;
        let table = fixture(true)?;
        let mut model = Model::load(&core, &table)?;
        let mut frame = [0; 3456];
        model.gather.frame(&[1], &mut frame)?;
        assert_eq!((frame[0], frame[1280]), (17, 42));
        assert_eq!(model.scale, 1.0);
        Ok(())
    }
}
