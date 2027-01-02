//! Positional reads into B3 shared ingress. Shard identity and tensor types
//! must already have been checked by the model loader.
use super::{Frame, Gather, Row, SLOTS, VOCAB};
use std::{fs::File, io, mem::size_of, os::unix::fs::FileExt};

pub struct Layout {
    pub token_offset: u64,
    pub table_offset: u64,
    pub table_rows: u64,
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub heads_per_order: usize,
    pub heads: Vec<(u64, u64)>,
}

pub struct Packed<'a> {
    core: &'a File,
    table: &'a File,
    layout: Layout,
    stride: usize,
    limit: usize,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid B3 embedding layout or history")
}

fn check_span(file: &File, base: u64, count: u64, stride: usize) -> io::Result<()> {
    let bytes = count.checked_mul(stride as u64).ok_or_else(invalid)?;
    if base.checked_add(bytes).ok_or_else(invalid)? > file.metadata()?.len() {
        return Err(invalid());
    }
    Ok(())
}

impl<'a> Packed<'a> {
    pub fn new(core: &'a File, table: &'a File, layout: Layout) -> io::Result<Self> {
        let order = layout.multipliers.len();
        let count = layout.heads.len();
        let bytes = size_of::<Frame>() - size_of::<Row>();
        if !(2..=8).contains(&order) || !(1..=64).contains(&count)
            || !(1..=64).contains(&layout.heads_per_order)
            || (order - 1) * layout.heads_per_order != count
            || bytes % (34 * count) != 0 || layout.eos >= VOCAB
        {
            return Err(invalid());
        }
        let limit = layout.table_rows.min(i32::MAX as u64);
        for &(start, size) in &layout.heads {
            if size == 0 || start.checked_add(size).ok_or_else(invalid)? > limit {
                return Err(invalid());
            }
        }
        let stride = bytes / count;
        check_span(core, layout.token_offset, VOCAB.into(), size_of::<Row>())?;
        check_span(table, layout.table_offset, layout.table_rows, stride)?;
        Ok(Self { core, table, layout, stride, limit: SLOTS as usize })
    }

    /// Accept histories of up to `rows` tokens instead of the 65 of TG64.
    pub fn context(&mut self, rows: usize) { self.limit = rows; }

    fn fill_frame(&mut self, history: &[u32], dst: &mut Frame, staged: bool) -> io::Result<()> {
        if history.len() > self.limit || history.iter().any(|&t| t >= VOCAB) {
            return Err(invalid());
        }
        let (&token, prefix) = history.split_last().ok_or_else(invalid)?;
        let (row, tail) = dst.split_at_mut(size_of::<Row>());
        if !staged {
            self.row(token, row.try_into().map_err(|_| invalid())?)?;
        }
        let layout = &self.layout;
        let mut key = u64::from(token).wrapping_mul(layout.multipliers[0]);
        let mut previous = prefix.iter().rev().copied().take_while(|&t| t != layout.eos).fuse();
        let mut chunks = tail.chunks_exact_mut(self.stride);
        for (&factor, heads) in layout.multipliers[1..].iter()
            .zip(layout.heads.chunks_exact(layout.heads_per_order))
        {
            let id = previous.next().unwrap_or(layout.eos);
            key ^= u64::from(id).wrapping_mul(factor);
            for &(start, size) in heads {
                let index = start + key % size;
                let offset = layout.table_offset + index * self.stride as u64;
                self.table.read_exact_at(chunks.next().ok_or_else(invalid)?, offset)?;
            }
        }
        Ok(())
    }
}

impl Gather for Packed<'_> {
    type Error = io::Error;

    fn row(&mut self, token: u32, dst: &mut Row) -> io::Result<()> {
        if token >= VOCAB {
            return Err(invalid());
        }
        let offset = self.layout.token_offset + u64::from(token) * size_of::<Row>() as u64;
        self.core.read_exact_at(dst, offset)
    }

    fn verified_row<'b>(&mut self, token: u32, frame: &'b Frame, _scratch: &'b mut Row)
        -> io::Result<&'b Row>
    {
        if token >= VOCAB { return Err(invalid()); }
        // Packed::frame starts with the exact bytes from Packed::row.
        // Reuse only the accepted input frame of this block, not a cache
        // that could survive a rollback or a subsequent frame gather.
        frame[..size_of::<Row>()].try_into().map_err(|_| invalid())
    }

    fn stage_row<'b>(&mut self, token: u32, frame: &'b mut Frame, _scratch: &'b mut Row)
        -> io::Result<&'b Row>
    {
        let row: &mut Row = (&mut frame[..size_of::<Row>()]).try_into().map_err(|_| invalid())?;
        self.row(token, row)?;
        Ok(row)
    }

    fn finish_staged_frame(&mut self, history: &[u32], dst: &mut Frame) -> io::Result<()> {
        self.fill_frame(history, dst, true)
    }

    fn frame(&mut self, history: &[u32], dst: &mut Frame) -> io::Result<()> {
        self.fill_frame(history, dst, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, fs, io::Seek, process};

    #[test]
    fn packed_history_and_bounds() -> io::Result<()> {
        let path = env::temp_dir().join(format!("bytespec-b3-{}", process::id()));
        let mut file = File::options().create_new(true).read(true).write(true).open(&path)?;
        fs::remove_file(path)?;
        let base = 7 + u64::from(VOCAB) * 1280;
        file.write_all_at(&[99; 1280], 7 + 3 * 1280)?;
        for i in 0..32 {
            file.write_all_at(&[i as u8; 544], base + i * 544)?;
        }
        let layout = || Layout {
            token_offset: 7, table_offset: base, table_rows: 32, eos: 2,
            multipliers: vec![u64::MAX, 3, 5], heads_per_order: 2,
            heads: vec![(0, 8), (8, 8), (16, 8), (24, 8)],
        };
        {
            let mut reader = Packed::new(&file, &file, layout())?;
            let mut frame = [0; 3456];
            for (history, expected) in [
                (&[7, 2, 3][..], [3, 11, 17, 25]),
                (&[3][..], [3, 11, 17, 25]),
                (&[7, 4, 3][..], [1, 9, 18, 26]),
            ] {
                reader.frame(history, &mut frame)?;
                assert_eq!(frame[..1280], [99; 1280]);
                for (chunk, byte) in frame[1280..].chunks_exact(544).zip(expected) {
                    assert_eq!(chunk, [byte; 544]);
                }
            }
            let mut scratch = [0xA5; 1280];
            let reused = reader.verified_row(3, &frame, &mut scratch)?;
            assert_eq!(reused, &[99; 1280]);
            assert_eq!(reused.as_ptr(), frame.as_ptr());
            assert_eq!(scratch, [0xA5; 1280]);
            assert!(reader.verified_row(VOCAB, &frame, &mut scratch).is_err());
            for history in [&[7, 2, 3][..], &[3][..], &[7, 4, 3][..]] {
                let mut staged = [0xCC; 3456];
                let address = staged.as_ptr();
                let row = reader.stage_row(3, &mut staged, &mut scratch)?;
                assert_eq!(row.as_ptr(), address);
                assert_eq!(row, &[99; 1280]);
                assert_eq!(scratch, [0xA5; 1280]);
                reader.finish_staged_frame(history, &mut staged)?;
                reader.frame(history, &mut frame)?;
                assert_eq!(staged, frame);
            }
            assert!(reader.stage_row(VOCAB, &mut frame, &mut scratch).is_err());
            assert!(reader.finish_staged_frame(&[], &mut frame).is_err());
            assert!(reader.finish_staged_frame(&[VOCAB, 3], &mut frame).is_err());
            assert!(reader.frame(&[], &mut frame).is_err());
            assert!(reader.frame(&[3; 65], &mut frame).is_ok());
            assert!(reader.frame(&[3; 66], &mut frame).is_err());
            reader.context(1280);
            assert!(reader.frame(&[3; 1280], &mut frame).is_ok());
            assert!(reader.frame(&[3; 1281], &mut frame).is_err());
            reader.context(65);
            assert!(reader.frame(&[VOCAB, 3], &mut frame).is_err());
            assert!(reader.row(VOCAB, &mut [0; 1280]).is_err());
            file.set_len(base)?;
            assert_eq!(reader.frame(&[3], &mut frame).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        }
        assert_eq!(file.stream_position()?, 0);
        assert!(Packed::new(&file, &file, layout()).is_err());
        let mut invalid = layout();
        invalid.heads[0] = (u64::MAX, 1);
        assert!(Packed::new(&file, &file, invalid).is_err());
        Ok(())
    }
}
