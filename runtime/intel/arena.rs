//! Persistent FP32 state grows upward. Scratch grows downward and can be
//! recycled between residuals, but its historical low watermark is reserved.
use std::{collections::BTreeMap, io};

const LIMIT: usize = (if cfg!(verify8) { 132 } else { 66 }) * 1024 * 1024;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Intel arena allocation")
}

pub struct Arena {
    initial: Vec<f32>,
    top: usize,
    floor: usize,
    slots: BTreeMap<String, (u32, usize, bool)>,
    states: Vec<(u32, usize)>,
    extra: usize,
    /// Scratch that was moved above the position rows: its first float.
    lifted: Option<usize>,
    ceiling: usize,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            initial: vec![0.; 2],
            top: LIMIT,
            floor: LIMIT,
            slots: BTreeMap::new(),
            states: Vec::new(),
            extra: 0,
            lifted: None,
            ceiling: LIMIT,
        }
    }
}

impl Arena {
    pub fn initial(&self) -> &[f32] { &self.initial }

    pub fn states(&self) -> &[(u32, usize)] { &self.states }

    pub fn reserve(&mut self, n: usize) -> io::Result<u32> {
        let start = self.initial.len();
        if n == 0 || n > self.floor - start { return Err(invalid()); }
        self.initial.resize(start + n, 0.);
        Ok(start as u32)
    }

    pub fn scratch(&mut self, width: usize, batch: usize, count: usize) -> io::Result<u32> {
        let n = width.checked_mul(batch).and_then(|v| v.checked_mul(count)).ok_or_else(invalid)?;
        let base = self.lifted.unwrap_or(self.initial.len());
        if n == 0 || n > self.top - base { return Err(invalid()); }
        self.top -= n;
        if self.lifted.is_none() { self.floor = self.floor.min(self.top); }
        Ok(self.top as u32)
    }

    // A transform buffer is dead immediately after its following projection.
    pub(crate) fn temporary(&mut self, width: usize, batch: usize, count: usize) -> io::Result<u32> {
        let top = self.top;
        let base = self.scratch(width, batch, count)?;
        self.top = top;
        Ok(base)
    }

    /// Take scratch below every address used so far. It cannot alias the
    /// recycled temporaries, which stay above the previous watermark.
    pub fn private(&mut self, n: usize) -> io::Result<u32> {
        if n == 0 || n > self.floor - self.initial.len() { return Err(invalid()); }
        self.floor -= n;
        Ok(self.floor as u32)
    }

    pub fn recycle(&mut self) { self.top = self.ceiling; }

    /// The most scratch that any program has held in the base arena.
    pub fn scratch_peak(&self) -> usize { LIMIT - self.floor }

    /// Give the programs recorded from here on `n` floats of scratch above
    /// the position rows, which the engine adds as `extra`. The base arena
    /// and the scratch of the earlier programs keep their place.
    pub fn lift(&mut self, n: usize) -> io::Result<()> {
        let start = LIMIT + self.extra;
        if n == 0 || self.lifted.is_some() || n > u32::MAX as usize - start { return Err(invalid()); }
        self.extra += n;
        (self.lifted, self.ceiling, self.top) = (Some(start), start + n, start + n);
        Ok(())
    }

    pub fn state(&mut self, name: &str, n: usize) -> io::Result<u32> {
        if let Some(&(offset, size, state)) = self.slots.get(name) {
            return if state && n == size { Ok(offset) } else { Err(invalid()) };
        }
        let offset = self.reserve(n)?;
        self.slots.insert(name.into(), (offset, n, true));
        self.states.push((offset, n));
        Ok(offset)
    }

    /// Floats above LIMIT that the engine must add to its arena.
    pub fn extra(&self) -> usize { self.extra }

    /// Position rows of a long context. They live above LIMIT and start at
    /// zero, outside `initial` and `states`. The base arena keeps its size.
    pub fn high(&mut self, name: &str, n: usize) -> io::Result<u32> {
        if let Some(&(offset, size, state)) = self.slots.get(name) {
            return if state && n == size && offset as usize >= LIMIT { Ok(offset) } else { Err(invalid()) };
        }
        let start = LIMIT + self.extra;
        if n == 0 || n > u32::MAX as usize - start { return Err(invalid()); }
        self.extra += n;
        self.slots.insert(name.into(), (start as u32, n, true));
        Ok(start as u32)
    }

    pub fn constant(&mut self, name: &str, values: &[f32]) -> io::Result<u32> {
        if let Some(&(offset, n, state)) = self.slots.get(name) {
            let start = offset as usize;
            return if !state && &self.initial[start..start + n] == values {
                Ok(offset)
            } else { Err(invalid()) };
        }
        let offset = self.reserve(values.len())?;
        self.initial[offset as usize..].copy_from_slice(values);
        self.slots.insert(name.into(), (offset, values.len(), false));
        Ok(offset)
    }
}

#[test]
fn scratch_reuse_preserves_old_programs() {
    let mut arena = Arena::default();
    assert_eq!(arena.state("kv", 4).unwrap(), 2);
    assert_eq!(arena.state("kv", 4).unwrap(), 2);
    assert_eq!(arena.states(), &[(2, 4)]);
    assert!(arena.state("kv", 5).is_err());
    assert!(arena.constant("kv", &[0.; 4]).is_err());
    assert_eq!(arena.scratch(LIMIT - 8, 1, 1).unwrap(), 8);
    arena.recycle();
    assert!(arena.reserve(3).is_err());
    assert_eq!(arena.constant("scale", &[1., 2.]).unwrap(), 6);
    assert!(arena.scratch(usize::MAX, 3, 2).is_err());
    assert_eq!(arena.scratch(2, 3, 2).unwrap() as usize, LIMIT - 12);
    let used = arena.initial().len();
    assert_eq!(arena.high("rows", 5).unwrap() as usize, LIMIT);
    assert_eq!(arena.high("more", 3).unwrap() as usize, LIMIT + 5);
    assert_eq!(arena.high("rows", 5).unwrap() as usize, LIMIT);
    assert!(arena.high("rows", 6).is_err());
    assert!(arena.high("kv", 4).is_err());
    assert!(arena.high("huge", u32::MAX as usize - LIMIT - 7).is_err());
    assert_eq!((arena.extra(), arena.initial().len(), arena.states().len()), (8, used, 1));
}

#[test]
fn lifted_scratch_leaves_the_base_arena() {
    let mut arena = Arena::default();
    assert_eq!(arena.scratch(100, 1, 1).unwrap() as usize, LIMIT - 100);
    arena.recycle();
    assert_eq!(arena.high("rows", 50).unwrap() as usize, LIMIT);
    let used = arena.initial().len();
    arena.lift(30).unwrap();
    assert!(arena.lift(30).is_err());
    assert_eq!(arena.extra(), 80);
    assert_eq!(arena.scratch(5, 2, 2).unwrap() as usize, LIMIT + 60);
    assert!(arena.scratch(11, 1, 1).is_err());
    assert_eq!(arena.temporary(10, 1, 1).unwrap() as usize, LIMIT + 50);
    arena.recycle();
    assert_eq!(arena.scratch(30, 1, 1).unwrap() as usize, LIMIT + 50);
    // The watermark of the earlier programs does not move.
    assert_eq!(arena.private(40).unwrap() as usize, LIMIT - 140);
    assert_eq!(arena.initial().len(), used);
}

#[test]
fn private_scratch_stays_below_recycled_temporaries() {
    let mut arena = Arena::default();
    assert_eq!(arena.scratch(100, 1, 1).unwrap() as usize, LIMIT - 100);
    arena.recycle();
    assert_eq!(arena.private(40).unwrap() as usize, LIMIT - 140);
    assert!(arena.private(0).is_err());
    assert!(arena.private(LIMIT - 141).is_err());
    assert_eq!(arena.private(LIMIT - 142).unwrap(), 2);
}
