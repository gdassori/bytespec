//! Replay known continuations, then poison rejected suffixes. No draft
//! computation, token lookup or prompt reading is charged to the GPU list.
use super::{Session, Gather, Error, ATTENTION, bs_reset};
use crate::{bs_step, bs_verify4, bs_prefill, VOCAB};
use std::{ffi::c_void, ptr::null_mut, time::Instant};

extern "C" {
    fn bs_verify8(e: *mut c_void, drafts: *const u32, raw: *const u8,
                  ids: *mut u32, accepted: *mut u32) -> u64;
}

impl Session<'_> {
    pub fn probe_eight<G: Gather>(&mut self, gather: &mut G, prompt: &[u32], winners: &[u32])
        -> Result<(), Error<G::Error>>
    {
        if !self.recorded_wide || prompt.len() != 1000 || winners.len() != 1256 ||
            self.capacity != 1256 || winners.iter().any(|&v| v >= VOCAB) {
            return Err(Error::InvalidPrompt);
        }
        let target = self.target.0.as_ptr();
        let mut input = prompt.to_vec();
        input.extend_from_slice(&winners[999..1255]);
        let mut frames = [[0u8; 3456]; 8];
        let mut ids = [u32::MAX; 8];
        // Two paired passes per order. A fresh reset also clears discarded KV rows.
        for trial in 0..4 {
            unsafe { bs_reset(target, self.initial.as_ptr(), self.initial.len(), ATTENTION); }
            gather.frame(&input[..1], &mut frames[0]).map_err(Error::Gather)?;
            unsafe { bs_step(target, 1, u32::MAX, frames[0].as_ptr(), ids.as_mut_ptr(), null_mut()); }
            if ids[0] != winners[0] { return Err(Error::InvalidToken); }
            for at in (1..1000).step_by(3) {
                for (j, f) in frames[..3].iter_mut().enumerate() {
                    gather.frame(&input[..=at+j], f).map_err(Error::Gather)?;
                }
                unsafe { bs_prefill(target, 3, frames.as_ptr().cast(), null_mut(), null_mut()); }
            }
            let mut at = 1000;
            // Every rejection is followed by another checked block. In the
            // timed section both widths see the same starts across passes.
            for pair in 0..19 {
                let order = if (trial+pair)%2 == 0 { [3,8] } else { [8,3] };
                for width in order {
                    let (ns, wall) = unsafe {
                        check(target, gather, &input, winners, at, width, width)?
                    };
                    println!("verify trial={trial} pair={pair} at={at} width={width} queue_ns={ns} wall_ns={wall}");
                    at += width;
                }
            }
            for keep in 1..=8 {
                unsafe { check(target, gather, &input, winners, at, 8, keep)?; }
                at += keep;
            }
            unsafe { check(target, gather, &input, winners, at, 8, 8)?; }
            at += 8;
            unsafe { check(target, gather, &input, winners, at, 3, 3)?; }
            println!("rollback trial={trial} prefixes=8 end={}", at+3);
        }
        Ok(())
    }
}

// SAFETY: target is an initialized ATTENTION session at cursor at, with
// both verifier lists recorded. The caller advances by exactly keep.
unsafe fn check<G: Gather>(target: *mut c_void, gather: &mut G, input: &[u32], winners: &[u32],
                           at: usize, width: usize, keep: usize)
    -> Result<(u64,u128), Error<G::Error>>
{
    assert!(matches!(width, 3 | 8) && (1..=width).contains(&keep));
    let mut history = input[..at+width].to_vec();
    for token in &mut history[at+keep..] { *token = (*token+1)%VOCAB; }
    let mut frames = [[0u8; 3456]; 8];
    for (j, frame) in frames[..width].iter_mut().enumerate() {
        gather.frame(&history[..=at+j], frame).map_err(Error::Gather)?;
    }
    let proposals = history[at+1..].as_ptr();
    let mut ids = [u32::MAX; 8];
    let mut accepted = 0;
    let start = Instant::now();
    let ns = if width == 8 {
        bs_verify8(target, proposals, frames.as_ptr().cast(), ids.as_mut_ptr(), &mut accepted)
    } else {
        bs_verify4(target, 3, proposals, frames.as_ptr().cast(), ids.as_mut_ptr(), null_mut(), &mut accepted)
    };
    let wall = start.elapsed().as_nanos();
    if accepted as usize != keep || ids[..keep] != winners[at..at+keep] || ns == 0 {
        eprintln!("verification mismatch at {at}, width {width}, expected {keep}, committed {accepted}");
        return Err(Error::InvalidToken);
    }
    Ok((ns, wall))
}
