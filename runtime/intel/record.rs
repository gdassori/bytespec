//! Check timed B3 trials and write them in the mtp4.json trial format.
//! Every interval comes from the trial. This module does not measure anything.
//! Build it against the b3 library: rustc --edition=2021 --test --extern b3=libb3.rlib record.rs
use b3::{Step, Trial, SEED};
use std::{fmt::Write as _, fs::OpenOptions, io::{self, Write as _}, path::Path};

const VOCAB: u32 = 248320;
const COUNT: usize = 64;

/// Recorded commands per submission of each list.
#[derive(Clone, Copy)]
pub struct Dispatches {
    pub serial: u64,
    pub verify: u64,
    pub draft: u64,
    pub prime: u64,
}

/// Full-vocabulary KV16 greedy tokens. The teacher holds the one-step draft
/// predictions rebuilt from their true residuals. Without it, the first
/// proposal of each block is not compared.
pub struct Reference {
    pub first: u32,
    pub tokens: [u32; COUNT],
    pub teacher: Option<[u32; COUNT]>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Stats {
    pub submissions: usize,
    pub proposals: usize,
    pub accepted: usize,
    pub serial_steps: usize,
    pub committed: [usize; 3],
}

type Checked<T> = Result<T, &'static str>;

fn require(ok: bool, message: &'static str) -> Checked<()> {
    if ok { Ok(()) } else { Err(message) }
}

fn total(values: &[u64]) -> u128 {
    values.iter().map(|&v| u128::from(v)).sum()
}

fn check_block(step: &Step, reference: &Reference) -> Checked<()> {
    let (pos, n) = (step.cursor, step.committed);
    require(step.proposals.iter().chain(&step.winners).all(|&id| id < VOCAB)
            && reference.teacher.is_none_or(|t| step.proposals[0] == t[pos]),
            "invalid MTP proposals or stale prefix")?;
    let expected = 1 + step.proposals.iter().zip(&step.winners).take_while(|(a, b)| a == b).count();
    require(n == expected && step.winners[..n] == reference.tokens[pos..pos + n],
            "invalid MTP acceptance")?;
    let (primed, unused) = step.prime_ns.split_at(n - 1);
    require(step.predict_ns.iter().chain(primed).all(|&ns| ns > 0)
            && unused.iter().all(|&ns| ns == 0)
            && step.draft_wall_ns > 0 && step.gather_ns > 0 && step.prime_wall_ns > 0
            && total(&step.predict_ns) <= step.draft_wall_ns.into()
            && total(primed) <= step.prime_wall_ns.into(),
            "invalid MTP queue timing")?;
    require(total(&[step.draft_wall_ns, step.gather_ns, step.prime_wall_ns, step.verify_ns]) <= step.wall_ns,
            "overlapping MTP and verification intervals")
}

/// Check tokens, acceptance and timing. `previous_end` is the end of the
/// previous trial on the same clock.
pub fn check_trial(t: &Trial, reference: &Reference, previous_end: u128) -> Checked<Stats> {
    require(t.first == reference.first && t.tokens == reference.tokens
            && t.first < VOCAB && t.tokens.iter().all(|&id| id < VOCAB),
            "changed greedy sequence")?;
    let mut stats = Stats { submissions: t.steps.len(), ..Stats::default() };
    let (mut pos, mut steps_ns) = (0, 0u128);
    for step in &t.steps {
        let batch = if COUNT - pos >= 3 { 3 } else { 1 };
        require(step.cursor == pos && step.batch == batch, "invalid step schedule")?;
        require(step.verify_ns > 0 && u128::from(step.verify_ns) <= step.wall_ns,
                "invalid verification timing")?;
        if batch == 3 {
            check_block(step, reference)?;
            stats.proposals += 2;
            stats.accepted += step.committed - 1;
            stats.committed[step.committed - 1] += 1;
        } else {
            require(step.committed == 1 && step.winners[0] == reference.tokens[pos],
                    "invalid serial step")?;
            stats.serial_steps += 1;
        }
        pos += step.committed;
        steps_ns = steps_ns.checked_add(step.wall_ns).ok_or("invalid step timing")?;
        if pos == COUNT { break; }
    }
    require(pos == COUNT && stats.proposals / 2 + stats.serial_steps == t.steps.len(),
            "incomplete MTP verification")?;
    require(t.warm_ns > 0 && t.elapsed_ns > 0 && steps_ns <= t.elapsed_ns
            && u128::from(t.start_ns).checked_sub(t.warm_ns).is_some_and(|begin| begin >= previous_end)
            && u128::from(t.start_ns).checked_add(t.elapsed_ns).is_some(),
            "invalid trial timing or order")?;
    Ok(stats)
}

fn json(arm: &str, t: &Trial, calls: &Dispatches) -> String {
    let (mut blocks, mut draft_calls, mut target_calls) = (Vec::new(), 0, 0);
    for s in &t.steps {
        if s.batch == 1 {
            target_calls += calls.serial;
            continue;
        }
        target_calls += calls.verify;
        draft_calls += 2 * calls.draft + (s.committed as u64 - 1) * calls.prime;
        blocks.push(format!(
            "{{\"cursor\": {}, \"proposals\": {:?}, \"winners\": {:?}, \"committed\": {}, \
             \"predict_ns\": {:?}, \"prime_ns\": {:?}, \"gather_ns\": {}, \
             \"draft_wall_ns\": {}, \"prime_wall_ns\": {}}}",
            s.cursor, s.proposals, s.winners, s.committed, s.predict_ns,
            &s.prime_ns[..s.committed - 1], s.gather_ns, s.draft_wall_ns, s.prime_wall_ns));
    }
    let steps: Vec<_> = t.steps.iter().map(|s| s.wall_ns).collect();
    let queue: Vec<_> = t.steps.iter().map(|s| s.verify_ns).collect();
    format!("{{\"first_token\": {}, \"tokens\": {:?}, \"blocks\": [{}], \"start_ns\": {}, \
             \"elapsed_ns\": {}, \"arm\": \"{}\", \"warm_ns\": {}, \"step_ns\": {:?}, \
             \"queue_ns\": {:?}, \"submissions\": {}, \"dispatches\": {}, \
             \"draft_dispatches\": {}, \"tok_s\": {:?}}}",
            t.first, t.tokens, blocks.join(", "), t.start_ns, t.elapsed_ns, arm,
            t.warm_ns, steps, queue, t.steps.len(), target_calls, draft_calls,
            COUNT as f64 * 1e9 / t.elapsed_ns as f64)
}

/// Check a session in time order and require the same rollout in every trial,
/// including predictions discarded after a rejection.
pub fn check_session(trials: &[Trial], reference: &Reference, mut previous_end: u128)
    -> Checked<Stats>
{
    let mut result = None;
    for trial in trials {
        let stats = check_trial(trial, reference, previous_end)?;
        require(trial.matches_replay(&trials[0]), "MTP rollout changed between trials")?;
        previous_end = u128::from(trial.start_ns) + trial.elapsed_ns;
        result = Some(stats);
    }
    result.ok_or("missing trials")
}

fn simple(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Check the session, then write it to a new file. An existing file is an error.
pub fn write(path: &Path, method: &str, arm: &str, trials: &[Trial], calls: &Dispatches,
             reference: &Reference, previous_end: u128) -> io::Result<Stats>
{
    write_labeled(path, method, &vec![arm; trials.len()], trials, calls, reference, previous_end)
}

pub fn write_labeled(path: &Path, method: &str, arms: &[&str], trials: &[Trial], calls: &Dispatches,
                     reference: &Reference, previous_end: u128) -> io::Result<Stats>
{
    write_per_trial(path, method, arms, trials, &vec![*calls; trials.len()], reference, previous_end)
}

/// A reordered schedule may remove a different number of dispatches in each arm.
pub fn write_per_trial(path: &Path, method: &str, arms: &[&str], trials: &[Trial], calls: &[Dispatches],
                       reference: &Reference, previous_end: u128) -> io::Result<Stats>
{
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    let stats = check_session(trials, reference, previous_end).map_err(invalid)?;
    if !simple(method) || arms.len() != trials.len() || !arms.iter().all(|a| simple(a)) {
        return Err(invalid("invalid method or arm name"));
    }
    if calls.len() != trials.len() || calls.iter().any(|d|
        [d.serial, d.verify, d.draft, d.prime].iter().any(|n| !(1..=4096).contains(n))) {
        return Err(invalid("invalid dispatch counts"));
    }
    let mut text = format!("{{\"method\": \"{method}\", \"seed\": {SEED}, \
                            \"backend\": \"level_zero\", \"trials\": [");
    for (i, trial) in trials.iter().enumerate() {
        let separator = if i == 0 { "\n" } else { ",\n" };
        write!(text, "{separator}{}", json(arms[i], trial, &calls[i])).unwrap();
    }
    text.push_str("\n]}\n");
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    Ok(stats)
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;

