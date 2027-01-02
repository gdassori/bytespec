//! Milestone benchmark records: a 1,000-token prompt, then 256 decoded tokens.
//! Every interval comes from the run. This module does not measure anything.
//! Build it against the b3 library: rustc --edition=2021 --test --extern b3=libb3.rlib milestone.rs
use b3::{engine::{BlockProfile, LaunchCost, LayersProfile, RowsProfile, StepsProfile, WideProfile}, Run, Step, GROUP, VOCAB, WINDOW};
use std::fmt::Write as _;

pub const PROMPT: usize = 1000;
/// Tokens after the first prediction, which belongs to the prefill.
/// Context tokens that must repeat before a block copies what followed them.
pub const COPY: usize = 5;
pub const DECODE: usize = 256;
/// Shorter prompts: the first tokens of the same prompt, with no decoding.
pub const LENGTHS: [usize; 2] = [64, 512];
const SECTION: usize = 64;
/// Generated tokens of each chat answer, after its first prediction.
pub const CHAT: usize = 128;

type Checked<T> = Result<T, &'static str>;

fn require(ok: bool, message: &'static str) -> Checked<()> {
    if ok { Ok(()) } else { Err(message) }
}

/// Exactly 1,000 little-endian token IDs below the vocabulary size.
pub fn prompt(bytes: &[u8]) -> Checked<Vec<u32>> {
    require(bytes.len() == 4 * PROMPT, "the prompt file must hold exactly 4000 bytes")?;
    let ids: Vec<_> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    require(ids.iter().all(|&id| id < VOCAB), "a prompt token is outside the vocabulary")?;
    Ok(ids)
}

/// The user messages of the chat, one line of token IDs each. Other programs
/// run the same messages. See prompts/README.md.
pub fn chat_rounds() -> Checked<Vec<Vec<u32>>> {
    let rounds: Vec<Vec<u32>> = include_str!("prompts/chat-ids.txt").lines()
        .map(|line| line.split(' ').map(|id| id.parse().unwrap_or(VOCAB)).collect()).collect();
    require(rounds.len() == 4 && rounds.iter().flatten().all(|&id| id < VOCAB), "the chat messages are not valid")?;
    let total: usize = rounds.iter().map(|r| r.len() + CHAT + 1).sum();
    require(total <= PROMPT + DECODE + 1, "the chat does not fit the context")?;
    Ok(rounds)
}

/// The first prediction and the decoded tokens, as hashed for output_sha256.
pub fn output(run: &Run) -> Vec<u8> {
    std::iter::once(run.first).chain(run.tokens.iter().copied()).flat_map(u32::to_le_bytes).collect()
}

/// Context positions that attention can see, rejected proposals included.
/// The last input of a block sits at position `prompt - 1 + cursor + batch`.
pub fn visible(prompt: usize, steps: &[Step]) -> usize {
    prompt + steps.iter().map(|s| s.cursor + s.batch).max().unwrap_or(0)
}

fn same_trace(a: &Run, b: &Run) -> bool {
    a.first == b.first && a.tokens == b.tokens && a.steps.len() == b.steps.len()
        && a.steps.iter().zip(&b.steps).all(|(x, y)| {
            x.cursor == y.cursor && x.batch == y.batch && x.committed == y.committed
                && x.proposals == y.proposals && x.winners == y.winners
        })
}

fn prefill_intervals(run: &Run) -> bool {
    run.first_token_ns > 0 && run.first_token_ns <= run.warm_ns
        && u128::from(run.draft_ns) + u128::from(run.prefill_queue_ns) <= run.first_token_ns
        && u128::from(run.late_draft_ns) <= run.warm_ns - run.first_token_ns
}

/// Accept a trial only if it repeats the serial reference and, after the
/// first trial, the same blocks. `limit` bounds the visible positions.
pub fn check(run: &Run, reference: &[u32], earlier: Option<&Run>, limit: usize) -> Checked<()> {
    require(reference.len() == DECODE + 1 && run.tokens.len() == DECODE, "unexpected token count")?;
    require(run.first == reference[0] && run.tokens == reference[1..],
            "speculative tokens differ from the serial reference")?;
    require(reference.iter().all(|&id| id < VOCAB), "a token is outside the vocabulary")?;
    check_blocks(run, DECODE)?;
    require(visible(PROMPT, &run.steps) <= limit, "visible positions exceed the dense attention limit")?;
    require(run.elapsed_ns > 0 && prefill_intervals(run), "inconsistent intervals")?;
    require(earlier.map_or(true, |first| same_trace(first, run)), "trials differ")
}

/// Every block commits its matching prefix, and together they cover `count` tokens.
fn check_blocks(run: &Run, count: usize) -> Checked<()> {
    let mut cursor = 0;
    for s in &run.steps {
        let batch = if count - cursor >= 3 { 3 } else { 1 };
        require(s.cursor == cursor && s.batch == batch && (1..=batch).contains(&s.committed),
                "blocks do not follow the committed cursor")?;
        let n = s.committed;
        require(cursor + n <= count && s.winners[..n] == run.tokens[cursor..cursor + n]
                && s.proposals[..n - 1] == s.winners[..n - 1]
                && (n == batch || s.proposals[n - 1] != s.winners[n - 1]),
                "a block does not commit its matching prefix")?;
        cursor += n;
    }
    require(cursor == count, "blocks do not cover the decoded tokens")
}

/// Accept a chat only if every answer repeats one serial pass over the whole
/// transcript. `winners[i]` is the serial prediction after transcript token `i`.
pub fn check_chat(runs: &[Run], rounds: &[Vec<u32>], winners: &[u32], earlier: Option<&[Run]>) -> Checked<()> {
    require(runs.len() == rounds.len(), "unexpected number of answers")?;
    let mut end = 0;
    for (run, round) in runs.iter().zip(rounds) {
        end += round.len();
        require(run.tokens.len() == CHAT && end + CHAT <= winners.len(), "unexpected token count")?;
        require(run.first < VOCAB && run.first == winners[end - 1] && run.tokens == winners[end..end + CHAT],
                "a chat answer differs from the serial reference")?;
        check_blocks(run, CHAT)?;
        require(run.elapsed_ns > 0 && prefill_intervals(run), "inconsistent intervals")?;
        end += CHAT + 1;
    }
    require(winners.len() + 1 == end, "the serial reference does not cover the chat")?;
    require(earlier.map_or(true, |e| e.len() == runs.len() && e.iter().zip(runs).all(|(a, b)| same_trace(a, b))),
            "chats differ")
}

/// One line per message: the tokens that were new, with the last one of the
/// previous answer, the wait for the first token and the decode speed.
/// `name` is the record name: `chat`, or `best_chat` with every opt-in path.
pub fn chat_records(name: &str, trial: usize, runs: &[Run], rounds: &[Vec<u32>]) -> String {
    let (mut out, mut context) = (String::new(), 0);
    for (i, (run, round)) in runs.iter().zip(rounds).enumerate() {
        context += round.len();
        let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
        let accepted: usize = run.steps.iter().map(|s| s.committed - 1).sum();
        let proposed: usize = run.steps.iter().map(|s| s.batch - 1).sum();
        writeln!(out, "{name} trial={trial} message={i} new_tokens={} context={context} first_token_ns={} tokens={CHAT} \
                       decode_wall_ns={wall} decode_tok_s={:.5} accepted={accepted} proposed={proposed}",
                 round.len() + usize::from(i > 0), run.reset_ns + run.first_token_ns, rate(CHAT, wall)).unwrap();
        context += CHAT + 1;
    }
    out
}

/// Accept a shorter prompt only if it predicts the same first token as the
/// serial reference after `tokens` inputs. `winners` holds one per input.
pub fn check_length(run: &Run, tokens: usize, winners: &[u32]) -> Checked<()> {
    require(LENGTHS.contains(&tokens) && winners.len() == PROMPT + DECODE, "unexpected prompt length")?;
    require(run.tokens.is_empty() && run.steps.is_empty(), "a shorter prompt decoded tokens")?;
    require(run.first < VOCAB && run.first == winners[tokens - 1],
            "the first token differs from the serial reference")?;
    require(prefill_intervals(run), "inconsistent intervals")
}

pub fn header(prompt_sha256: &str, capacity: u32, top_k: u32) -> String {
    format!("milestone prompt_sha256={prompt_sha256} prompt_tokens={PROMPT} decode_tokens={DECODE} \
             capacity={capacity} top_k={top_k} arm=narrow_mtp\n")
}

fn rate(tokens: usize, ns: u128) -> f64 {
    tokens as f64 * 1e9 / ns as f64
}

/// The prefill, four decode sections and the total of one checked trial.
/// A block belongs to the section that holds its first token, so a section
/// can commit a few tokens more or fewer than 64.
pub fn records(trial: usize, run: &Run, output_sha256: &str, peak_rss_bytes: u64) -> String {
    let mut out = String::new();
    // The prefill ends when the host knows the first token. The draft rows
    // of a final full window and the decode loop follow on the decode clock.
    let prefill = run.first_token_ns;
    writeln!(out, "prefill trial={trial} wall_ns={prefill} queue_ns={} draft_ns={} tok_s={:.5} first_token_ns={}",
             run.prefill_queue_ns, run.draft_ns, rate(PROMPT, prefill), run.reset_ns + prefill).unwrap();
    for section in 0..DECODE / SECTION {
        let blocks = || run.steps.iter().filter(move |s| s.cursor / SECTION == section);
        let start = blocks().next().map_or(section * SECTION, |s| s.cursor);
        let tokens: usize = blocks().map(|s| s.committed).sum();
        let wall: u128 = blocks().map(|s| s.wall_ns).sum();
        let queue: u64 = blocks().map(|s| s.verify_ns).sum();
        let accepted: usize = blocks().map(|s| s.committed - 1).sum();
        let proposed: usize = blocks().map(|s| s.batch - 1).sum();
        writeln!(out, "decode trial={trial} section={section} start_token={start} tokens={tokens} wall_ns={wall} \
                       queue_ns={queue} accepted={accepted} proposed={proposed} tok_s={:.5}",
                 rate(tokens, wall)).unwrap();
    }
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    writeln!(out, "total trial={trial} decode_wall_ns={wall} decode_tok_s={:.5} output_sha256={output_sha256} \
                   peak_rss_bytes={peak_rss_bytes}", rate(DECODE, wall)).unwrap();
    out
}

/// A trial with copied proposals passes the checks of any other trial. Its
/// blocks can differ from those of the control, but its tokens cannot.
pub fn check_copy(run: &Run, reference: &[u32], control: &Run, limit: usize) -> Checked<()> {
    check(run, reference, None, limit)?;
    require(run.first == control.first && run.tokens == control.tokens, "copying changed the output")
}

/// One checked trial with copied proposals: its decode speed on the clock of
/// `records`, and the blocks of three that copied or drafted their proposals.
pub fn copy_record(trial: usize, order: usize, run: &Run) -> String {
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    let mut out = format!("copy trial={trial} order={order} decode_wall_ns={wall} decode_tok_s={:.5}", rate(DECODE, wall));
    for (name, copied) in [("copied", true), ("drafted", false)] {
        let blocks = || run.steps.iter().filter(move |s| s.batch == 3 && s.copied == copied);
        let accepted: usize = blocks().map(|s| s.committed - 1).sum();
        let draft: u64 = blocks().map(|s| s.draft_wall_ns).sum();
        write!(out, " {name}_blocks={} {name}_accepted={accepted} {name}_draft_ns={draft}", blocks().count()).unwrap();
    }
    out + "\n"
}

/// One checked trial on the attention list: both clocks of `records`, the
/// queue time of the prefill and that of the decode blocks of three. Its
/// blocks must equal those of the control, so the queue times compare alike.
pub fn attention_record(trial: usize, position: usize, run: &Run) -> String {
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    let blocks = || run.steps.iter().filter(|s| s.batch == 3);
    format!("attention trial={trial} position={position} prefill_wall_ns={} prefill_queue_ns={} prefill_tok_s={:.5} \
             decode_wall_ns={wall} decode_tok_s={:.5} blocks={} block_queue_ns={}\n",
            run.first_token_ns, run.prefill_queue_ns, rate(PROMPT, run.first_token_ns), rate(DECODE, wall),
            blocks().count(), blocks().map(|s| s.verify_ns).sum::<u64>())
}

/// One checked trial that read the prompt on the wide list, in windows of 16
/// positions: the wait for the first token, its queue time and the speed.
/// Its tokens and blocks must equal those of the control.
pub fn wide_record(trial: usize, position: usize, run: &Run) -> String {
    format!("wide trial={trial} position={position} prefill_wall_ns={} prefill_queue_ns={} prefill_tok_s={:.5}\n",
            run.first_token_ns, run.prefill_queue_ns, rate(PROMPT, run.first_token_ns))
}

/// One checked trial on the wide list with the draft rows of each window in
/// one submission (GUI-248). `draft_ns` is the wall time of the row gathers
/// and draft lists before the first token, as in the `prefill` lines.
pub fn rows_record(trial: usize, run: &Run) -> String {
    format!("rows trial={trial} prefill_wall_ns={} prefill_queue_ns={} draft_ns={} prefill_tok_s={:.5}\n",
            run.first_token_ns, run.prefill_queue_ns, run.draft_ns, rate(PROMPT, run.first_token_ns))
}

/// One untimed pass over the prompt on the twin of the wide list with
/// timestamps (GUI-248): the windows, their positions and queue time, then
/// the timestamp ticks and the launches per window of each operation class.
pub fn profile_record(p: &WideProfile) -> String {
    let mut text = format!("wide_profile windows={} positions={} queue_ns={}", p.windows,
                           p.windows as usize * WINDOW, p.queue_ns);
    for (i, class) in ["dense", "router", "experts", "attention", "state", "small"].into_iter().enumerate() {
        text += &format!(" {class}_ticks={} {class}_launches={}", p.ticks[i], p.launches[i]);
    }
    text + "\n"
}

/// The windows of `profile_record` by shape: ticks and launches per window
/// of each dense shape, the router and the three expert launches, then of
/// every other operation that the list launches, by its number. `arm` names
/// the dense kernels: 1, `dense_w8` for at most 512 rows, since the run
/// that compared three arms.
pub fn shapes_record(arm: u32, p: &WideProfile) -> String {
    format!("wide_shapes arm={arm} windows={} queue_ns={}", p.windows, p.queue_ns)
        + &shapes(&p.shape_ticks, &p.shape_launches)
}

fn shapes(ticks: &[u64], launches: &[u32]) -> String {
    const NAMES: [&str; 11] = ["qkv", "mixer_down", "mixer_up", "ssm", "shared", "attention", "rest",
                               "router", "items", "expert_gu", "expert_down"];
    let mut text = String::new();
    for (i, (ticks, &launches)) in ticks.iter().zip(launches).enumerate() {
        match NAMES.get(i) {
            Some(class) => text += &format!(" {class}_ticks={ticks} {class}_launches={launches}"),
            None if launches != 0 => {
                text += &format!(" op{0}_ticks={ticks} op{0}_launches={launches}", i - NAMES.len());
            }
            None => {}
        }
    }
    text + "\n"
}

/// One checked trial in layer-major order (GUI-248): groups of 128
/// positions on the group list, the rest of the prompt on the wide list,
/// with batched draft rows. The fields are those of `rows_record`.
pub fn layers_record(trial: usize, run: &Run) -> String {
    format!("layers trial={trial} prefill_wall_ns={} prefill_queue_ns={} draft_ns={} prefill_tok_s={:.5}\n",
            run.first_token_ns, run.prefill_queue_ns, run.draft_ns, rate(PROMPT, run.first_token_ns))
}

/// The same record for the run with expert items of at most four
/// positions (GUI-248): `_four` follows the name of the line.
pub fn four(line: &str) -> String {
    let (name, fields) = line.split_once(' ').unwrap_or((line, ""));
    format!("{name}_four {fields}")
}

/// One untimed pass over the prompt with its groups on the twin of the
/// group list: the groups, their positions and queue time, then ticks and
/// launches per group by the shape classes of `shapes_record`.
pub fn layers_profile_record(p: &LayersProfile) -> String {
    format!("layers_shapes groups={} positions={} queue_ns={}", p.groups, p.groups as usize * GROUP, p.queue_ns)
        + &shapes(&p.ticks, &p.launches)
}

/// One untimed pass over the prompt with the draft rows of every window on
/// the twin of their list (GUI-248): the windows, their rows and queue
/// time, then the ticks of the stage launch and of each prime command.
pub fn rows_profile_record(p: &RowsProfile) -> String {
    let mut text = format!("rows_profile windows={} rows={} queue_ns={} stage_ticks={}", p.windows,
                           p.windows as usize * WINDOW, p.queue_ns, p.stage_ticks);
    for (i, ticks) in p.ticks.iter().enumerate() { text += &format!(" c{i}_ticks={ticks}"); }
    text + "\n"
}

/// One untimed decode with its verified blocks of three on the twin of the
/// attention list with a timestamp per level (GUI-165), after the same
/// decode on the plain list: the blocks and queue time of both, then the
/// timestamp ticks of each level class over the traced blocks and its
/// levels and launches in one block.
pub fn block_record(p: &BlockProfile) -> String {
    let mut text = format!("block_profile blocks={} queue_ns={} plain_blocks={} plain_queue_ns={}",
                           p.blocks[0], p.queue_ns[0], p.blocks[1], p.queue_ns[1]);
    for (i, class) in ["small", "state", "dense", "router", "mixer", "qkv", "attention", "expert_down",
                       "expert_gu", "head"].into_iter().enumerate() {
        text += &format!(" {class}_ticks={} {class}_levels={} {class}_launches={}",
                         p.ticks[i], p.levels[i], p.launches[i]);
    }
    text + "\n"
}

/// The launch control of a decode block: its launches and barriers, the
/// queue times of the list with those barriers and of the list with one
/// barrier, and the median of each per launch.
pub fn launch_record(c: &LaunchCost) -> String {
    let list = |wall: &[u64]| wall.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    let median = |wall: &[u64]| {
        let mut sorted = wall.to_vec();
        sorted.sort_unstable();
        sorted.get(sorted.len() / 2).map_or(0.0, |&ns| ns as f64 / f64::from(c.launches.max(1)))
    };
    format!("launch_cost launches={} barriers={} barrier_list_ns={} free_list_ns={} \
             barrier_list_ns_per_launch={:.1} free_list_ns_per_launch={:.1}\n",
            c.launches, c.barriers, list(&c.wall_ns[0]), list(&c.wall_ns[1]),
            median(&c.wall_ns[0]), median(&c.wall_ns[1]))
}

/// One checked trial with every opt-in path at once: wide prompt windows,
/// groups of 128 positions, batched draft rows, the attention kernels for
/// long contexts and copied proposals.
pub fn best_record(trial: usize, position: usize, run: &Run) -> String {
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    let blocks = |copied| run.steps.iter().filter(move |s| s.batch == 3 && s.copied == copied).count();
    format!("best trial={trial} position={position} prefill_wall_ns={} prefill_tok_s={:.5} \
             decode_wall_ns={wall} decode_tok_s={:.5} copied_blocks={} drafted_blocks={}\n",
            run.first_token_ns, rate(PROMPT, run.first_token_ns), rate(DECODE, wall), blocks(true), blocks(false))
}

/// The 257 generated token IDs, so that the text can be read after the run.
/// Every checked trial returns the same ones.
/// Where the decode wall time of a timed run went (GUI-165). `late_ns`,
/// the four wall fields and `remainder_ns` add up to `decode_wall_ns`. A
/// queue field lies inside the wall field before it, or inside
/// `draft_wall_ns` for the full steps and the rows of copied blocks.
pub fn split_record(trial: usize, run: &Run) -> String {
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    let sum = |f: fn(&Step) -> u64| run.steps.iter().map(f).sum::<u64>();
    let full = run.steps.iter().filter(|s| !s.copied).map(|s| s.batch - 1).sum::<usize>();
    let rows = run.steps.iter().filter(|s| s.row_ns != 0).count();
    let primes = run.steps.iter().map(|s| s.committed - 1).sum::<usize>();
    let parts = [sum(|s| s.draft_wall_ns), sum(|s| s.gather_ns), sum(|s| s.verify_wall_ns), sum(|s| s.prime_wall_ns)];
    let remainder = run.elapsed_ns - parts.iter().map(|&ns| ns as u128).sum::<u128>();
    format!("split trial={trial} decode_wall_ns={wall} late_ns={} late_draft_ns={} steps={} \
             draft_wall_ns={} full_steps={full} full_queue_ns={} row_primes={rows} row_queue_ns={} \
             gather_ns={} verify_wall_ns={} verify_queue_ns={} prime_wall_ns={} primes={primes} \
             prime_queue_ns={} remainder_ns={remainder}\n",
            run.warm_ns - run.first_token_ns, run.late_draft_ns, run.steps.len(), parts[0],
            sum(|s| s.predict_ns[0] + s.predict_ns[1]), sum(|s| s.row_ns), parts[1], parts[2],
            sum(|s| s.verify_ns), parts[3], sum(|s| s.prime_ns[0] + s.prime_ns[1]))
}

/// One checked trial of the best path with an exact change of its draft
/// steps (GUI-165), next to the `best` run of the same trial. `applied`
/// says whether the change ran, `same_blocks` whether every block has the
/// size, the acceptance and the origin of the control. The other fields
/// are those of `split_record`.
pub fn draft_exact_record(trial: usize, change: &str, applied: bool, run: &Run, control: &Run) -> String {
    let wall = run.elapsed_ns + run.warm_ns - run.first_token_ns;
    let sum = |f: fn(&Step) -> u64| run.steps.iter().map(f).sum::<u64>();
    let blocks = |r: &Run| r.steps.iter().map(|s| (s.batch, s.committed, s.copied)).collect::<Vec<_>>();
    let full = run.steps.iter().filter(|s| !s.copied).map(|s| s.batch - 1).sum::<usize>();
    let rows = run.steps.iter().filter(|s| s.row_ns != 0).count();
    let primes = run.steps.iter().map(|s| s.committed - 1).sum::<usize>();
    format!("draft_exact trial={trial} change={change} applied={} same_blocks={} decode_wall_ns={wall} \
             decode_tok_s={:.5} draft_wall_ns={} full_steps={full} full_queue_ns={} row_primes={rows} \
             row_queue_ns={} prime_wall_ns={} primes={primes} prime_queue_ns={}\n",
            applied as u8, (blocks(run) == blocks(control)) as u8, rate(DECODE, wall), sum(|s| s.draft_wall_ns),
            sum(|s| s.predict_ns[0] + s.predict_ns[1]), sum(|s| s.row_ns), sum(|s| s.prime_wall_ns),
            sum(|s| s.prime_ns[0] + s.prime_ns[1]))
}

/// The draft steps of one untimed decode by command (GUI-165): a line for
/// the full steps and one for the primes. `wall_ns` is the host time of
/// the code around those steps in `run`, `queue_ns` their queue time with
/// the timestamps. Command 2 is folded into command 1, and a prime ends
/// after command 11. `suffix` names a second profile, with the exact
/// changes of the draft steps: its query-free primes never run command 8.
pub fn steps_record(suffix: &str, run: &Run, p: &StepsProfile) -> String {
    let sum = |f: fn(&Step) -> u64| run.steps.iter().map(f).sum::<u64>();
    let wall = [sum(|s| if s.copied { 0 } else { s.draft_wall_ns }),
                sum(|s| s.prime_wall_ns + if s.copied { s.draft_wall_ns } else { 0 })];
    let mut text = String::new();
    for (kind, name) in ["draft_full", "draft_prime"].into_iter().enumerate() {
        write!(text, "{name}{suffix} steps={} wall_ns={} queue_ns={}", p.steps[kind], wall[kind], p.queue_ns[kind]).unwrap();
        for (i, ticks) in p.ticks[kind].iter().take(if kind == 0 { 41 } else { 12 }).enumerate() {
            write!(text, " c{i}_ticks={ticks}").unwrap();
        }
        text += "\n";
    }
    text
}

pub fn output_record(run: &Run) -> String {
    let ids: Vec<_> = std::iter::once(run.first).chain(run.tokens.iter().copied()).map(|id| id.to_string()).collect();
    format!("output tokens={} ids={}\n", ids.len(), ids.join(","))
}

/// The prefill of one checked shorter prompt, timed like the long one.
pub fn length_record(trial: usize, tokens: usize, run: &Run) -> String {
    let wall = run.first_token_ns;
    format!("prompt_length trial={trial} tokens={tokens} wall_ns={wall} queue_ns={} draft_ns={} tok_s={:.5}\n",
            run.prefill_queue_ns, run.draft_ns, rate(tokens, wall))
}

/// The largest drop in available system memory since before the model load.
pub fn memory_record(before_kib: u64, samples_kib: &[u64]) -> Option<String> {
    let lowest = *samples_kib.iter().min()?;
    Some(format!("memory samples={} before_kib={before_kib} lowest_kib={lowest} peak_use_bytes={}\n",
                 samples_kib.len(), before_kib.saturating_sub(lowest) * 1024))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Token i is 1000+i. Blocks commit the given counts in turn.
    fn run(commits: &[usize]) -> Run {
        let tokens: Vec<u32> = (0..DECODE as u32).map(|i| 1000 + i).collect();
        let (mut steps, mut cursor) = (Vec::new(), 0);
        while cursor < DECODE {
            let batch = if DECODE - cursor >= 3 { 3 } else { 1 };
            let committed = commits[steps.len() % commits.len()].min(batch);
            let mut s = Step { cursor, batch, committed, verify_ns: 7, wall_ns: 10, ..Step::default() };
            for j in 0..batch {
                s.winners[j] = if j < committed { tokens[cursor + j] } else { 5 };
                if j + 1 < batch { s.proposals[j] = if j + 1 < committed { s.winners[j] } else { 9 }; }
            }
            steps.push(s);
            cursor += committed;
        }
        Run { first: 999, tokens, steps, elapsed_ns: 2_000_000_000, warm_ns: 5_000_000_100, start_ns: 1,
              first_token_ns: 5_000_000_000, prefill_queue_ns: 4_000_000_000, draft_ns: 600, late_draft_ns: 60, reset_ns: 50 }
    }

    fn reference() -> Vec<u32> { (999..1000 + DECODE as u32).collect() }

    #[test]
    fn prompt_must_be_exact() {
        let mut bytes: Vec<u8> = (0..PROMPT as u32).flat_map(|i| (i * 248).to_le_bytes()).collect();
        assert_eq!(prompt(&bytes).unwrap()[999], 999 * 248);
        bytes[3996..].copy_from_slice(&(VOCAB - 1).to_le_bytes());
        assert_eq!(prompt(&bytes).unwrap()[999], VOCAB - 1);
        bytes[3996..].copy_from_slice(&VOCAB.to_le_bytes());
        assert!(prompt(&bytes).is_err());
        bytes[3996..].copy_from_slice(&7u32.to_le_bytes());
        assert!(prompt(&bytes[..3996]).is_err() && prompt(&bytes[..3999]).is_err());
        bytes.extend([0; 4]);
        assert!(prompt(&bytes).is_err() && prompt(&[]).is_err());
    }

    #[test]
    fn copied_blocks_are_counted_apart() {
        let mut r = run(&[3, 1, 2]);
        for s in &mut r.steps { s.draft_wall_ns = 10; }
        for s in r.steps.iter_mut().step_by(3) { (s.copied, s.draft_wall_ns) = (true, 2); }
        // 127 blocks of three commit 3, 1 and 2 tokens in turn. Every third one copied.
        let text = copy_record(1, 5, &r);
        assert!(text.starts_with("copy trial=1 order=5 decode_wall_ns="), "{text}");
        assert!(text.ends_with(" copied_blocks=43 copied_accepted=86 copied_draft_ns=86 \
                                drafted_blocks=84 drafted_accepted=42 drafted_draft_ns=840\n"), "{text}");
        // The serial tail is not a block, copied or not.
        r.steps.last_mut().unwrap().copied = true;
        assert!(copy_record(1, 5, &r).contains(" copied_blocks=43 "));
    }

    #[test]
    fn attention_record_counts_blocks_of_three() {
        assert_eq!(attention_record(1, 0, &run(&[3])),
                   "attention trial=1 position=0 prefill_wall_ns=5000000000 prefill_queue_ns=4000000000 \
                    prefill_tok_s=200.00000 decode_wall_ns=2000000100 decode_tok_s=127.99999 blocks=85 block_queue_ns=595\n");
    }

    #[test]
    fn rows_record_reports_the_prefill_and_the_draft_rows() {
        let mut batched = run(&[3]);
        batched.draft_ns = 77;
        assert_eq!(rows_record(1, &batched),
                   "rows trial=1 prefill_wall_ns=5000000000 prefill_queue_ns=4000000000 draft_ns=77 \
                    prefill_tok_s=200.00000\n");
    }

    #[test]
    fn block_record_lists_every_class() {
        let p = BlockProfile { blocks: [21, 22], queue_ns: [9, 8], ticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                               levels: [11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                               launches: [31, 32, 33, 34, 35, 36, 37, 38, 39, 40] };
        assert_eq!(block_record(&p),
                   "block_profile blocks=21 queue_ns=9 plain_blocks=22 plain_queue_ns=8 \
                    small_ticks=1 small_levels=11 small_launches=31 state_ticks=2 state_levels=12 state_launches=32 \
                    dense_ticks=3 dense_levels=13 dense_launches=33 router_ticks=4 router_levels=14 router_launches=34 \
                    mixer_ticks=5 mixer_levels=15 mixer_launches=35 qkv_ticks=6 qkv_levels=16 qkv_launches=36 \
                    attention_ticks=7 attention_levels=17 attention_launches=37 \
                    expert_down_ticks=8 expert_down_levels=18 expert_down_launches=38 \
                    expert_gu_ticks=9 expert_gu_levels=19 expert_gu_launches=39 \
                    head_ticks=10 head_levels=20 head_launches=40\n");
    }

    #[test]
    fn launch_record_keeps_samples_and_medians() {
        let c = LaunchCost { launches: 1000, barriers: 400, wall_ns: [vec![9_000_000, 7_000_000, 8_000_000],
                                                                   vec![2_500_000, 1_500_000, 3_500_000]] };
        assert_eq!(launch_record(&c),
                   "launch_cost launches=1000 barriers=400 barrier_list_ns=9000000,7000000,8000000 \
                    free_list_ns=2500000,1500000,3500000 barrier_list_ns_per_launch=8000.0 \
                    free_list_ns_per_launch=2500.0\n");
    }

    #[test]
    fn profile_record_lists_every_class() {
        let (mut shape_ticks, mut shape_launches) = ([0; b3::engine::SHAPES], [0; b3::engine::SHAPES]);
        for i in 0..11 { (shape_ticks[i], shape_launches[i]) = (i as u64 + 1, 20 + i as u32); }
        (shape_ticks[11 + 4], shape_launches[11 + 4]) = (77, 3);
        shape_ticks[11 + 5] = 5; // No launch, no field.
        (shape_ticks[30], shape_launches[30]) = (88, 1);
        let p = WideProfile { windows: 62, queue_ns: 9, ticks: [1, 2, 3, 4, 5, 6], launches: [7, 8, 9, 10, 11, 12],
                              shape_ticks, shape_launches };
        assert_eq!(shapes_record(2, &p),
                   "wide_shapes arm=2 windows=62 queue_ns=9 qkv_ticks=1 qkv_launches=20 mixer_down_ticks=2 mixer_down_launches=21 \
                    mixer_up_ticks=3 mixer_up_launches=22 ssm_ticks=4 ssm_launches=23 shared_ticks=5 shared_launches=24 \
                    attention_ticks=6 attention_launches=25 rest_ticks=7 rest_launches=26 \
                    router_ticks=8 router_launches=27 items_ticks=9 items_launches=28 \
                    expert_gu_ticks=10 expert_gu_launches=29 expert_down_ticks=11 expert_down_launches=30 \
                    op4_ticks=77 op4_launches=3 op19_ticks=88 op19_launches=1\n");
        // The groups of the layer-major path have the same classes.
        let layers = LayersProfile { groups: 7, queue_ns: 9, ticks: p.shape_ticks, launches: p.shape_launches };
        assert_eq!(layers_profile_record(&layers),
                   shapes_record(2, &p).replace("wide_shapes arm=2 windows=62", "layers_shapes groups=7 positions=896"));
        assert_eq!(layers_record(2, &run(&[3])),
                   "layers trial=2 prefill_wall_ns=5000000000 prefill_queue_ns=4000000000 draft_ns=600 \
                    prefill_tok_s=200.00000\n");
        let rows = RowsProfile { windows: 62, queue_ns: 9, ticks: [1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12], stage_ticks: 13 };
        assert_eq!(rows_profile_record(&rows),
                   "rows_profile windows=62 rows=992 queue_ns=9 stage_ticks=13 c0_ticks=1 c1_ticks=2 c2_ticks=0 \
                    c3_ticks=4 c4_ticks=5 c5_ticks=6 c6_ticks=7 c7_ticks=8 c8_ticks=9 c9_ticks=10 c10_ticks=11 \
                    c11_ticks=12\n");
        assert_eq!(profile_record(&p),
                   "wide_profile windows=62 positions=992 queue_ns=9 dense_ticks=1 dense_launches=7 \
                    router_ticks=2 router_launches=8 experts_ticks=3 experts_launches=9 \
                    attention_ticks=4 attention_launches=10 state_ticks=5 state_launches=11 \
                    small_ticks=6 small_launches=12\n");
    }

    #[test]
    fn wide_record_reports_the_prefill() {
        assert_eq!(wide_record(2, 3, &run(&[3])),
                   "wide trial=2 position=3 prefill_wall_ns=5000000000 prefill_queue_ns=4000000000 \
                    prefill_tok_s=200.00000\n");
    }

    #[test]
    fn split_record_adds_up_to_the_decode_wall_time() {
        let mut best = run(&[3, 1]);
        for (i, s) in best.steps.iter_mut().enumerate() {
            (s.draft_wall_ns, s.gather_ns, s.verify_wall_ns, s.prime_wall_ns) = (30, 2, 8, 5);
            s.copied = i % 4 == 0 && s.batch == 3;
            if s.copied { s.row_ns = 3; } else { s.predict_ns = [11, 12]; }
            if s.committed == 3 { s.prime_ns = [2, 2]; }
        }
        let line = split_record(1, &best);
        let field = |name: &str| -> u128 {
            line.split(' ').find_map(|f| f.strip_prefix(name)).unwrap().trim().parse().unwrap()
        };
        assert!(line.starts_with("split trial=1 decode_wall_ns=2000000100 late_ns=100 late_draft_ns=60 steps=128 \
                                  draft_wall_ns=3840 full_steps=190 full_queue_ns=2208 row_primes=32 row_queue_ns=96 \
                                  gather_ns=256 verify_wall_ns=1024 verify_queue_ns=896 prime_wall_ns=640 primes=128 \
                                  prime_queue_ns=256 remainder_ns=1999994240\n"), "{line}");
        assert_eq!(field("late_ns=") + field("draft_wall_ns=") + field("gather_ns=") + field("verify_wall_ns=")
                   + field("prime_wall_ns=") + field("remainder_ns="), field("decode_wall_ns="));
    }

    #[test]
    fn draft_exact_record_compares_the_blocks_with_the_control() {
        let mut control = run(&[3, 1]);
        for s in &mut control.steps { (s.draft_wall_ns, s.prime_wall_ns, s.predict_ns, s.prime_ns) = (30, 5, [9, 8], [2, 1]); }
        let mut exact = run(&[3, 1]);
        for s in &mut exact.steps { (s.draft_wall_ns, s.prime_wall_ns, s.predict_ns, s.prime_ns) = (30, 5, [9, 8], [2, 1]); }
        assert_eq!(draft_exact_record(2, "kv_prime", true, &exact, &control),
                   "draft_exact trial=2 change=kv_prime applied=1 same_blocks=1 decode_wall_ns=2000000100 \
                    decode_tok_s=127.99999 draft_wall_ns=3840 full_steps=254 full_queue_ns=2176 row_primes=0 \
                    row_queue_ns=0 prime_wall_ns=640 primes=128 prime_queue_ns=384\n");
        exact.steps[0].copied = true;
        assert!(draft_exact_record(0, "kv_prime", false, &exact, &control).contains(" applied=0 same_blocks=0 "));
    }

    #[test]
    fn four_renames_a_line_and_keeps_its_fields() {
        assert_eq!(four(&layers_record(1, &run(&[3]))), layers_record(1, &run(&[3])).replacen("layers ", "layers_four ", 1));
        assert!(four("layers_shapes groups=7 positions=896\n").starts_with("layers_shapes_four groups=7 "));
    }

    #[test]
    fn steps_record_has_a_line_for_full_steps_and_one_for_primes() {
        let mut best = run(&[3]);
        for s in &mut best.steps { (s.draft_wall_ns, s.prime_wall_ns) = (30, 5); }
        best.steps[0].copied = true;
        let mut p = StepsProfile { steps: [170, 171], queue_ns: [7, 9], ticks: [[0; 41]; 2] };
        for i in 0..41 { p.ticks[0][i] = i as u64; p.ticks[1][i] = 100 + i as u64; }
        (p.ticks[0][2], p.ticks[1][2]) = (0, 0);
        assert!(steps_record("_exact", &best, &p).lines().nth(1).unwrap().starts_with("draft_prime_exact steps=171 "));
        let text = steps_record("", &best, &p);
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("draft_full steps=170 wall_ns=2550 queue_ns=7 c0_ticks=0 c1_ticks=1 c2_ticks=0 c3_ticks=3 "));
        assert!(lines[0].ends_with(" c40_ticks=40"));
        assert_eq!(lines[1], "draft_prime steps=171 wall_ns=460 queue_ns=9 c0_ticks=100 c1_ticks=101 c2_ticks=0 \
                              c3_ticks=103 c4_ticks=104 c5_ticks=105 c6_ticks=106 c7_ticks=107 c8_ticks=108 \
                              c9_ticks=109 c10_ticks=110 c11_ticks=111");
    }

    #[test]
    fn best_record_has_both_speeds_and_the_kind_of_each_block() {
        let mut best = run(&[3]);
        best.steps[0].copied = true;
        assert_eq!(best_record(1, 0, &best),
                   "best trial=1 position=0 prefill_wall_ns=5000000000 prefill_tok_s=200.00000 \
                    decode_wall_ns=2000000100 decode_tok_s=127.99999 copied_blocks=1 drafted_blocks=84\n");
    }

    #[test]
    fn copying_may_change_blocks_but_not_tokens() {
        let (control, other) = (run(&[3]), run(&[3, 1, 2]));
        let reference = [&[control.first], &control.tokens[..]].concat();
        assert!(check(&other, &reference, Some(&control), 4096).is_err());
        check_copy(&other, &reference, &control, 4096).unwrap();
        let mut wrong = run(&[3]);
        wrong.tokens[7] += 1;
        assert!(check_copy(&other, &reference, &wrong, 4096).is_err());
        assert!(check_copy(&wrong, &reference, &control, 4096).is_err());
    }

    #[test]
    fn output_lists_every_generated_token() {
        let text = output_record(&run(&[3]));
        let ids = text.strip_prefix("output tokens=257 ids=999,1000,").unwrap().strip_suffix(",1255\n").unwrap();
        assert_eq!(ids.split(',').count(), 254);
    }

    #[test]
    fn accepts_only_the_reference_and_repeated_blocks() {
        let first = run(&[3, 1, 2]);
        assert_eq!(check(&first, &reference(), None, 1256), Ok(()));
        assert_eq!(check(&run(&[3, 1, 2]), &reference(), Some(&first), 1256), Ok(()));
        // Every block reads up to three inputs past the prompt. The serial
        // tail keeps the last one at position 1255, so 1256 are visible.
        for commits in [&[3][..], &[1], &[2, 3], &[1, 1, 3]] {
            assert_eq!(visible(PROMPT, &run(commits).steps), 1256);
        }
        assert_eq!(visible(PROMPT, &[]), PROMPT);
        // A rejected proposal was still visible to the verifier.
        let rejected = Step { cursor: 10, batch: 3, committed: 1, ..Step::default() };
        assert_eq!(visible(PROMPT, &[rejected]), PROMPT + 13);
        assert_eq!(check(&first, &reference(), None, 1255), Err("visible positions exceed the dense attention limit"));
        assert_eq!(check(&run(&[1]), &reference(), Some(&first), 1256), Err("trials differ"));
        let mut wrong = reference();
        wrong[200] += 1;
        assert!(check(&first, &wrong, None, 1256).is_err());
        wrong = reference();
        wrong[0] += 1;
        assert!(check(&first, &wrong, None, 1256).is_err());
        assert!(check(&first, &reference()[..256], None, 1256).is_err());
        let broken = |edit: fn(&mut Run)| {
            let mut r = run(&[3, 1, 2]);
            edit(&mut r);
            check(&r, &reference(), None, 1256)
        };
        assert!(broken(|r| r.steps[1].cursor += 1).is_err());
        assert!(broken(|r| r.steps[0].batch = 1).is_err());
        assert!(broken(|r| r.steps[0].committed = 2).is_err());
        assert!(broken(|r| r.steps[0].proposals[0] += 1).is_err());
        assert!(broken(|r| r.steps[1].proposals[0] = r.steps[1].winners[0]).is_err());
        assert!(broken(|r| r.steps[0].winners[2] += 1).is_err());
        assert!(broken(|r| { r.steps.pop(); }).is_err());
        assert!(broken(|r| r.tokens[7] = VOCAB).is_err());
        assert!(broken(|r| r.first_token_ns = r.warm_ns + 1).is_err());
        assert!(broken(|r| r.elapsed_ns = 0).is_err());
        assert!(broken(|r| r.draft_ns = u64::MAX).is_err());
        assert!(broken(|r| r.draft_ns = 1_000_000_001).is_err());
        assert!(broken(|r| r.late_draft_ns = 101).is_err());
        assert!(broken(|r| r.prefill_queue_ns += 1_000_000_001).is_err());
    }

    #[test]
    fn shorter_prompts_must_match_the_serial_reference() {
        // The serial winner after n inputs is 2000+n.
        let winners: Vec<u32> = (1..=(PROMPT + DECODE) as u32).map(|n| 2000 + n).collect();
        let short = |first| Run { first, tokens: vec![], steps: vec![], ..run(&[3]) };
        for tokens in LENGTHS {
            assert_eq!(check_length(&short(2000 + tokens as u32), tokens, &winners), Ok(()));
            assert!(check_length(&short(2001 + tokens as u32), tokens, &winners).is_err());
        }
        let good = short(2064);
        // A prompt of another length, or a reference with a missing winner.
        assert!(check_length(&good, 512, &winners).is_err());
        assert!(check_length(&short(2063), 63, &winners).is_err());
        assert!(check_length(&good, 64, &winners[1..]).is_err());
        assert!(check_length(&Run { first: 2064, ..run(&[3]) }, 64, &winners).is_err());
        assert!(check_length(&Run { first_token_ns: 0, ..short(2064) }, 64, &winners).is_err());
        assert!(check_length(&Run { draft_ns: 1_000_000_001, ..short(2064) }, 64, &winners).is_err());
        assert_eq!(length_record(1, 64, &good), "prompt_length trial=1 tokens=64 wall_ns=5000000000 \
                                                 queue_ns=4000000000 draft_ns=600 tok_s=12.80000\n");
    }

    // Message i has the lengths of the real chat. The serial winner after n
    // transcript tokens is 2000+n, and the answers repeat it in blocks.
    fn chat(commits: &[usize]) -> (Vec<Run>, Vec<Vec<u32>>, Vec<u32>) {
        let rounds = chat_rounds().unwrap();
        let (mut runs, mut end) = (Vec::new(), 0u32);
        for round in &rounds {
            end += round.len() as u32;
            let tokens: Vec<u32> = (1..=CHAT as u32).map(|i| 2000 + end + i).collect();
            let (mut steps, mut cursor) = (Vec::new(), 0);
            while cursor < CHAT {
                let batch = if CHAT - cursor >= 3 { 3 } else { 1 };
                let committed = commits[steps.len() % commits.len()].min(batch);
                let mut s = Step { cursor, batch, committed, ..Step::default() };
                for j in 0..batch {
                    s.winners[j] = if j < committed { tokens[cursor + j] } else { 5 };
                    if j + 1 < batch { s.proposals[j] = if j + 1 < committed { s.winners[j] } else { 9 }; }
                }
                steps.push(s);
                cursor += committed;
            }
            runs.push(Run { first: 2000 + end, tokens, steps, ..run(&[3]) });
            end += CHAT as u32 + 1;
        }
        (runs, rounds, (1..end).map(|n| 2000 + n).collect())
    }

    #[test]
    fn a_chat_must_match_one_serial_pass() {
        let (runs, rounds, winners) = chat(&[3, 1, 2]);
        assert_eq!(rounds.iter().map(Vec::len).collect::<Vec<_>>(), [443, 47, 48, 47]);
        assert_eq!(check_chat(&runs, &rounds, &winners, None), Ok(()));
        assert_eq!(check_chat(&runs, &rounds, &winners, Some(&runs)), Ok(()));
        assert_eq!(check_chat(&runs, &rounds, &winners, Some(&chat(&[3]).0)), Err("chats differ"));
        // A wrong serial token is found in the first and in the last answer.
        for at in [442, 443, 570, winners.len() - CHAT - 1, winners.len() - 1] {
            let mut wrong = winners.clone();
            wrong[at] += 1;
            assert!(check_chat(&runs, &rounds, &wrong, None).is_err(), "{at}");
        }
        assert!(check_chat(&runs, &rounds, &winners[..winners.len() - 1], None).is_err());
        assert!(check_chat(&runs, &rounds, &[&winners[..], &[7]].concat(), None).is_err());
        assert!(check_chat(&runs[..3], &rounds, &winners, None).is_err());
        let mut broken = chat(&[3]).0;
        broken[2].steps[0].cursor = 1;
        assert!(check_chat(&broken, &rounds, &winners, None).is_err());
        broken = chat(&[3]).0;
        broken[3].elapsed_ns = 0;
        assert!(check_chat(&broken, &rounds, &winners, None).is_err());
    }

    #[test]
    fn chat_records_count_the_unread_token() {
        let (runs, rounds, _) = chat(&[3]);
        let text = chat_records("chat", 1, &runs, &rounds);
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], "chat trial=1 message=0 new_tokens=443 context=443 first_token_ns=5000000050 tokens=128 \
                              decode_wall_ns=2000000100 decode_tok_s=64.00000 accepted=84 proposed=84");
        assert!(lines[1].starts_with("chat trial=1 message=1 new_tokens=48 context=619 "));
        assert!(lines[2].starts_with("chat trial=1 message=2 new_tokens=49 context=796 "));
        assert!(lines[3].starts_with("chat trial=1 message=3 new_tokens=48 context=972 "));
    }

    #[test]
    fn memory_use_is_the_largest_drop() {
        assert_eq!(memory_record(3000, &[2900, 1000, 2000]).unwrap(),
                   "memory samples=3 before_kib=3000 lowest_kib=1000 peak_use_bytes=2048000\n");
        assert!(memory_record(3000, &[3100]).unwrap().ends_with(" peak_use_bytes=0\n"));
        assert_eq!(memory_record(3000, &[]), None);
    }

    #[test]
    fn records_split_blocks_by_their_first_token() {
        assert_eq!(header("ab", 1256, 2048), "milestone prompt_sha256=ab prompt_tokens=1000 decode_tokens=256 \
                                              capacity=1256 top_k=2048 arm=narrow_mtp\n");
        assert_eq!(output(&run(&[3])).len(), 4 * 257);
        assert_eq!(output(&run(&[3]))[..8], [231, 3, 0, 0, 232, 3, 0, 0]);
        // Blocks of three start at 0, 3, ..., 63. The block at 63 belongs to
        // the first section, so the sections hold 66, 63, 63 and 64 tokens.
        let text = records(2, &run(&[3]), "cd", 77);
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines, [
            "prefill trial=2 wall_ns=5000000000 queue_ns=4000000000 draft_ns=600 tok_s=200.00000 first_token_ns=5000000050",
            "decode trial=2 section=0 start_token=0 tokens=66 wall_ns=220 queue_ns=154 accepted=44 proposed=44 tok_s=300000000.00000",
            "decode trial=2 section=1 start_token=66 tokens=63 wall_ns=210 queue_ns=147 accepted=42 proposed=42 tok_s=300000000.00000",
            "decode trial=2 section=2 start_token=129 tokens=63 wall_ns=210 queue_ns=147 accepted=42 proposed=42 tok_s=300000000.00000",
            "decode trial=2 section=3 start_token=192 tokens=64 wall_ns=220 queue_ns=154 accepted=42 proposed=42 tok_s=290909090.90909",
            "total trial=2 decode_wall_ns=2000000100 decode_tok_s=127.99999 output_sha256=cd peak_rss_bytes=77",
        ]);
        // Rejections change the split but never count a token twice.
        for commits in [&[1][..], &[2, 3, 1], &[3, 3, 1]] {
            let text = records(0, &run(commits), "", 0);
            let field = |line: &str, key: &str| line.split(' ').find_map(|f| f.strip_prefix(key))
                .unwrap().parse::<usize>().unwrap();
            let decode: Vec<_> = text.lines().filter(|l| l.starts_with("decode ")).collect();
            assert_eq!(decode.len(), 4);
            assert_eq!(decode.iter().map(|l| field(l, "tokens=")).sum::<usize>(), DECODE);
            for (i, line) in decode.iter().enumerate() {
                assert!((i * 64..i * 64 + 3).contains(&field(line, "start_token=")));
                assert!(field(line, "accepted=") <= field(line, "proposed="));
            }
        }
    }
}
