//! Isolated native TG64 worker. The supervisor verifies all inputs before launch.
//! With --milestone it runs the long-context benchmark instead.
mod guard;
pub mod milestone;
pub mod record;
use b3::{draft::Draft, engine::{Graph, Session, Qkv}, model::Model, overlap::overlap, prism::Basis, target::Target};
use std::{env, io, process::ExitCode};

use b3::engine::PooledVerifier;
#[derive(Clone, Copy)]
enum Arm { Control, Prefetch, KvPrime }
use Arm::{Control as C, Prefetch as F, KvPrime as B};
// Every ordering twice, with the second cycle reversed, for 12 trials per arm.
const ORDER: [Arm; 36] = [
    C,F,B, B,F,C, F,B,C, C,B,F, B,C,F, F,C,B,
    B,C,F, F,C,B, F,B,C, C,B,F, C,F,B, B,F,C,
];
fn label(mode: Arm) -> &'static str {
    match mode { C => "narrow_mtp", F => "prefetch_mtp", B => "narrow_kv_prime_mtp" }
}
fn run_arm<G: b3::Gather>(session: &mut Session<'_>, gather: &mut G, arm: Arm)
    -> Result<b3::Trial, b3::Error<G::Error>>
{
    match arm {
        C => session.pooled_trial(gather, PooledVerifier::Narrow),
        F => session.pooled_trial(gather, PooledVerifier::Prefetch),
        B => session.pooled_kv_prime_trial(gather, PooledVerifier::Narrow),
    }
}
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "failed B3 validation")
}

const FP32: &str = "4f54ec757764f23a77599544295e43159188aa1cd235a31c35fa59c71f108343";
const FP16: &str = "01d195ae223235965534a3152a8f588bd8e4948813ef9d9c6e360fd4c313dd8f";

fn sha256(bytes: &[u8]) -> io::Result<String> {
    use std::{io::Write, process::{Command, Stdio}};
    let mut child = Command::new("/usr/bin/sha256sum").stdin(Stdio::piped())
        .stdout(Stdio::piped()).spawn()?;
    let write = child.stdin.take().ok_or_else(invalid)?.write_all(bytes);
    let output = child.wait_with_output()?;
    write?;
    let digest = output.stdout.strip_suffix(b"  -\n").filter(|d| output.status.success() && d.len() == 64);
    String::from_utf8(digest.ok_or_else(invalid)?.to_vec()).map_err(|_| invalid())
}

fn check_reference(ids: &[u32; 65], expected: &str, label: &str) -> io::Result<()> {
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    if sha256(&bytes)? != expected {
        eprintln!("greedy fingerprint mismatch for {label}");
        return Err(invalid());
    }
    Ok(())
}

fn peak_rss() -> io::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    status.lines().find_map(|l| l.strip_prefix("VmHWM:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok())
        .map(|kb| kb * 1024).ok_or_else(invalid)
}

/// 1,000 prompt tokens, then 256 decoded tokens on the fastest arm, three
/// times, then the shorter prompts and a chat of four messages. Nothing is printed unless every trial
/// repeats the serial reference.
fn milestone(root: &std::path::Path, prompt: &[u32], prompt_sha256: &str) -> io::Result<()> {
    use milestone::{DECODE, LENGTHS, PROMPT};
    // The last decoded token reads position 1255. No block looks further,
    // so the capacity is the exact number of visible positions.
    let capacity = (PROMPT + DECODE) as u32;
    let (core_guard,table_guard)=guard::admit(root)?;
    let core=&core_guard.file;
    let table=&table_guard.file;
    let memory_before = guard::available_kib()?;
    let mut model = Model::load(&core, &table)?;
    model.gather.context(capacity as usize);
    let draft = Draft::load_context(&core, &model.core, capacity)?;
    let basis = Basis::load(&model.core)?;
    // The program for windows of 16 positions shares the arena. The load
    // fails here, before any timing, if its rows and scratch do not fit.
    // The program for groups of 128 positions (GUI-248) adds rows and
    // scratch above the position rows. Without it, and in the build for
    // eight positions, the benchmark runs as before and skips its trials.
    let target = match Target::load_layers(&core, &model.core, &basis, capacity) {
        Ok(target) => target,
        Err(e) => {
            eprintln!("no program for {} positions: {e}", b3::GROUP);
            Target::load_wide(&core, &model.core, &basis, capacity)?
        }
    };
    let layered = !target.group.is_empty();
    let serial = target.schedule(&model.core, 1, model.scale)?;
    let triple = target.schedule(&model.core, 3, model.scale)?;
    let window = target.schedule(&model.core, b3::WINDOW as u32, model.scale)?;
    let group = if layered { target.schedule(&model.core, b3::GROUP as u32, model.scale)? } else { Vec::new() };
    let [apart, once] = [false, true].map(|once| overlap(&triple, target.private, once));
    let (apart, once) = (apart?, once?);
    let weights: Vec<_> = target.weights.iter().map(String::as_str).collect();
    let proposal: Vec<_> = draft.weights.iter().map(String::as_str).collect();
    let main = Graph { hidden:target.hidden, winners:target.winners, weights:&weights,
                       initial:target.arena.initial(), program:&serial };
    let mtp = Graph { hidden:draft.hidden, winners:draft.winners, weights:&proposal,
                      initial:draft.arena.initial(), program:&draft.program };
    let mut session = unsafe {
        Session::prepare_context(&core,&model.core,main,mtp,&triple,[&apart,&once],40,
                                 capacity,target.arena.extra())?
    };
    if session.device[0]!=0x8086 { return Err(invalid()); }
    unsafe { session.record_wide(target.wide_hidden, &window) }.map_err(|e| {
        eprintln!("the prompt list for {} positions was not recorded", b3::WINDOW);
        e
    })?;
    if layered {
        unsafe { session.record_layers(target.group_hidden, &group) }.map_err(|e| {
            eprintln!("the prompt list for {} positions was not recorded", b3::GROUP);
            e
        })?;
    }
    // Memory is sampled between the runs, never inside a timed interval.
    let mut memory = vec![guard::available_kib()?];
    // The 65-token controls use the first slots of the long context.
    eprintln!("checking FP32 and FP16 controls");
    check_reference(&session.greedy(&mut model.gather,false).map_err(|_|invalid())?,FP32,"FP32 control")?;
    check_reference(&session.greedy(&mut model.gather,true).map_err(|_|invalid())?,FP16,"FP16 control")?;
    eprintln!("serial reference: {} one-position steps", PROMPT + DECODE);
    let winners = session.serial_winners(&mut model.gather, prompt, DECODE).map_err(|_| invalid())?;
    #[cfg(verify8)]
    if b3::WINDOW == 8 {
        return session.probe_eight(&mut model.gather, prompt, &winners).map_err(|_| invalid());
    }
    let reference = &winners[PROMPT - 1..];
    memory.push(guard::available_kib()?);
    let mut text = milestone::header(prompt_sha256, capacity, target.top_k);
    let mut first = None;
    for trial in 0..3 {
        // Each trial runs with the draft alone, with copied proposals and with
        // the attention kernels for long contexts. The order alternates, so
        // that a slow drift does not favour one of them.
        let mut order = vec![(false, Qkv::NarrowBlock, false), (true, Qkv::NarrowBlock, false),
                             (false, Qkv::LongAttention, false)];
        if trial == 1 { order.reverse(); }
        // The wide prompt list runs after the control, and before it in the
        // second trial. The other runs keep their positions.
        order.insert(if trial == 1 { 2 } else { 3 }, (false, Qkv::NarrowBlock, true));
        // All paths together always run last, so the others keep their
        // positions and a slowdown over time counts against them.
        order.push((true, Qkv::LongAttention, true));
        for (position, (copying, list, wide)) in order.into_iter().enumerate() {
            let long = matches!(list, Qkv::LongAttention);
            let best = copying && long && wide;
            if best {
                eprintln!("milestone trial {trial}, every opt-in path");
            } else if wide {
                eprintln!("milestone trial {trial}, prompt windows of {}", b3::WINDOW);
            } else {
                eprintln!("milestone trial {trial}, copying {copying}, long attention {long}");
            }
            session.copy = if copying { milestone::COPY } else { 0 };
            // The best path also batches its draft rows and reads the prompt
            // in groups of 128 positions where that list exists.
            (session.wide, session.rows, session.layers) = (wide, best, best && layered);
            let run = session.generate(&mut model.gather, list, prompt, DECODE);
            (session.wide, session.rows, session.layers) = (false, false, false);
            let run = run.map_err(|_| invalid())?;
            session.copy = 0;
            let available = guard::available_kib()?;
            match memory.last_mut() {
                // These runs keep the number of samples of the memory record.
                Some(last) if wide => *last = available.min(*last),
                _ => memory.push(available),
            }
            let checked = match &first {
                Some(control) if copying => milestone::check_copy(&run, reference, control, target.top_k as usize),
                _ => milestone::check(&run, reference, first.as_ref(), target.top_k as usize),
            };
            if let Err(reason) = checked {
                eprintln!("milestone trial {trial}: {reason}");
                return Err(invalid());
            }
            if best {
                text += &milestone::best_record(trial, position, &run);
                text += &milestone::split_record(trial, &run);
                // The same path once more with each exact change of its
                // draft steps (GUI-165), checked like the run before it.
                let control = first.as_ref().ok_or_else(invalid)?;
                // The order of the changes turns with the trial.
                for i in 0..3 {
                    let change = ["kv_prime", "attention", "both"][(i + trial) % 3];
                    eprintln!("milestone trial {trial}, draft change {change}");
                    session.copy = milestone::COPY;
                    (session.wide, session.rows, session.layers) = (true, true, layered);
                    (session.kv_primes, session.draft_attention) = (change != "attention", change != "kv_prime");
                    let exact = session.generate(&mut model.gather, list, prompt, DECODE);
                    (session.wide, session.rows, session.layers) = (false, false, false);
                    (session.copy, session.kv_primes, session.draft_attention) = (0, false, false);
                    let exact = exact.map_err(|_| invalid())?;
                    let available = guard::available_kib()?;
                    if let Some(last) = memory.last_mut() { *last = available.min(*last); }
                    if let Err(reason) = milestone::check_copy(&exact, reference, control, target.top_k as usize) {
                        eprintln!("milestone trial {trial}, draft change {change}: {reason}");
                        return Err(invalid());
                    }
                    let applied = (change == "attention" || session.query_free())
                        && (change == "kv_prime" || session.attended());
                    text += &milestone::draft_exact_record(trial, change, applied, &exact, &run);
                }
            } else if wide {
                text += &milestone::wide_record(trial, position, &run);
            } else if long {
                text += &milestone::attention_record(trial, position, &run);
            } else if copying {
                text += &milestone::copy_record(trial, milestone::COPY, &run);
            } else {
                text += &milestone::records(trial, &run, &sha256(&milestone::output(&run))?, peak_rss()?);
                first.get_or_insert(run);
            }
        }
    }
    if let Some(run) = &first { text += &milestone::output_record(run); }
    for tokens in LENGTHS {
        for trial in 0..3 {
            eprintln!("prompt of {tokens} tokens, trial {trial}");
            let run = session.generate(&mut model.gather, Qkv::NarrowBlock, &prompt[..tokens], 0).map_err(|_| invalid())?;
            memory.push(guard::available_kib()?);
            if let Err(reason) = milestone::check_length(&run, tokens, &winners) {
                eprintln!("prompt of {tokens} tokens, trial {trial}: {reason}");
                return Err(invalid());
            }
            text += &milestone::length_record(trial, tokens, &run);
        }
    }
    // The chat is read in parts, so its check is one serial pass over all of it.
    let rounds = milestone::chat_rounds().map_err(|reason| { eprintln!("chat: {reason}"); invalid() })?;
    let mut chat: Option<(Vec<b3::Run>, Vec<u32>)> = None;
    for trial in 0..3 {
        eprintln!("chat trial {trial}");
        let (runs, transcript) = session.chat(&mut model.gather, Qkv::NarrowBlock, &rounds, milestone::CHAT)
            .map_err(|_| invalid())?;
        memory.push(guard::available_kib()?);
        let winners = match &chat {
            Some((_, winners)) => winners.clone(),
            None => {
                let (_, read) = transcript.split_last().ok_or_else(invalid)?;
                session.serial_winners(&mut model.gather, read, 0).map_err(|_| invalid())?
            }
        };
        if let Err(reason) = milestone::check_chat(&runs, &rounds, &winners, chat.as_ref().map(|c| &c.0[..])) {
            eprintln!("chat trial {trial}: {reason}");
            return Err(invalid());
        }
        text += &milestone::chat_records("chat", trial, &runs, &rounds);
        chat.get_or_insert((runs, winners));
    }
    // The same chat with every opt-in path. Copying may change the blocks, so
    // these trials are compared with the serial pass and with each other.
    let (_, winners) = chat.ok_or_else(invalid)?;
    // A chat has no groups of 128 positions, but it batches its draft rows.
    let mut earlier: Option<Vec<b3::Run>> = None;
    (session.copy, session.wide, session.rows) = (milestone::COPY, true, true);
    for trial in 0..3 {
        eprintln!("chat trial {trial}, every opt-in path");
        let (runs, _) = session.chat(&mut model.gather, Qkv::LongAttention, &rounds, milestone::CHAT)
            .map_err(|_| invalid())?;
        let available = guard::available_kib()?;
        if let Some(last) = memory.last_mut() { *last = available.min(*last); }
        if let Err(reason) = milestone::check_chat(&runs, &rounds, &winners, earlier.as_deref()) {
            eprintln!("chat trial {trial}, every opt-in path: {reason}");
            return Err(invalid());
        }
        text += &milestone::chat_records("best_chat", trial, &runs, &rounds);
        earlier.get_or_insert(runs);
    }
    // The long prompt again on the wide list, with the draft rows of each
    // window in one submission (GUI-248). These trials follow all others, so
    // no earlier record changes, and they keep the number of memory samples.
    (session.copy, session.wide, session.rows) = (0, true, true);
    for trial in 0..3 {
        eprintln!("milestone trial {trial}, batched draft rows");
        let run = session.generate(&mut model.gather, Qkv::NarrowBlock, prompt, DECODE).map_err(|_| invalid())?;
        let available = guard::available_kib()?;
        if let Some(last) = memory.last_mut() { *last = available.min(*last); }
        if let Err(reason) = milestone::check(&run, reference, first.as_ref(), target.top_k as usize) {
            eprintln!("milestone trial {trial}, batched draft rows: {reason}");
            return Err(invalid());
        }
        text += &milestone::rows_record(trial, &run);
    }
    (session.wide, session.rows) = (false, false);
    // Last of all, and timed by nothing: where the wide windows spend their
    // time. The timestamps slow this pass, so it only splits the queue time.
    eprintln!("wide profile");
    let (run, profile) = session.profile_wide(&mut model.gather, Qkv::NarrowBlock, prompt).map_err(|_| invalid())?;
    let available = guard::available_kib()?;
    if let Some(last) = memory.last_mut() { *last = available.min(*last); }
    if run.first != reference[0] || profile.windows == 0 {
        eprintln!("wide profile: another first token or no window");
        return Err(invalid());
    }
    text += &milestone::profile_record(&profile);
    text += &milestone::shapes_record(1, &profile);
    // The same pass with expert items of at most four positions (GUI-248).
    eprintln!("wide profile, items of four");
    session.items_of_four = true;
    let four = session.profile_wide(&mut model.gather, Qkv::NarrowBlock, prompt);
    session.items_of_four = false;
    let (run, profile) = four.map_err(|_| invalid())?;
    if run.first != reference[0] || profile.windows == 0 {
        eprintln!("wide profile, items of four: another first token or no window");
        return Err(invalid());
    }
    text += &milestone::four(&milestone::shapes_record(1, &profile));
    // The same prompt with the draft rows of each window on their twin.
    eprintln!("rows profile");
    let (run, rows) = session.profile_rows(&mut model.gather, Qkv::NarrowBlock, prompt).map_err(|_| invalid())?;
    if run.first != reference[0] || rows.windows == 0 {
        eprintln!("rows profile: another first token or no window");
        return Err(invalid());
    }
    text += &milestone::rows_profile_record(&rows);
    // Then the decode blocks of the long test on the plain attention list
    // and on its twin with a timestamp per level (GUI-165), and the launch
    // control of a block. Both follow every trial and every model step.
    eprintln!("block profile");
    let (runs, profile) = session.profile_block(&mut model.gather, prompt, DECODE).map_err(|_| invalid())?;
    let available = guard::available_kib()?;
    if let Some(last) = memory.last_mut() { *last = available.min(*last); }
    for run in &runs {
        if let Err(reason) = milestone::check(run, reference, first.as_ref(), target.top_k as usize) {
            eprintln!("block profile: {reason}");
            return Err(invalid());
        }
    }
    if profile.blocks[0] == 0 || profile.blocks != [profile.blocks[0]; 2] {
        eprintln!("block profile: {:?} blocks", profile.blocks);
        return Err(invalid());
    }
    text += &milestone::block_record(&profile);
    text += &milestone::launch_record(&session.launch_cost());
    // The decode of the best path once more, with every draft step on the
    // twin of its list (GUI-165), and then again with the exact changes of
    // the draft steps. Timed by nothing.
    for suffix in ["", "_exact"] {
        eprintln!("draft steps profile{suffix}");
        (session.copy, session.wide) = (milestone::COPY, true);
        (session.kv_primes, session.draft_attention) = (!suffix.is_empty(), !suffix.is_empty());
        let steps = session.profile_steps(&mut model.gather, Qkv::LongAttention, prompt, DECODE);
        (session.copy, session.wide, session.kv_primes, session.draft_attention) = (0, false, false, false);
        let (run, steps) = steps.map_err(|_| invalid())?;
        let available = guard::available_kib()?;
        if let Some(last) = memory.last_mut() { *last = available.min(*last); }
        let checked = match &first {
            Some(control) => milestone::check_copy(&run, reference, control, target.top_k as usize),
            None => Err("no control run".into()),
        };
        if let Err(reason) = checked {
            eprintln!("draft steps profile{suffix}: {reason}");
            return Err(invalid());
        }
        text += &milestone::steps_record(suffix, &run, &steps);
    }
    // After everything else: the long prompt in layer-major order, in
    // groups of 128 positions with batched draft rows (GUI-248), and then
    // one untimed pass with its groups on their twin.
    (session.wide, session.rows, session.layers) = (true, true, layered);
    // Each trial runs twice, with expert items of up to eight positions
    // and of up to four (GUI-248). The second trial starts with four.
    for trial in 0..if layered { 3 } else { 0 } {
        let mut lines = [String::new(), String::new()];
        for i in 0..2 {
            let four = (i == 1) != (trial == 1);
            eprintln!("milestone trial {trial}, layer-major groups, items of four {four}");
            session.items_of_four = four;
            let run = session.generate(&mut model.gather, Qkv::NarrowBlock, prompt, DECODE);
            session.items_of_four = false;
            let run = run.map_err(|_| invalid())?;
            let available = guard::available_kib()?;
            if let Some(last) = memory.last_mut() { *last = available.min(*last); }
            if let Err(reason) = milestone::check(&run, reference, first.as_ref(), target.top_k as usize) {
                eprintln!("milestone trial {trial}, layer-major groups: {reason}");
                return Err(invalid());
            }
            let line = milestone::layers_record(trial, &run);
            lines[four as usize] = if four { milestone::four(&line) } else { line };
        }
        text += &lines.concat();
    }
    (session.wide, session.rows, session.layers) = (false, false, false);
    for four in [false, true] {
        if !layered { break; }
        eprintln!("layers profile, items of four {four}");
        session.items_of_four = four;
        let profiled = session.profile_layers(&mut model.gather, Qkv::NarrowBlock, prompt);
        session.items_of_four = false;
        let (run, layers) = profiled.map_err(|_| invalid())?;
        if run.first != reference[0] || layers.groups == 0 {
            eprintln!("layers profile: another first token or no group");
            return Err(invalid());
        }
        let line = milestone::layers_profile_record(&layers);
        text += &if four { milestone::four(&line) } else { line };
    }
    text += &milestone::memory_record(memory_before, &memory).ok_or_else(invalid)?;
    guard::finish(&core_guard,&table_guard)?;
    print!("{text}");
    Ok(())
}

fn run() -> io::Result<()> {
    let paths: Vec<_> = env::args_os().skip(1).collect();
    if paths.len()==5 && paths[1]=="--milestone" && paths[3]=="--decode" && paths[4]=="256" {
        // Read the prompt once. The printed hash covers the bytes that run.
        let mut bytes = Vec::new();
        io::Read::read_to_end(&mut io::Read::take(std::fs::File::open(&paths[2])?, 4001), &mut bytes)?;
        let prompt = milestone::prompt(&bytes).map_err(|reason| {
            eprintln!("milestone prompt: {reason}");
            invalid()
        })?;
        return milestone(std::path::Path::new(&paths[0]), &prompt, &sha256(&bytes)?);
    }
    if paths.len()!=1 { return Err(invalid()); }
    let (core_guard,table_guard)=guard::admit(std::path::Path::new(&paths[0]))?;
    let core=&core_guard.file;
    let table=&table_guard.file;
    let mut model = Model::load(&core, &table)?;
    let draft = Draft::load(&core, &model.core)?;
    let basis = Basis::load(&model.core)?;
    let target = Target::load(&core, &model.core, &basis)?;
    let serial = target.schedule(&model.core, 1, model.scale)?;
    let triple = target.schedule(&model.core, 3, model.scale)?;
    let [apart, once] = [false, true].map(|once| overlap(&triple, target.private, once));
    let (apart, once) = (apart?, once?);
    eprintln!("verifier commands: control={} overlap={} overlap_once={}", triple.len(), apart.len(), once.len());
    let weights: Vec<_> = target.weights.iter().map(String::as_str).collect();
    let proposal: Vec<_> = draft.weights.iter().map(String::as_str).collect();
    let main = Graph { hidden:target.hidden, winners:target.winners, weights:&weights,
                       initial:target.arena.initial(), program:&serial };
    let mtp = Graph { hidden:draft.hidden, winners:draft.winners, weights:&proposal,
                      initial:draft.arena.initial(), program:&draft.program };
    // Only the two validated, pinned graphs are passed to the native ABI.
    let mut session = unsafe { Session::prepare(&core,&model.core,main,mtp,&triple,[&apart,&once],40)? };
    if session.device[0]!=0x8086 { return Err(invalid()); }
    eprintln!("checking FP32 control");
    let fp32 = session.greedy(&mut model.gather,false).map_err(|_|invalid())?;
    check_reference(&fp32,FP32,"FP32 CPU run 52917666105")?;
    eprintln!("checking FP16 control");
    let reference = session.greedy(&mut model.gather,true).map_err(|_| invalid())?;
    check_reference(&reference,FP16,"FP16 run 53178768673")?;
    eprintln!("checking B3 replay and teacher");
    let (replay,teacher) = session.teacher(&mut model.gather).map_err(|_| invalid())?;
    if replay.first!=reference[0] || replay.tokens!=reference[1..] { return Err(invalid()); }
    let mut state = Vec::new();
    if !session.state_matches(target.arena.states(), &mut state)? { return Err(invalid()); }
    eprintln!("draft_pool_bytes={}", session.prepare_mtp_pool());
    session.prepare_mtp_kv_prime()?;
    let mut trials = Vec::new();
    let mut cpu_ns = Vec::new();
    for mode in ORDER {
        let wall_start = std::time::Instant::now();
        let before = thread_clock()?;
        let trial = run_arm(&mut session, &mut model.gather, mode).map_err(|_| invalid())?;
        let used=thread_clock()?.checked_sub(before).ok_or_else(invalid)?;
        cpu_ns.push((used, wall_start.elapsed().as_nanos()));
        if !trial.matches_replay(&replay) || trial.elapsed_ns==0 { return Err(invalid()); }
        trials.push(trial);
    }
    eprintln!("checking final replay and state spans");
    let mut draft_cache = Vec::new();
    for mode in [C,F,B] {
        let candidate = run_arm(&mut session, &mut model.gather, mode).map_err(|_| invalid())?;
        if !candidate.matches_replay(&replay) || !session.state_matches(target.arena.states(), &mut state)?
            || !session.draft_cache_matches(&candidate, &mut draft_cache)? {
            return Err(invalid());
        }
    }
    let after=session.trial(&mut model.gather).map_err(|_|invalid())?;
    if !after.matches_replay(&replay) || !session.state_matches(target.arena.states(), &mut state)? {
        return Err(invalid());
    }
    guard::finish(&core_guard,&table_guard)?;
    eprintln!("validating timing records");
    write_evidence(&trials, &reference, teacher, serial.len(),
        [apart.len(); ORDER.len()], session.device[2])?;
    for (i, trial) in trials.iter().enumerate() {
        println!("trial={} arm={} submitting_thread_cpu_ns={} session_wall_ns={} thread_cpu_percent={:.2}",
                 i,label(ORDER[i]),cpu_ns[i].0,cpu_ns[i].1,100. * cpu_ns[i].0 as f64 / cpu_ns[i].1 as f64);
        let blocks = trial.steps.iter().filter(|s| s.batch==3).count();
        let accepted: usize = trial.steps.iter().map(|s| s.committed-1).sum();
        let queue: u64 = trial.steps.iter().map(|s| s.verify_ns).sum();
        println!("trial={} tokens=64 elapsed_ns={} tok_s={:.5} blocks={} accepted={} target_queue_ns={} arm={}",
                 i,trial.elapsed_ns,trial.tokens_per_second().ok_or_else(invalid)?,blocks,accepted,queue,label(ORDER[i]));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("B3 worker: {e}"); ExitCode::FAILURE }
    }
}

fn thread_clock() -> io::Result<u64> {
    #[repr(C)]
    struct Time { sec: i64, nsec: i64 }
    extern "C" { fn clock_gettime(id:i32, out:*mut Time) -> i32; }
    let mut time = Time { sec:0, nsec:0 };
    // Linux CLOCK_THREAD_CPUTIME_ID excludes the watchdog and driver threads.
    if unsafe { clock_gettime(3, &mut time) } != 0 { return Err(io::Error::last_os_error()); }
    Ok(time.sec as u64 * 1_000_000_000 + time.nsec as u64)
}

fn write_evidence(trials:&[b3::Trial], ids:&[u32;65], teacher:[u32;64],
                  serial:usize, verify:[usize; ORDER.len()], frequency:u64) -> io::Result<()> {
    use std::{fs::File, io::Write, path::PathBuf};
    let out=PathBuf::from(env::var_os("HOME").ok_or_else(invalid)?);
    let run=env::var("GITHUB_RUN_ID").ok().and_then(|v| v.parse::<u64>().ok()).ok_or_else(invalid)?;
    let reference=record::Reference {first:ids[0],tokens:ids[1..].try_into().unwrap(),teacher:Some(teacher)};
    let calls=std::array::from_fn::<_, {ORDER.len()}, _>(|i| record::Dispatches {
        // The prefetch recorder requires 2 * 40 + 1 extra launches.
        serial: serial as u64, verify: verify[i] as u64 + if matches!(ORDER[i], F) { 81 } else { 0 }, draft: 40,
        prime: match ORDER[i] { B => 10, _ => 11 },
    });
    record::write_per_trial(&out.join("mtp4.json"),"causal_mtp3_delta_mixer_fp16",
                  &ORDER.map(label),trials,&calls,&reference,0)?;
    let mut receipt=File::create_new(out.join("native-decode.json"))?;
    writeln!(receipt,r#"{{"status":"ok","run_id":"{run}","frequency_hz":{frequency},"method":"rust_b3"}}"#)
}
