//! Isolated native TG64 worker. The supervisor verifies all inputs before launch.
mod guard;
pub mod record;
use b3::{draft::Draft, engine::{Graph, Session, Qkv}, model::Model, overlap::overlap, prism::Basis, target::Target};
use std::{env, io, process::ExitCode};

#[derive(Clone, Copy)]
enum Arm { NarrowBlock, Overlap, PoolMtp }
use Arm::{NarrowBlock as C, Overlap as F, PoolMtp as B};
// Every ordering exactly once to balance position and drift.
const ORDER: [Arm; 18] = [C,F,B, B,F,C, F,B,C, C,B,F, B,C,F, F,C,B];
fn label(mode: Arm) -> &'static str {
    match mode { C => "narrow_block", F => "overlap", B => "pool_mtp" }
}
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "failed B3 validation")
}

fn check_reference(ids: &[u32; 65], expected: &str, label: &str) -> io::Result<()> {
    use std::{io::Write, process::{Command, Stdio}};
    let mut child = Command::new("/usr/bin/sha256sum").stdin(Stdio::piped())
        .stdout(Stdio::piped()).spawn()?;
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let write = child.stdin.take().ok_or_else(invalid)?.write_all(&bytes);
    let output = child.wait_with_output()?;
    write?;
    if !output.status.success() || output.stdout != format!("{expected}  -\n").as_bytes() {
        eprintln!("greedy fingerprint mismatch for {label}");
        return Err(invalid());
    }
    Ok(())
}

fn run() -> io::Result<()> {
    let paths: Vec<_> = env::args_os().skip(1).collect();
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
    check_reference(&fp32,"4f54ec757764f23a77599544295e43159188aa1cd235a31c35fa59c71f108343","FP32 CPU run 52917666105")?;
    eprintln!("checking FP16 control");
    let reference = session.greedy(&mut model.gather,true).map_err(|_| invalid())?;
    check_reference(&reference,"01d195ae223235965534a3152a8f588bd8e4948813ef9d9c6e360fd4c313dd8f","FP16 run 53178768673")?;
    eprintln!("checking B3 replay and teacher");
    let (replay,teacher) = session.teacher(&mut model.gather).map_err(|_| invalid())?;
    if replay.first!=reference[0] || replay.tokens!=reference[1..] { return Err(invalid()); }
    let mut state = Vec::new();
    if !session.state_matches(target.arena.states(), &mut state)? { return Err(invalid()); }
    eprintln!("draft_pool_bytes={}", session.prepare_mtp_pool());
    let mut run_arm = |session: &mut Session<'_>, mode| match mode {
        C => session.qkv_trial(&mut model.gather, Qkv::NarrowBlock),
        F => session.qkv_trial(&mut model.gather, Qkv::Overlap),
        B => session.pooled_mtp_trial(&mut model.gather),
    };
    let mut trials = Vec::new();
    let mut cpu_ns = Vec::new();
    for mode in ORDER {
        let wall_start = std::time::Instant::now();
        let before = thread_clock()?;
        let trial = run_arm(&mut session, mode).map_err(|_| invalid())?;
        let used=thread_clock()?.checked_sub(before).ok_or_else(invalid)?;
        cpu_ns.push((used, wall_start.elapsed().as_nanos()));
        if !trial.matches_replay(&replay) || trial.elapsed_ns==0 { return Err(invalid()); }
        trials.push(trial);
    }
    eprintln!("checking final replay and state spans");
    for mode in [C,F,B] {
        let candidate = run_arm(&mut session, mode).map_err(|_| invalid())?;
        if !candidate.matches_replay(&replay) || !session.state_matches(target.arena.states(), &mut state)? {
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
        ORDER.map(|arm| match arm {
            C | F | B => apart.len(),
        }), session.device[2])?;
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
    let calls=verify.map(|n| record::Dispatches {serial:serial as u64,verify:n as u64,draft:40,prime:11});
    record::write_per_trial(&out.join("mtp4.json"),"causal_mtp3_delta_mixer_fp16",
                  &ORDER.map(label),trials,&calls,&reference,0)?;
    let mut receipt=File::create_new(out.join("native-decode.json"))?;
    writeln!(receipt,r#"{{"status":"ok","run_id":"{run}","frequency_hz":{frequency},"method":"rust_b3"}}"#)
}
