//! Isolated native TG64 worker. The supervisor verifies all inputs before launch.
mod guard;
use b3::{draft::Draft, engine::{Graph, Session}, model::Model, prism::Basis, target::Target};
use std::{env, io, process::ExitCode};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "failed B3 validation")
}

fn check_reference(ids: &[u32; 65]) -> io::Result<()> {
    use std::{io::Write, process::{Command, Stdio}};
    let mut child = Command::new("/usr/bin/sha256sum").stdin(Stdio::piped())
        .stdout(Stdio::piped()).spawn()?;
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let write = child.stdin.take().ok_or_else(invalid)?.write_all(&bytes);
    let output = child.wait_with_output()?;
    write?;
    if !output.status.success() || output.stdout != b"4f54ec757764f23a77599544295e43159188aa1cd235a31c35fa59c71f108343  -\n" {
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
    let weights: Vec<_> = target.weights.iter().map(String::as_str).collect();
    let proposal: Vec<_> = draft.weights.iter().map(String::as_str).collect();
    let main = Graph { hidden:target.hidden, winners:target.winners, weights:&weights,
                       initial:target.arena.initial(), program:&serial };
    let mtp = Graph { hidden:draft.hidden, winners:draft.winners, weights:&proposal,
                      initial:draft.arena.initial(), program:&draft.program };
    // Only the two validated, pinned graphs are passed to the native ABI.
    let mut session = unsafe { Session::prepare(&core,&model.core,main,mtp,&triple,40)? };
    if session.device[0]!=0x8086 { return Err(invalid()); }
    let reference = session.greedy(&mut model.gather).map_err(|_| invalid())?;
    check_reference(&reference)?;
    let replay = session.trial(&mut model.gather).map_err(|_| invalid())?;
    if replay.first!=reference[0] || replay.tokens!=reference[1..] { return Err(invalid()); }
    let mut state = Vec::new();
    if !session.state_matches(target.arena.states(), &mut state)? { return Err(invalid()); }
    let mut trials = Vec::new();
    for _ in 0..8 {
        let trial = session.trial(&mut model.gather).map_err(|_| invalid())?;
        if !trial.matches_replay(&replay) || trial.elapsed_ns==0 { return Err(invalid()); }
        trials.push(trial);
    }
    let after = session.trial(&mut model.gather).map_err(|_| invalid())?;
    if !after.matches_replay(&replay) || !session.state_matches(target.arena.states(), &mut state)? {
        return Err(invalid());
    }
    guard::finish(&core_guard,&table_guard)?;
    for (i, trial) in trials.iter().enumerate() {
        let blocks = trial.steps.iter().filter(|s| s.batch==3).count();
        let accepted: usize = trial.steps.iter().map(|s| s.committed-1).sum();
        let queue: u64 = trial.steps.iter().map(|s| s.verify_ns).sum();
        println!("trial={} tokens=64 elapsed_ns={} tok_s={:.5} blocks={} accepted={} target_queue_ns={}",
                 i,trial.elapsed_ns,trial.tokens_per_second().ok_or_else(invalid)?,blocks,accepted,queue);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("B3 worker: {e}"); ExitCode::FAILURE }
    }
}
