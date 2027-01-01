//! Native two-shard preflight. No GPU initialization or performance measurement.
use b3::{model::Model, Gather};
use std::{env, fs::File, io, process::ExitCode};

fn run() -> io::Result<()> {
    let paths: Vec<_> = env::args_os().skip(1).collect();
    if paths.len() != 2 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "usage: b3-inspect CORE.gguf PLE.gguf"));
    }
    let core = File::open(&paths[0])?;
    let table = File::open(&paths[1])?;
    let mut model = Model::load(&core, &table)?;
    let draft = b3::draft::Draft::load(&core, &model.core)?;
    println!("draft_commands={} draft_weights={}", draft.program.len(), draft.weights.len());
    let basis = b3::prism::Basis::load(&model.core)?;
    println!("prism_weights={}", basis.blocks.len());
    let target = b3::target::Target::load(&core, &model.core, &basis)?;
    println!("target_matrices={} target_ops={}", target.weights.len(), target.triple.len());
    let serial = target.schedule(&model.core, 1, model.scale)?;
    let triple = target.schedule(&model.core, 3, model.scale)?;
    println!("kv16_commands={} b3_commands={}", serial.len(), triple.len());
    let mut stacks = 0;
    for layer in 0..40 {
        for down in [false, true] {
            stacks += b3::tiers::load(&core, &model.core, layer, down)?.len();
        }
    }
    println!("expert_stacks={stacks}");
    let mut frame = [0; 3456];
    model.gather.frame(&[b3::SEED], &mut frame)?;
    println!("core_tensors={} ple_scale={} seed_frame_bytes={}",
             model.core.tensors.len(), model.scale, frame.len());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("b3-inspect: {error}");
            ExitCode::FAILURE
        }
    }
}
