use std::process::ExitCode;
use tlm_sim::{cli::Arguments, run};

fn main() -> ExitCode {
    let mut arguments = std::env::args();
    let program = arguments.next().unwrap_or_default();
    let result = Arguments::parse(&program, arguments)
        .map_err(Into::into)
        .and_then(run::run);
    if let Err(error) = result {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
