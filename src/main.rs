use std::process::ExitCode;
use tlm_sim::{cli::Arguments, run};

fn main() -> ExitCode {
    if std::env::var_os("SYSTEMC_DISABLE_COPYRIGHT_MESSAGE").is_none() {
        eprint!(
            "\n        SystemC 2.3.3-Accellera --- Jul 22 2026 22:10:58\n        Copyright (c) 1996-2018 by all Contributors,\n        ALL RIGHTS RESERVED\n"
        );
    }
    let mut arguments = std::env::args();
    let program = arguments.next().unwrap_or_default();
    let result = Arguments::parse(&program, arguments)
        .map_err(Into::into)
        .and_then(run::run);
    if let Err(error) = result {
        if error.to_string().starts_with("\nFatal: router:") {
            println!("{error}");
            let _ = std::io::Write::flush(&mut std::io::stdout());
            std::process::abort();
        }
        if error.to_string() == "stod" || error.to_string().starts_with("Invalid time format: ") {
            println!(
                "\nError: (E549) uncaught exception: {error}\nIn file: ../../../src/sysc/kernel/sc_except.cpp:101"
            );
        } else {
            eprintln!("{error}");
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
