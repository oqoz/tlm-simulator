use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::cli::Arguments;
use crate::config::Hardware;
use crate::execution_logs::GroupResult;
use crate::partition::{GroupPlan, case::Case};
use crate::{execution_logs, report, system};

fn simulate_group(
    hardware: &Hardware,
    group: &GroupPlan,
    csv_directory: Option<&Path>,
) -> Result<(report::Metrics, String), Box<dyn Error>> {
    let clocks = hardware.clock_periods_ns.to_picoseconds();
    let outcome = system::simulate_with_execution_log_collection(
        hardware,
        &group.pass,
        &clocks,
        csv_directory.is_some(),
    );
    if let Some((router, time_ps)) = outcome.invalid_route {
        return Err(format!(
            "layer group {:?}: router {router} has no route at {time_ps} ps",
            group.id
        )
        .into());
    }
    if let Some(csv_directory) = csv_directory {
        execution_logs::write_tlm_logs(csv_directory, &outcome, &group.pass)?;
    }
    let simulation_ns = outcome.simulation_ns();
    let mut stats = outcome.stats;
    stats.sram_reads += group.sram_reads;
    stats.sram_writes += group.sram_writes;
    let mut output = String::new();
    let metrics = report::write_metrics(
        &mut output,
        simulation_ns,
        group.operations,
        &stats,
        group.mac_count as f64,
    );
    Ok((metrics, output))
}

pub fn run(arguments: Arguments) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let result_directory = arguments.result_directory.as_deref();
    let csv_directory = result_directory.filter(|_| arguments.show_logs);
    let case_path = arguments.case_path.display();
    println!(
        "result_dir: {}\n  Case: {case_path}",
        result_directory.map_or_else(|| "(none)".into(), |path| path.display().to_string()),
    );
    if let Some(id) = &arguments.group {
        println!("  Group ID: {id}");
    }
    println!();

    let bytes = fs::read(&arguments.case_path)
        .map_err(|error| format!("Cannot read case file {case_path}: {error}"))?;
    let case: Case = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Invalid case file {case_path}: {error}"))?;
    let (hardware, plans) = case.prepare(arguments.group.as_deref())?;
    let multiple_groups = plans.len() > 1;
    let mut groups = Vec::with_capacity(plans.len());
    let mut output = String::new();
    for group in plans {
        let group_directory = csv_directory
            .filter(|_| multiple_groups)
            .map(|directory| directory.join("groups").join(&group.id));
        let (metrics, group_report) = simulate_group(
            &hardware,
            &group,
            group_directory.as_deref().or(csv_directory),
        )?;
        if multiple_groups {
            output.push_str(&format!(
                "Layer group {}: {} ns\n",
                group.id,
                report::general(metrics.latency_ns, 10)
            ));
        } else {
            output = group_report;
        }
        groups.push(GroupResult {
            id: group.id,
            metrics,
        });
    }
    let metrics = if multiple_groups {
        let metrics = report::Metrics::sequential(groups.iter().map(|group| group.metrics))?;
        metrics.write_totals(&mut output);
        metrics.write_summary(&mut output);
        metrics
    } else {
        groups[0].metrics
    };
    println!(
        "Program Execution Time: {} ms\nSimulation finished\nSimulation time resolution: 1 ps",
        start.elapsed().as_millis()
    );
    if let Some(result_directory) = result_directory {
        execution_logs::write_run_result(result_directory, metrics, &groups)?;
    }
    print!("{output}");
    Ok(())
}
