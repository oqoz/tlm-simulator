use serde_json::Value;
use std::error::Error;
use std::fs;
use std::time::Instant;

use crate::cli::{Arguments, configuration_debug};
use crate::config::{self, Clocks, Hardware, Pass};
use crate::{analytical, partition, report, system};

fn read_document(path: &str, kind: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path).map_err(|_| format!("Error: Cannot open {kind} file: {path}"))?;
    Ok(serde_json::from_slice(&bytes).map_err(|e| format!("Error parsing JSON files: {e}"))?)
}

fn external_pass(path: &str, group: &str) -> Result<Pass, String> {
    let bytes = fs::read(path)
        .map_err(|_| format!("Failed to parse pass_info.json: failed to open file: {path}"))?;
    let document: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("Failed to parse pass_info.json: {e}"))?;
    let mut selected_pass = None;
    for (key, value) in document
        .as_object()
        .ok_or("Failed to parse pass_info.json: Pass info file must be a JSON object")?
    {
        let pass = Pass::from_document(value)
            .map_err(|error| format!("Failed to parse pass_info.json: {error}"))?;
        if key == group {
            selected_pass = Some(pass);
        }
    }
    selected_pass.ok_or_else(|| format!("pass_info.json missing group_id: {group}"))
}

pub fn run(arguments: Arguments) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    arguments.print_inputs();
    let hardware_value = read_document(&arguments.hardware, "hardware")?;
    let grid = &hardware_value["grid_config"];
    let components = hardware_value["component_mapping"]
        .as_array()
        .map_or(0, Vec::len);
    println!(
        "✅ Hardware parsed (grid={}x{}, components={components})",
        grid["grid_x"], grid["grid_y"]
    );
    println!("✅ Base config merged");
    let mut placement = Value::Null;
    let mut graph = Value::Null;
    if arguments.pass_mode != "external" {
        graph = read_document(&arguments.layer_group, "layer group")?;
        let count = |name: &str| {
            graph[name]
                .as_array()
                .map_or_else(|| graph[name].as_object().map_or(0, |m| m.len()), Vec::len)
        };
        println!(
            "✅ Layer group parsed (group_id={}, compute_nodes={}, activation_nodes={})",
            graph["group_id"],
            count("compute_nodes"),
            count("activation_nodes")
        );
        let document = read_document(&arguments.placement, "config")?;
        placement = document["partitions"].clone();
        println!(
            "✅ LP-SM parsed (partition for {}: {})",
            arguments.group,
            if placement.get(&arguments.group).is_some() {
                "found"
            } else {
                "missing"
            }
        );
        println!("✅ Configs loaded");
    }
    for (group, key, expected) in [
        ("components", "num_cores", "number"),
        ("components", "num_drams", "number"),
        ("timing_config", "noc_clk_period", "string"),
        ("timing_config", "nop_clk_period", "string"),
        ("timing_config", "core_clk_period", "string"),
        ("timing_config", "dram_clk_period", "string"),
        ("chiplet_config", "cut_x", "array"),
        ("chiplet_config", "cut_y", "array"),
        ("core_config", "num_mac_units_per_core", "number"),
    ] {
        if hardware_value[group][key].is_null() {
            return Err(format!("Error parsing JSON files: [json.exception.type_error.302] type must be {expected}, but is null").into());
        }
    }
    let hardware = Hardware::from_value(hardware_value.clone())?;
    let generated = if arguments.pass_mode == "external" {
        println!("Skipping layer_group/config parsing for external pass_mode");
        partition::Generated::default()
    } else {
        let group_id = graph["group_id"].as_str().ok_or("Error parsing JSON files: [json.exception.type_error.302] type must be string, but is null")?;
        let partition_key = format!("layer_group_{group_id}");
        let mut generated = partition::generate(graph, &placement, &partition_key, &hardware)?;
        println!("✅ Internal pass_info generated");
        if let Some(message) = generated.error_reported_after_generation_message.take() {
            return Err(message.into());
        }
        generated
    };
    let pass = if arguments.pass_mode != "internal" {
        external_pass(&arguments.pass_info, &arguments.group).unwrap_or_else(|error| {
            eprintln!("❌ {error}");
            if arguments.pass_mode == "compare" {
                generated.pass.clone()
            } else {
                Pass::default()
            }
        })
    } else {
        generated.pass
    };
    print!("{}", configuration_debug(&hardware_value, &placement));
    config::validate(&pass, &hardware)?;
    let print_execution_time = || {
        println!(
            "Program Execution Time: {} ms\nSystemC simulation finished\nSimulation time resolution: 1 ps",
            start.elapsed().as_millis()
        );
    };
    let (mut simulation_ns, mut stats) = if arguments.mode == "tlm" {
        let clocks = Clocks::from_clock_strings(&hardware.clock_strings)?;
        let log_directory = arguments.log_directory.as_deref();
        let result = system::simulate_with_execution_log_collection(
            &hardware,
            &pass,
            &clocks,
            log_directory.is_some(),
        );
        if let Some((router, time_ps)) = result.invalid_route {
            let (value, unit) = [
                (1_000_000_000_000, "s"),
                (1_000_000_000, "ms"),
                (1_000_000, "us"),
                (1_000, "ns"),
                (1, "ps"),
            ]
            .into_iter()
            .find(|(scale, _)| time_ps % scale == 0)
            .unwrap();
            return Err(format!("\nFatal: router: wrong out_dest\nIn file: /home/sdlksy/git_workspace/NetTLM-DSE_public/simulator/include/hybrid_router.h:433\nIn process: router_{router}.main_thread @ {} {unit}\n\nInfo: (I99) simulation aborted", time_ps / value).into());
        }
        print_execution_time();
        if let Some(log_directory) = log_directory {
            crate::execution_logs::write_execution_time_dram_access_and_flow_logs(
                log_directory,
                &result,
                &pass,
            )?;
        }
        (result.simulation_ns(), result.stats)
    } else {
        print_execution_time();
        let result = analytical::estimate(&hardware, &pass)?;
        (result.simulation_ns, result.stats)
    };
    if generated.sram_capacity > 4_000_000 && arguments.mode == "tlm" {
        println!("cap_sram_per_core: {}", generated.sram_capacity);
        simulation_ns *= 64000.0;
    }
    stats.sram_reads += generated.sram_reads;
    stats.sram_writes += generated.sram_writes;
    let compute_sram_counts_from_pass_info = if arguments.pass_mode == "external" {
        let counts = report::ComputeSramCountsFromPassInfo::sum_over_compute_operations(&pass);
        stats.sram_reads = stats
            .sram_reads
            .wrapping_add(counts.read_count_wrapping_sum);
        stats.sram_writes = stats
            .sram_writes
            .wrapping_add(counts.write_count_wrapping_sum);
        counts
    } else {
        report::ComputeSramCountsFromPassInfo::default()
    };
    let (operations, mac_count) = if arguments.pass_mode == "external" {
        (
            report::total_ops(&pass),
            report::sum_compute_ops_as_signed_into_f64_mac_count(&pass),
        )
    } else {
        (generated.operations, generated.mac_count as f64)
    };
    let mut output = String::new();
    report::write_metrics(
        &mut output,
        simulation_ns,
        operations,
        &stats,
        mac_count,
        &hardware,
        &compute_sram_counts_from_pass_info,
        0,
    )?;
    print!("{output}");
    Ok(())
}
