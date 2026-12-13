use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::config::Pass;
use crate::model::component::Kind;
use crate::report::Metrics;
use crate::system::Outcome;

#[derive(Serialize)]
pub(crate) struct GroupResult {
    pub id: String,
    #[serde(flatten)]
    pub metrics: Metrics,
}

#[derive(Serialize)]
struct RunResult<'a> {
    schema_version: u32,
    mode: &'a str,
    pass_mode: &'static str,
    #[serde(flatten)]
    metrics: Metrics,
    groups: &'a [GroupResult],
}

pub(crate) fn write_run_result(
    directory: &Path,
    mode: &str,
    metrics: Metrics,
    groups: &[GroupResult],
) -> io::Result<()> {
    let mut json = serde_json::to_vec_pretty(&RunResult {
        schema_version: 1,
        mode,
        pass_mode: "internal",
        metrics,
        groups,
    })?;
    json.push(b'\n');
    fs::create_dir_all(directory)?;

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let (temporary, mut file) = loop {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = directory.join(format!(".result.{}.{sequence}.tmp", std::process::id()));
        match fs::File::create_new(&path) {
            Ok(file) => break (path, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let written = file.write_all(&json);
    drop(file);
    let result = written.and_then(|()| fs::rename(&temporary, directory.join("result.json")));
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub(crate) fn write_tlm_logs(directory: &Path, outcome: &Outcome, pass: &Pass) -> io::Result<()> {
    write_execution_logs(directory, outcome, pass)?;
    let mut rows = String::from("src_router,dst_router,link_type,flits,payload_bytes\n");
    for link in &outcome.link_logs {
        let link_type = if link.crosses_chiplet_boundary {
            "nop"
        } else {
            "noc"
        };
        writeln!(
            rows,
            "{},{},{link_type},{},{}",
            link.src_router, link.dst_router, link.flits, link.payload_bytes
        )
        .unwrap();
    }
    fs::write(directory.join("link_stats.csv"), rows)
}

fn nanoseconds_or_not_available(time_ps: Option<u64>) -> String {
    match time_ps {
        Some(time_ps) => format!("{:.3}", time_ps as f64 / 1000.0),
        None => "NA".into(),
    }
}

fn six_significant_digits_like_cpp_stream(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    let text = if (-5..6).contains(&exponent) {
        format!("{:.*}", (5 - exponent) as usize, value)
    } else {
        format!("{:.5e}", value)
    };
    if text.contains('e') || !text.contains('.') {
        return text;
    }
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn write_execution_logs(directory: &Path, outcome: &Outcome, pass: &Pass) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let mut execution_time = String::from(
        "component_name,component_type,router_id,pass_index,load_complete_ns,compute_complete_ns,store_complete_ns\n",
    );
    for &router in &outcome.completion_order {
        let log = &outcome.component_logs[router];
        let type_name = if log.kind == Kind::Dram {
            "dram"
        } else {
            "core"
        };
        execution_time.push_str(&format!(
            "{type_name}_{router},{type_name},{router},1,{},{},{}\n",
            nanoseconds_or_not_available(log.load_complete_at),
            nanoseconds_or_not_available(log.compute_complete_at),
            nanoseconds_or_not_available(log.store_complete_at),
        ));
    }
    fs::write(directory.join("execution_time.csv"), execution_time)?;
    let mut dram_access =
        String::from("router_id,read_count(R),write_count(W),access_count(R+W),eff_BW\n");
    for log in outcome
        .component_logs
        .iter()
        .filter(|log| log.kind == Kind::Dram)
    {
        let access_count = log.dram_read_flits + log.dram_write_flits;
        if access_count == 0 {
            continue;
        }
        let last_complete_ps = [log.load_complete_at, log.store_complete_at]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or(0);
        let window_ns = last_complete_ps.saturating_sub(log.clock_period) as f64 / 1000.0;
        let effective_bandwidth = if window_ns > 0.0 {
            (access_count * 32) as f64 / window_ns
        } else {
            0.0
        };
        dram_access.push_str(&format!(
            "{},{},{},{},{}\n",
            log.router,
            log.dram_read_flits,
            log.dram_write_flits,
            access_count,
            six_significant_digits_like_cpp_stream(effective_bandwidth)
        ));
    }
    fs::write(directory.join("dram_access.csv"), dram_access)?;
    let microsecond_text = |time_ps: Option<u64>| match time_ps {
        Some(time_ps) => format!("{:.6}", time_ps as f64 / 1000.0),
        None => "NA".into(),
    };
    let mut flow_rows = String::from(
        "flow_id,src,dst,tensor,amount,dim0,dim1,dim2,dim3,t_first_inject_ns,t_last_eject_ns\n",
    );
    for (flow_index, traffic) in pass.traffic.iter().enumerate() {
        let destinations: Vec<String> = traffic.dst_list.iter().map(ToString::to_string).collect();
        let mut ranges = vec![String::new(); 4];
        for &(dimension, start, end) in &traffic.tile_ranges {
            if let Some(slot) = ranges.get_mut(dimension) {
                *slot = format!("{start}-{end}");
            }
        }
        flow_rows.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{}\n",
            traffic.flow_id.unwrap_or(flow_index as i64),
            traffic.src,
            destinations.join("/"),
            traffic.tensor_id,
            traffic.bytes,
            ranges[0],
            ranges[1],
            ranges[2],
            ranges[3],
            microsecond_text(
                outcome
                    .flow_first_inject_at
                    .get(flow_index)
                    .copied()
                    .flatten()
            ),
            microsecond_text(
                outcome
                    .flow_last_eject_at
                    .get(flow_index)
                    .copied()
                    .flatten()
            ),
        ));
    }
    fs::write(directory.join("flowID.csv"), flow_rows)
}
