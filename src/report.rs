use std::fmt::Write;

use serde::Serialize;

use crate::model::Stats;

pub const E_SRAM_READ: f64 = 0.315255 * 32.0;
pub const E_SRAM_WRITE: f64 = 0.307_859_999_999_999_97 * 32.0;
pub const E_DRAM_READ: f64 = 2688.0;
pub const E_DRAM_WRITE: f64 = 2688.0;
pub const E_NOC_HOP: f64 = 102.4;
pub const E_NOP_HOP: f64 = 614.4;
pub const E_MAC: f64 = 0.018;
const PRECISION: usize = 10;

pub fn general(x: f64, precision: usize) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "-nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let precision = precision.max(1);
    let scientific = format!("{:.*e}", precision - 1, x);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if exponent < -4 || exponent >= precision as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    } else {
        let decimals = (precision as i32 - 1 - exponent).max(0) as usize;
        trim(&format!("{x:.decimals$}"))
    }
}

fn g(x: f64) -> String {
    general(x, PRECISION)
}

pub struct Energy {
    pub sram: f64,
    pub dram: f64,
    pub noc: f64,
    pub mac: f64,
    pub total: f64,
    pub noc_hops: f64,
    pub nop_hops: f64,
    pub mac_count: f64,
}

impl Energy {
    pub fn new(stats: &Stats, mac_count: f64) -> Self {
        let sram = stats.sram_reads as f64 * E_SRAM_READ + stats.sram_writes as f64 * E_SRAM_WRITE;
        let dram = stats.dram_reads as f64 * E_DRAM_READ + stats.dram_writes as f64 * E_DRAM_WRITE;
        let nop_hops = stats.nop_hops as f64;
        let noc_hops = stats.hops as f64 - nop_hops;
        let noc = E_NOC_HOP * noc_hops + E_NOP_HOP * nop_hops;
        let mac = mac_count * E_MAC;
        let total = sram + dram + noc + mac;
        Self {
            sram,
            dram,
            noc,
            mac,
            total,
            noc_hops,
            nop_hops,
            mac_count,
        }
    }

    pub fn total_mj(&self) -> f64 {
        self.total / 1e9
    }
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct Metrics {
    pub(crate) latency_ns: f64,
    operations: u64,
    throughput_ops_per_s: f64,
    energy_mj: f64,
    power_efficiency_ops_per_w: f64,
}

impl Metrics {
    pub(crate) fn sequential(mut groups: impl Iterator<Item = Self>) -> Result<Self, &'static str> {
        let mut total = groups.next().ok_or("cannot summarize an empty case")?;
        for group in groups {
            total.latency_ns += group.latency_ns;
            total.operations = total
                .operations
                .checked_add(group.operations)
                .ok_or("total operation count overflow")?;
            total.energy_mj += group.energy_mj;
        }
        total.throughput_ops_per_s = total.operations as f64 / total.latency_ns * 1e9;
        total.power_efficiency_ops_per_w = total.operations as f64 / (total.energy_mj / 1000.0);
        Ok(total)
    }

    pub(crate) fn write_totals(&self, out: &mut String) {
        writeln!(out, "Total simulation time: {} ns", g(self.latency_ns)).unwrap();
        writeln!(out, "Total OPs: {}", self.operations).unwrap();
        writeln!(
            out,
            "Total throughput: {} OPS",
            g(self.throughput_ops_per_s)
        )
        .unwrap();
    }

    pub(crate) fn write_summary(&self, out: &mut String) {
        writeln!(out, "== Summary ==").unwrap();
        writeln!(out, "  Total energy consumption: {:.6} mJ", self.energy_mj).unwrap();
        let efficiency = if self.power_efficiency_ops_per_w.is_nan() {
            "-nan".to_owned()
        } else {
            format!("{:.6}", self.power_efficiency_ops_per_w)
        };
        writeln!(out, "  Power efficiency: {efficiency} OPS/W").unwrap();
    }
}

pub(crate) fn write_metrics(
    out: &mut String,
    simulation_ns: f64,
    operations: u64,
    stats: &Stats,
    mac_count: f64,
) -> Metrics {
    let energy = Energy::new(stats, mac_count);
    let percent = |amount| g(100.0 * amount / energy.total);
    let throughput = operations as f64 / simulation_ns * 1e9;
    let metrics = Metrics {
        latency_ns: simulation_ns,
        operations,
        throughput_ops_per_s: throughput,
        energy_mj: energy.total_mj(),
        power_efficiency_ops_per_w: throughput / (energy.total_mj() / 1000.0 / simulation_ns * 1e9),
    };
    metrics.write_totals(out);
    writeln!(out, "== Energy Breakdown ==").unwrap();
    writeln!(
        out,
        "  SRAM: {} ({}%) [rd={} @{}, wr={} @{}]",
        g(energy.sram),
        percent(energy.sram),
        g(stats.sram_reads as f64),
        g(E_SRAM_READ),
        g(stats.sram_writes as f64),
        g(E_SRAM_WRITE)
    )
    .unwrap();
    writeln!(
        out,
        "  DRAM: {} ({}%) [rd={} @{}, wr={} @{}]",
        g(energy.dram),
        percent(energy.dram),
        g(stats.dram_reads as f64),
        g(E_DRAM_READ),
        g(stats.dram_writes as f64),
        g(E_DRAM_WRITE)
    )
    .unwrap();
    writeln!(
        out,
        "  NoC:  {} ({}%) [noc_hops={} @{}, nop_hops={} @{}]",
        g(energy.noc),
        percent(energy.noc),
        g(energy.noc_hops),
        g(E_NOC_HOP),
        g(energy.nop_hops),
        g(E_NOP_HOP)
    )
    .unwrap();
    writeln!(
        out,
        "  MAC:  {} ({}%) [cnt={} @{}]",
        g(energy.mac),
        percent(energy.mac),
        g(energy.mac_count),
        g(E_MAC)
    )
    .unwrap();
    metrics.write_summary(out);
    metrics
}
