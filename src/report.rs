use std::fmt::Write;

use serde::Serialize;

use crate::config::Hardware;
use crate::model::Stats;

pub const E_SRAM_READ: f64 = 0.315255 * 32.0;
pub const E_SRAM_WRITE: f64 = 0.307_859_999_999_999_97 * 32.0;
pub const E_DRAM_READ: f64 = 2688.0;
pub const E_DRAM_WRITE: f64 = 2688.0;
pub const E_NOC_HOP: f64 = 102.4;
pub const E_NOP_HOP: f64 = 614.4;
pub const E_MAC: f64 = 0.018;
const CAP_SRAM_PER_CORE: u32 = 4_000_000;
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
    area_mm2: f64,
    cost_usd: f64,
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
            total.area_mm2 = total.area_mm2.max(group.area_mm2);
            total.cost_usd = total.cost_usd.max(group.cost_usd);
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
        writeln!(out, "  Total area: {:.6} mm2", self.area_mm2).unwrap();
        writeln!(out, "  Total monetary cost: {:.6} USD", self.cost_usd).unwrap();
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
    hardware: &Hardware,
) -> Metrics {
    let energy = Energy::new(stats, mac_count);
    let percent = |amount| g(100.0 * amount / energy.total);
    let throughput = operations as f64 / simulation_ns * 1e9;
    let mut metrics = Metrics {
        latency_ns: simulation_ns,
        operations,
        throughput_ops_per_s: throughput,
        energy_mj: energy.total_mj(),
        area_mm2: 0.0,
        cost_usd: 0.0,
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
    let capacity = u64::from(CAP_SRAM_PER_CORE);
    writeln!(out, "cap_sram_per_core: {capacity}").unwrap();
    let periods = hardware.clock_periods_ns;
    let noc_bandwidth = 32.0 / periods.noc;
    let nop_bandwidth = 32.0 / periods.nop;
    let dram_bandwidth = 32.0 / (periods.dram / 3.0);
    let d2d_area_per_bandwidth = 22973.934116571432;
    let sram_area = capacity as f64 * 0.7712;
    let mac_area = 1024.0 * 57.9;
    let noc_area = noc_bandwidth * 16781.312;
    let core_area = (sram_area + mac_area + noc_area) * 2.2;
    let io_area = (2.0 * (dram_bandwidth * d2d_area_per_bandwidth * hardware.grid_y as f64)
        + (3000000.0 * dram_bandwidth * 4.0 / 128.0 + 4.0 * dram_bandwidth * 204187.0))
        / 1e6;
    let mut total_area = io_area;
    let mut compute_die_areas = Vec::new();
    let mut total_d2d_area = 0.0;
    for &height in &hardware.cut_y {
        for &width in hardware
            .cut_x
            .iter()
            .skip(1)
            .take(hardware.cut_x.len().saturating_sub(2))
        {
            let d2d_area = 2.0 * d2d_area_per_bandwidth * nop_bandwidth * (width + height) as f64;
            total_d2d_area += d2d_area;
            let die_area = (d2d_area + (width * height) as f64 * core_area) * 1.1025 / 1e6;
            total_area += die_area;
            compute_die_areas.push(die_area);
        }
    }
    writeln!(out, "== Area ==").unwrap();
    writeln!(out, "  IO die:      {} mm^2", g(io_area)).unwrap();
    writeln!(out, "  Compute die: {} mm^2", g(total_area - io_area)).unwrap();
    writeln!(
        out,
        "  Core total:  {} mm^2 (per_core={} um^2: sram={}, mac={}, noc={})",
        g(36.0 * (1.1025 * core_area) / 1e6),
        g(core_area),
        g(sram_area),
        g(mac_area),
        g(noc_area)
    )
    .unwrap();
    writeln!(
        out,
        "  D2D:         {} mm^2",
        g(total_d2d_area * 1.1025 / 1e6)
    )
    .unwrap();
    let mut raw_chips = 0.0;
    let mut defect = 0.0;
    for (area, dies, scribe, label) in std::iter::once((io_area * 0.25, 4.0, 0.2, "IO Die")).chain(
        compute_die_areas
            .into_iter()
            .map(|a| (a, 1.0, 0.4, "Computation Die")),
    ) {
        let wafer_die_area = scribe * area.sqrt() + area + 0.2 * 0.2;
        let dies_per_wafer =
            66051.9855417254 / wafer_die_area - 911.06186954104 / (2.0 * wafer_die_area).sqrt();
        let cost_per_die = 5992.0 / dies_per_wafer;
        let die_yield = (0.0008 * area / 10.0 + 1.0).powf(-10.0);
        writeln!(out, "{label} Yield :{}", g(die_yield)).unwrap();
        raw_chips += (cost_per_die + area * 0.005) * dies;
        defect += (5992.0 / (dies_per_wafer * die_yield) - cost_per_die) * dies;
    }
    let package_rate = if total_area > 900.0 {
        2.0
    } else if total_area > 289.0 {
        1.75
    } else {
        1.5
    };
    let packaging = 0.005 * total_area * package_rate;
    let assembly_loss =
        1.0 / 0.99_f64.powf((1 + hardware.cut_x.len() + hardware.cut_y.len()) as f64);
    let package_defect = packaging * assembly_loss;
    let wasted = (defect + raw_chips) * assembly_loss;
    let ddr = 4.0 * dram_bandwidth * 0.109375;
    let cost = packaging + package_defect + wasted + defect + raw_chips + ddr;
    writeln!(out, "== Monetary Cost ==").unwrap();
    writeln!(
        out,
        "  raw_chips={}, defect={}, pkg={}, pkg_defect={}, wasted={}, ddr={}",
        g(raw_chips),
        g(defect),
        g(packaging),
        g(package_defect),
        g(wasted),
        g(ddr)
    )
    .unwrap();
    metrics.area_mm2 = total_area;
    metrics.cost_usd = cost;
    metrics.write_summary(out);
    metrics
}
