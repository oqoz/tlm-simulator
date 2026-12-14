use serde::Deserialize;

use crate::kernel::Time;
use crate::model::component::Kind;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClockPeriodsNs {
    pub noc: f64,
    pub nop: f64,
    pub core: f64,
    pub dram: f64,
}

impl ClockPeriodsNs {
    pub fn to_picoseconds(self) -> Clocks {
        let ticks = |ns: f64| (ns * 1000.0 + 0.5) as Time;
        Clocks {
            noc: ticks(self.noc),
            nop: ticks(self.nop),
            core: ticks(self.core),
            dram: ticks(self.dram),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Clocks {
    pub noc: Time,
    pub nop: Time,
    pub core: Time,
    pub dram: Time,
}

pub const SRAM_BYTES_PER_CORE: u64 = 4_000_000;

#[derive(Clone, Debug)]
pub struct Hardware {
    pub body_flits_per_packet: u32,
    pub router_output_depth: u32,
    pub grid_x: usize,
    pub grid_y: usize,
    pub clock_periods_ns: ClockPeriodsNs,
    pub cut_x: Vec<usize>,
    pub cut_y: Vec<usize>,
    pub kinds: Vec<Kind>,
    pub mapped_router_ids: Vec<usize>,
    pub macs_per_core: u32,
}

impl Hardware {
    pub fn routers(&self) -> usize {
        self.grid_x * self.grid_y
    }
}

#[derive(Clone, Debug, Default)]
pub struct Traffic {
    pub flow_id: Option<i64>,
    pub src: usize,
    pub tensor_id: String,
    pub dst_list: Vec<usize>,
    pub bytes: u64,
    pub tile_ranges: Vec<(usize, u64, u64)>,
}

#[derive(Clone, Debug)]
pub struct ComputeOperation {
    pub core: usize,
    pub ops: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Pass {
    pub traffic: Vec<Traffic>,
    pub compute_operations: Vec<ComputeOperation>,
}
