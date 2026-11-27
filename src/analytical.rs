use std::collections::{BTreeSet, HashMap};

use crate::config::{ConfigError, Hardware, Pass, parse_time_ns};
use crate::model::Stats;

const FLIT_PAYLOAD_BYTES: u64 = 32;
const PACKET_PAYLOAD_BYTES: u64 = 512;
const ACCESS_WORDS_PER_FULL_PACKET: u64 = 16;

type VirtualGridPosition = (usize, usize);
type DirectedVirtualLink = (VirtualGridPosition, VirtualGridPosition);

pub struct AnalyticalEstimate {
    pub simulation_ns: f64,
    pub stats: Stats,
}

struct ClockPeriodsNs {
    noc: f64,
    nop: f64,
    core: f64,
    dram: f64,
}

struct ChipletLayout {
    grid_x: usize,
    grid_y: usize,
    chiplet_of_column: Vec<usize>,
    chiplet_of_row: Vec<usize>,
}

impl ChipletLayout {
    fn new(hardware: &Hardware) -> Self {
        let chiplet_of_each_cell = |cuts: &[usize], extent: usize| -> Vec<usize> {
            let mut chiplets: Vec<_> = cuts
                .iter()
                .enumerate()
                .flat_map(|(chiplet, &width)| std::iter::repeat_n(chiplet, width))
                .collect();
            chiplets.resize(extent, cuts.len());
            chiplets
        };
        Self {
            grid_x: hardware.grid_x,
            grid_y: hardware.grid_y,
            chiplet_of_column: chiplet_of_each_cell(&hardware.cut_x, hardware.grid_x),
            chiplet_of_row: chiplet_of_each_cell(&hardware.cut_y, hardware.grid_y),
        }
    }

    fn link_crosses_chiplet_boundary_inside_real_grid(&self, link: DirectedVirtualLink) -> bool {
        let (from, to) = link;
        let inside_real_grid = |(x, y): VirtualGridPosition| x < self.grid_x && y < self.grid_y;
        if !inside_real_grid(from) || !inside_real_grid(to) {
            return false;
        }
        let chiplet_of =
            |(x, y): VirtualGridPosition| (self.chiplet_of_column[x], self.chiplet_of_row[y]);
        chiplet_of(from) != chiplet_of(to)
    }
}

fn virtual_grid_position_of_router(router: usize, grid_width: usize) -> VirtualGridPosition {
    (router % grid_width, router / grid_width)
}

fn router_counts_as_dram_by_column_rule(router: usize, grid_width: usize) -> bool {
    matches!(router % grid_width, 0 | 7)
}

fn flits_of_flow_rounded_down(bytes: u64) -> u64 {
    bytes / FLIT_PAYLOAD_BYTES + bytes / PACKET_PAYLOAD_BYTES
}

fn access_words_of_full_packets(bytes: u64) -> u64 {
    ACCESS_WORDS_PER_FULL_PACKET * (bytes / PACKET_PAYLOAD_BYTES)
}

fn xy_multicast_tree_links_on_virtual_grid(
    grid_width: usize,
    source_router: usize,
    destination_routers: &[usize],
) -> BTreeSet<DirectedVirtualLink> {
    let mut links = BTreeSet::new();
    let (source_x, source_y) = virtual_grid_position_of_router(source_router, grid_width);
    let leftmost_destination = destination_routers
        .iter()
        .map(|id| id % grid_width)
        .fold(7, usize::min);
    for x in leftmost_destination..source_x {
        links.insert(((x + 1, source_y), (x, source_y)));
    }
    for &destination_router in destination_routers {
        let (destination_x, destination_y) =
            virtual_grid_position_of_router(destination_router, grid_width);
        let (mut x, mut y) = (source_x, source_y);
        while x != destination_x {
            let next_x = if destination_x > x { x + 1 } else { x - 1 };
            links.insert(((x, y), (next_x, y)));
            x = next_x;
        }
        while y != destination_y {
            let next_y = if destination_y > y { y + 1 } else { y - 1 };
            links.insert(((x, y), (x, next_y)));
            y = next_y;
        }
    }
    links
}

pub fn estimate(hardware: &Hardware, pass: &Pass) -> Result<AnalyticalEstimate, ConfigError> {
    let clock_periods_ns = ClockPeriodsNs {
        noc: parse_time_ns(&hardware.clock_strings[0])?,
        nop: parse_time_ns(&hardware.clock_strings[1])?,
        core: parse_time_ns(&hardware.clock_strings[2])?,
        dram: parse_time_ns(&hardware.clock_strings[3])?,
    };
    let chiplet_layout = ChipletLayout::new(hardware);
    let router_count = hardware.routers();
    let mut flits_on_virtual_link: HashMap<DirectedVirtualLink, u64> = HashMap::new();
    let mut flits_leaving_router_port = vec![0u64; router_count];
    let mut flits_entering_router_port = vec![0u64; router_count];
    let mut stats = Stats::default();
    let mut noc_hops = 0u64;
    let mut nop_hops = 0u64;
    for flow in &pass.traffic {
        let flits = flits_of_flow_rounded_down(flow.bytes);
        let access_words = access_words_of_full_packets(flow.bytes);
        for link in
            xy_multicast_tree_links_on_virtual_grid(hardware.grid_x, flow.src, &flow.dst_list)
        {
            *flits_on_virtual_link.entry(link).or_default() += flits;
            if chiplet_layout.link_crosses_chiplet_boundary_inside_real_grid(link) {
                nop_hops += flits;
            } else {
                noc_hops += flits;
            }
        }
        let destinations: BTreeSet<_> = flow.dst_list.iter().copied().collect();
        noc_hops += flits * (1 + destinations.len() as u64);
        for destination in destinations {
            flits_entering_router_port[destination] += flits;
        }
        flits_leaving_router_port[flow.src] += flits;
        if router_counts_as_dram_by_column_rule(flow.src, hardware.grid_x) {
            stats.dram_reads += access_words;
        } else {
            stats.sram_reads += access_words;
        }
        for &destination in &flow.dst_list {
            if router_counts_as_dram_by_column_rule(destination, hardware.grid_x) {
                stats.dram_writes += access_words;
            } else {
                stats.sram_writes += access_words;
            }
        }
    }
    stats.hops = noc_hops + nop_hops;
    stats.nop_hops = nop_hops;
    let mut longest_resource_time_ns = 0.0f64;
    for (&link, &flits) in &flits_on_virtual_link {
        let period_ns = if chiplet_layout.link_crosses_chiplet_boundary_inside_real_grid(link) {
            clock_periods_ns.nop
        } else {
            clock_periods_ns.noc
        };
        longest_resource_time_ns = longest_resource_time_ns.max(flits as f64 * period_ns);
    }
    for router in 0..router_count {
        let period_ns = if router.is_multiple_of(hardware.grid_x)
            || router % hardware.grid_x + 1 == hardware.grid_x
        {
            clock_periods_ns.dram
        } else {
            clock_periods_ns.noc
        };
        for port_flits in [
            flits_leaving_router_port[router],
            flits_entering_router_port[router],
        ] {
            longest_resource_time_ns = longest_resource_time_ns.max(port_flits as f64 * period_ns);
        }
    }
    for operation in &pass.compute_operations {
        let compute_time_ns =
            operation.ops as i64 as f64 / f64::from(hardware.macs_per_core) * clock_periods_ns.core;
        longest_resource_time_ns = longest_resource_time_ns.max(compute_time_ns);
    }
    Ok(AnalyticalEstimate {
        simulation_ns: longest_resource_time_ns,
        stats,
    })
}
