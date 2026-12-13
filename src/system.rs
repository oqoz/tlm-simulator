use std::rc::Rc;

use crate::config::{Clocks, Hardware, Pass};
use crate::kernel::{Shared, Simulator, Time, Wait};
use crate::model::component::{self, Component, Kind, StoreOp};
use crate::model::d2d::{self, D2d};
use crate::model::router::{self, EAST, LOCAL, NORTH, PORTS, Router, SOUTH, WEST};
use crate::model::{Connection, LinkTraffic, Mask, Port, Stats, World};

const TICK: Time = 10_000;

#[derive(Clone, Debug)]
pub struct Workload {
    pub loads: Vec<Vec<(u16, u64)>>,
    pub stores: Vec<Vec<StoreOp>>,
    pub ops: Vec<u32>,
    pub involved: Vec<usize>,
}

impl Workload {
    pub fn new(pass: &Pass, routers: usize) -> Self {
        let mut loads = vec![Vec::new(); routers];
        let mut stores = vec![Vec::new(); routers];
        let mut ops = vec![0; routers];
        for (flow_index, flow) in pass.traffic.iter().enumerate() {
            let mask = flow
                .dst_list
                .iter()
                .fold(Mask::default(), |m, &d| m.with(d));
            stores[flow.src].push(StoreOp {
                mask,
                multicast: flow.dst_list.len() > 1,
                bytes: flow.bytes,
                flow: flow_index as u32,
            });
            for &dst in &flow.dst_list {
                loads[dst].push((flow.src as u16, flow.bytes));
            }
        }
        for operation in &pass.compute_operations {
            if let Some(operations) = ops.get_mut(operation.core) {
                *operations = operation.ops as u32;
            }
        }
        let involved = (0..routers)
            .filter(|&r| !loads[r].is_empty() || !stores[r].is_empty() || ops[r] != 0)
            .collect();
        Self {
            loads,
            stores,
            ops,
            involved,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ComponentLog {
    pub router: usize,
    pub kind: Kind,
    pub clock_period: Time,
    pub load_complete_at: Option<Time>,
    pub compute_complete_at: Option<Time>,
    pub store_complete_at: Option<Time>,
    pub dram_read_flits: u64,
    pub dram_write_flits: u64,
}

#[derive(Clone, Debug)]
pub struct LinkLog {
    pub src_router: usize,
    pub dst_router: usize,
    pub crosses_chiplet_boundary: bool,
    pub flits: u64,
    pub payload_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub start: Time,
    pub end: Time,
    pub stats: Stats,
    pub invalid_route: Option<(usize, Time)>,
    pub component_logs: Vec<ComponentLog>,
    pub completion_order: Vec<usize>,
    pub flow_first_inject_at: Vec<Option<Time>>,
    pub flow_last_eject_at: Vec<Option<Time>>,
    pub link_logs: Vec<LinkLog>,
}

impl Outcome {
    pub fn simulation_ns(&self) -> f64 {
        (self.end - self.start) as f64 / 1000.0
    }
}

struct Link {
    a: usize,
    b: usize,
    port_a: usize,
    port_b: usize,
    cross: bool,
}

fn links(hw: &Hardware) -> Vec<Link> {
    let chip = |cuts: &[usize]| -> Vec<usize> {
        cuts.iter()
            .enumerate()
            .flat_map(|(i, &w)| std::iter::repeat_n(i, w))
            .collect()
    };
    let (mut chip_x, mut chip_y) = (chip(&hw.cut_x), chip(&hw.cut_y));
    chip_x.resize(hw.grid_x, hw.cut_x.len());
    chip_y.resize(hw.grid_y, hw.cut_y.len());
    let gx = hw.grid_x;
    let mut out = Vec::new();
    for r in 0..hw.routers() {
        let (x, y) = (r % gx, r / gx);
        if x + 1 < gx {
            out.push(Link {
                a: r,
                b: r + 1,
                port_a: EAST,
                port_b: WEST,
                cross: chip_x[x] != chip_x[x + 1],
            });
        }
        if y + 1 < hw.grid_y {
            out.push(Link {
                a: r,
                b: r + gx,
                port_a: SOUTH,
                port_b: NORTH,
                cross: chip_y[y] != chip_y[y + 1],
            });
        }
    }
    out
}

fn router_port(router: usize, port: usize) -> Port {
    Port::Router {
        router: router as u16,
        port: port as u8,
    }
}

fn build(hw: &Hardware, clocks: &Clocks, links: &[Link]) -> World {
    let mut router_connections = vec![[Connection::default(); PORTS]; hw.routers()];
    for (id, connections) in router_connections.iter_mut().enumerate() {
        let endpoint = Port::Component { id: id as u16 };
        connections[LOCAL] = Connection::new(endpoint, endpoint);
    }
    let mut d2d_connections = Vec::new();
    for link in links {
        let a = router_port(link.a, link.port_a);
        let b = router_port(link.b, link.port_b);
        let (from_a, from_b) = if link.cross {
            let station = d2d_connections.len() as u16;
            // Side 0 carries A to B and acknowledges A. Side 1 carries B to A.
            d2d_connections.push([Connection::new(b, a), Connection::new(a, b)]);
            let side_a = Port::D2d { station, side: 0 };
            let side_b = Port::D2d { station, side: 1 };
            (
                Connection::new(side_a, side_b),
                Connection::new(side_b, side_a),
            )
        } else {
            (Connection::new(b, b), Connection::new(a, a))
        };
        router_connections[link.a][link.port_a] = from_a;
        router_connections[link.b][link.port_b] = from_b;
    }

    let mut world = World::new(hw.body_flits_per_packet);
    for (id, connections) in router_connections.into_iter().enumerate() {
        let router = Router::new(
            &mut world.device_resources(),
            id,
            hw.grid_x,
            hw.grid_y,
            1_000,
            hw.router_output_depth,
            connections,
        );
        world.routers.push(router);
    }
    for connections in d2d_connections {
        let station = D2d::new(
            &mut world.device_resources(),
            clocks.noc,
            clocks.nop,
            connections,
        );
        world.d2ds.push(station);
    }
    for (r, &kind) in hw.kinds.iter().enumerate().take(hw.routers()) {
        let clk = match kind {
            Kind::Dram => clocks.dram,
            Kind::Core | Kind::Unmapped => clocks.core,
        };
        let component = Component::new(
            &mut world.device_resources(),
            r as u16,
            kind,
            clocks.noc,
            clk,
            hw.macs_per_core,
            router_port(r, LOCAL),
        );
        world.components.push(component);
    }
    world
}

async fn control_thread(s: Rc<Shared<World>>, workload: Rc<Workload>) {
    s.wait(Wait::Time(TICK)).await;
    s.wait(Wait::Time(TICK)).await;
    {
        let mut w = s.get();
        let now = w.kernel.now();
        w.control.start = Some(now);
        for &r in &workload.involved {
            if w.components[r].kind == Kind::Unmapped {
                continue;
            }
            w.start_pass(
                r,
                workload.loads[r].clone(),
                workload.ops[r],
                workload.stores[r].clone(),
            );
        }
    }
}

pub fn simulate(hw: &Hardware, pass: &Pass, clocks: &Clocks) -> Outcome {
    simulate_with_execution_log_collection(hw, pass, clocks, true)
}

pub(crate) fn simulate_with_execution_log_collection(
    hw: &Hardware,
    pass: &Pass,
    clocks: &Clocks,
    collect_execution_logs: bool,
) -> Outcome {
    let workload = Rc::new(Workload::new(pass, hw.routers()));
    let links = links(hw);
    let mut world = build(hw, clocks, &links);
    world.collect_execution_logs = collect_execution_logs;
    if collect_execution_logs {
        world.flow_first_inject_at = vec![None; pass.traffic.len()];
        world.flow_last_eject_at = vec![None; pass.traffic.len()];
        world.link_traffic = vec![[LinkTraffic::default(); PORTS]; world.routers.len()];
    }
    let (routers, stations) = (world.routers.len(), world.d2ds.len());
    let mut sim = Simulator::new(world);
    let s = sim.shared();
    for r in 0..routers {
        sim.spawn(router::main_thread(Rc::clone(&s), r));
        for p in 0..PORTS {
            sim.spawn(router::recv_flit(Rc::clone(&s), r, p));
        }
        for p in 0..PORTS {
            sim.spawn(router::send_flit(Rc::clone(&s), r, p));
        }
        sim.spawn(router::buf_log_thread(Rc::clone(&s), r));
    }
    sim.spawn(control_thread(Rc::clone(&s), Rc::clone(&workload)));
    for d in 0..stations {
        for side in 0..2 {
            sim.spawn(d2d::recv_flit(Rc::clone(&s), d, side));
            sim.spawn(d2d::send_flit(Rc::clone(&s), d, side));
        }
        sim.spawn(d2d::buf_log_thread(Rc::clone(&s), d));
    }
    for &c in &hw.mapped_router_ids {
        sim.spawn(component::input_handler_thread(Rc::clone(&s), c));
        sim.spawn(component::output_handler_thread(Rc::clone(&s), c));
        sim.spawn(component::load_thread(Rc::clone(&s), c));
        sim.spawn(component::compute_thread(Rc::clone(&s), c));
        sim.spawn(component::store_thread(Rc::clone(&s), c));
    }
    let pass_complete = |w: &World| {
        w.control.start.is_some()
            && workload
                .involved
                .iter()
                .all(|&r| w.components[r].complete())
    };
    sim.run(|world| world.invalid_route.is_some() || pass_complete(world));
    let w = s.get();
    Outcome {
        start: w.control.start.unwrap_or(0),
        end: if pass_complete(&w) {
            w.kernel.now()
        } else {
            Time::MAX
        },
        stats: w.stats.clone(),
        invalid_route: w.invalid_route,
        component_logs: if collect_execution_logs {
            w.components
                .iter()
                .enumerate()
                .map(|(router, c)| ComponentLog {
                    router,
                    kind: c.kind,
                    clock_period: c.clk,
                    load_complete_at: c.load_complete_at,
                    compute_complete_at: c.compute_complete_at,
                    store_complete_at: c.store_complete_at,
                    dram_read_flits: c.dram_read_flits,
                    dram_write_flits: c.dram_write_flits,
                })
                .collect()
        } else {
            Vec::new()
        },
        completion_order: w.completion_order.clone(),
        flow_first_inject_at: w.flow_first_inject_at.clone(),
        flow_last_eject_at: w.flow_last_eject_at.clone(),
        link_logs: if collect_execution_logs {
            links
                .into_iter()
                .flat_map(|link| {
                    let summarize = |src_router: usize, dst_router, port: usize| {
                        let traffic = w.link_traffic[src_router][port];
                        LinkLog {
                            src_router,
                            dst_router,
                            crosses_chiplet_boundary: link.cross,
                            flits: traffic.flits,
                            payload_bytes: traffic.payload_bytes,
                        }
                    };
                    [
                        summarize(link.a, link.b, link.port_a),
                        summarize(link.b, link.a, link.port_b),
                    ]
                })
                .collect()
        } else {
            Vec::new()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ClockPeriodsNs, Traffic};

    #[test]
    fn link_logs_count_multicast_flits_and_exact_payload_per_direction() {
        let hardware = Hardware {
            body_flits_per_packet: 16,
            router_output_depth: 33,
            grid_x: 3,
            grid_y: 1,
            clock_periods_ns: ClockPeriodsNs {
                noc: 1.0,
                nop: 2.0,
                core: 1.0,
                dram: 1.0,
            },
            cut_x: vec![2, 1],
            cut_y: vec![1],
            kinds: vec![Kind::Core; 3],
            mapped_router_ids: vec![0, 1, 2],
            macs_per_core: 1024,
        };
        let clocks = hardware.clock_periods_ns.to_picoseconds();
        let pass = Pass {
            traffic: vec![
                Traffic {
                    src: 0,
                    dst_list: vec![1, 2],
                    bytes: 33,
                    ..Traffic::default()
                },
                Traffic {
                    src: 2,
                    dst_list: vec![0],
                    bytes: 32,
                    ..Traffic::default()
                },
            ],
            ..Pass::default()
        };
        let logged = simulate(&hardware, &pass, &clocks);
        let unlogged = simulate_with_execution_log_collection(&hardware, &pass, &clocks, false);
        assert_eq!(logged.invalid_route, None);
        assert_ne!(logged.end, Time::MAX);
        assert_eq!(logged.end, unlogged.end);
        assert!(unlogged.link_logs.is_empty());
        let links: Vec<_> = logged
            .link_logs
            .iter()
            .map(|link| {
                (
                    link.src_router,
                    link.dst_router,
                    link.crosses_chiplet_boundary,
                    link.flits,
                    link.payload_bytes,
                )
            })
            .collect();
        assert_eq!(
            links,
            [
                (0, 1, false, 3, 33),
                (1, 0, false, 2, 32),
                (1, 2, true, 3, 33),
                (2, 1, true, 2, 32),
            ]
        );
    }
}
