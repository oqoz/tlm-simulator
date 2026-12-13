use std::rc::Rc;

use super::{Connection, DeviceResources, FifoId, Flit, FlitKind, Mask, Port, World};
use crate::kernel::{EventId, Kernel, Shared, Time, Wait};

pub const PORTS: usize = 5;
pub const LOCAL: usize = 0;
pub const NORTH: usize = 1;
pub const EAST: usize = 2;
pub const SOUTH: usize = 3;
pub const WEST: usize = 4;
const ALL_PORTS: u8 = (1 << PORTS) - 1;

pub struct Router {
    packet_flits: u32,
    pub clk: Time,
    half: Time,
    wake: EventId,
    end_events: [EventId; PORTS],
    fw_events: [EventId; PORTS],
    pub ibuf: [FifoId; PORTS],
    pub obuf: [FifoId; PORTS],
    fw_flag: [bool; PORTS],
    fw_payload: [Flit; PORTS],
    end_flag: [bool; PORTS],
    route: [u8; PORTS],
    multicast_state: u8,
    locked: u8,
    round_robin: [u8; PORTS],
    connections: [Connection; PORTS],
    portmask: [Mask; PORTS],
}

impl Router {
    pub(crate) fn new(
        resources: &mut DeviceResources<'_>,
        id: usize,
        grid_x: usize,
        grid_y: usize,
        clk: Time,
        output_depth: u32,
        connections: [Connection; PORTS],
    ) -> Self {
        let wake = resources.event();
        let end_events = std::array::from_fn(|_| resources.event());
        let fw_events = std::array::from_fn(|_| resources.event());
        let ibuf = std::array::from_fn(|_| resources.fifo(1, 0, 0));
        let obuf = std::array::from_fn(|_| resources.fifo(output_depth, clk, clk));
        let (x, y) = (id % grid_x, id / grid_x);
        let mut portmask = [Mask::default(); PORTS];
        for dst in 0..grid_x * grid_y {
            let (dx, dy) = (dst % grid_x, dst / grid_x);
            let port = if dx > x {
                EAST
            } else if dx < x {
                WEST
            } else if dy < y {
                NORTH
            } else if dy > y {
                SOUTH
            } else {
                LOCAL
            };
            portmask[port] = portmask[port].with(dst);
        }
        Self {
            packet_flits: resources.packet_flits(),
            clk,
            half: (clk as f64 * 0.5 + 0.5) as Time,
            wake,
            end_events,
            fw_events,
            ibuf,
            obuf,
            fw_flag: [false; PORTS],
            fw_payload: [Flit::default(); PORTS],
            end_flag: [false; PORTS],
            route: [0; PORTS],
            multicast_state: 0,
            locked: 0,
            round_robin: [4; PORTS],
            connections,
            portmask,
        }
    }

    fn switch_allocation(
        &mut self,
        out_dest: &[u8; PORTS],
        valid: u8,
        flits: &[Flit; PORTS],
        num_free: &[u32; PORTS],
    ) -> [u8; PORTS] {
        let mut multicast = 0u8;
        for (i, flit) in flits.iter().enumerate() {
            if valid >> i & 1 == 0 {
                continue;
            }
            let bit = 1 << i;
            if flit.kind == FlitKind::Head {
                if flit.multicast {
                    self.multicast_state |= bit;
                    multicast |= bit;
                } else {
                    self.multicast_state &= !bit;
                }
            } else if self.multicast_state & bit != 0 {
                multicast |= bit;
            }
        }
        let unlocked_outputs = !self.locked & ALL_PORTS;
        let outputs_with_free_slot =
            num_free.iter().enumerate().fold(
                0u8,
                |mask, (o, &free)| if free != 0 { mask | 1 << o } else { mask },
            );
        let outputs_fitting_whole_packet =
            num_free.iter().enumerate().fold(0u8, |mask, (o, &free)| {
                if free >= self.packet_flits {
                    mask | 1 << o
                } else {
                    mask
                }
            });
        let mut unicast_candidate_inputs_of_output = [0u8; PORTS];
        let mut result = [0u8; PORTS];
        let mut outputs_taken_by_multicast = 0u8;
        for i in 0..PORTS {
            if valid >> i & 1 == 0 {
                continue;
            }
            let requested_outputs = out_dest[i] & ALL_PORTS;
            let is_body_or_tail = flits[i].kind != FlitKind::Head;
            if multicast >> i & 1 == 0 {
                let enterable_outputs = if is_body_or_tail {
                    ALL_PORTS
                } else {
                    unlocked_outputs
                };
                let mut grantable_outputs =
                    requested_outputs & outputs_with_free_slot & enterable_outputs;
                while grantable_outputs != 0 {
                    let o = grantable_outputs.trailing_zeros() as usize;
                    unicast_candidate_inputs_of_output[o] |= 1 << i;
                    grantable_outputs &= grantable_outputs - 1;
                }
                continue;
            }
            let acceptable_outputs = if is_body_or_tail {
                ALL_PORTS
            } else {
                unlocked_outputs & outputs_fitting_whole_packet
            };
            let all_requested_outputs_acceptable = requested_outputs & !acceptable_outputs == 0;
            if requested_outputs == 0
                || !all_requested_outputs_acceptable
                || requested_outputs & outputs_taken_by_multicast != 0
            {
                continue;
            }
            outputs_taken_by_multicast |= requested_outputs;
            let mut granted_outputs = requested_outputs;
            while granted_outputs != 0 {
                let o = granted_outputs.trailing_zeros() as usize;
                result[o] = 1 << i;
                granted_outputs &= granted_outputs - 1;
            }
        }
        for (o, (slot, pointer)) in result
            .iter_mut()
            .zip(self.round_robin.iter_mut())
            .enumerate()
        {
            let candidates = unicast_candidate_inputs_of_output[o];
            if candidates == 0 || *slot != 0 {
                continue;
            }
            let candidates_after_pointer = candidates & !((2u8 << *pointer) - 1);
            let chosen_input = if candidates_after_pointer != 0 {
                candidates_after_pointer.trailing_zeros()
            } else {
                candidates.trailing_zeros()
            };
            *slot = 1 << chosen_input;
            *pointer = chosen_input as u8;
        }
        for (o, &m) in result.iter().enumerate() {
            if m == 0 {
                continue;
            }
            for (i, flit) in flits.iter().enumerate() {
                if m >> i & 1 != 0 {
                    match flit.kind {
                        FlitKind::Head => self.locked |= 1 << o,
                        FlitKind::Tail => self.locked &= !(1 << o),
                        FlitKind::Body => {}
                    }
                }
            }
        }
        result
    }
}

impl Router {
    pub(super) fn receive(&mut self, port: usize, flit: Flit, kernel: &mut Kernel) {
        self.fw_payload[port] = flit;
        self.fw_flag[port] = true;
        kernel.notify(self.fw_events[port], 0);
    }

    pub(super) fn acknowledge(&mut self, port: usize, kernel: &mut Kernel) {
        self.end_flag[port] = true;
        kernel.notify(self.end_events[port], 0);
    }
}

pub async fn recv_flit(s: Rc<Shared<World>>, router: usize, port: usize) {
    let (clk, ibuf, fw_event, wake, up) = {
        let w = s.get();
        let r = &w.routers[router];
        (
            r.clk,
            r.ibuf[port],
            r.fw_events[port],
            r.wake,
            r.connections[port].reply_to,
        )
    };
    s.wait(Wait::Time(clk)).await;
    let mut zero = s.get().routers[router].fw_flag[port];
    loop {
        if zero {
            s.wait(Wait::Time(0)).await;
        } else {
            s.wait(Wait::Event(fw_event)).await;
        }
        zero = false;
        loop {
            let flit = {
                let mut w = s.get();
                let r = &mut w.routers[router];
                r.fw_flag[port] = false;
                r.fw_payload[port]
            };
            loop {
                let (free, event) = {
                    let w = s.get();
                    (w.free(ibuf), w.read_event(ibuf))
                };
                if free != 0 {
                    break;
                }
                s.wait(Wait::Event(event)).await;
            }
            {
                let mut w = s.get();
                w.write(ibuf, flit);
                w.end_request(up);
                w.kernel.notify(wake, clk);
            }
            s.wait(Wait::Time(clk)).await;
            let again = s.get().routers[router].fw_flag[port];
            if !again {
                break;
            }
            s.wait(Wait::Time(0)).await;
        }
    }
}

pub async fn send_flit(s: Rc<Shared<World>>, router: usize, port: usize) {
    let (clk, obuf, end_event, down, collect_link_traffic) = {
        let w = s.get();
        let r = &w.routers[router];
        let down = r.connections[port].send_to;
        (
            r.clk,
            r.obuf[port],
            r.end_events[port],
            down,
            w.collect_execution_logs && matches!(down, Port::Router { .. } | Port::D2d { .. }),
        )
    };
    let nop = matches!(down, Port::D2d { .. });
    s.wait(Wait::Time(clk)).await;
    loop {
        loop {
            let (available, event) = {
                let w = s.get();
                (w.available(obuf), w.written_event(obuf))
            };
            if available != 0 {
                break;
            }
            s.wait(Wait::Event(event)).await;
        }
        let ended = {
            let mut w = s.get();
            let flit = w.peek(obuf);
            w.stats.hops += 1;
            if nop {
                w.stats.nop_hops += 1;
            }
            if collect_link_traffic {
                let traffic = &mut w.link_traffic[router][port];
                traffic.flits += 1;
                traffic.payload_bytes += u64::from(flit.bytes);
            }
            w.forward(down, flit);
            w.routers[router].end_flag[port]
        };
        if !ended {
            s.wait(Wait::Event(end_event)).await;
        }
        {
            let mut w = s.get();
            w.routers[router].end_flag[port] = false;
            w.read(obuf);
        }
        s.wait(Wait::Time(clk)).await;
    }
}

pub async fn buf_log_thread(s: Rc<Shared<World>>, router: usize) {
    if !matches!(
        std::env::var("SDL_BUF_LOG").as_deref(),
        Ok("1" | "true" | "TRUE")
    ) {
        return;
    }
    let (half, ibuf, obuf, events) = {
        let mut w = s.get();
        let (half, ibuf, obuf, fw_events) = {
            let r = &w.routers[router];
            (r.half, r.ibuf, r.obuf, r.fw_events)
        };
        (half, ibuf, obuf, w.kernel.event_set(&fw_events))
    };
    loop {
        s.wait(Wait::Time(half)).await;
        let busy = {
            let w = s.get();
            ibuf.iter().chain(&obuf).any(|&fifo| w.available(fifo) > 0)
        };
        s.wait(Wait::Time(half)).await;
        if !busy {
            s.wait(Wait::Any(events)).await;
        }
    }
}

pub async fn main_thread(s: Rc<Shared<World>>, router: usize) {
    let (clk, ibuf, obuf, wake, portmask) = {
        let w = s.get();
        let r = &w.routers[router];
        (r.clk, r.ibuf, r.obuf, r.wake, r.portmask)
    };
    let mut valid = 0u8;
    let mut flits = [Flit::default(); PORTS];
    s.wait(Wait::Time(clk)).await;
    loop {
        loop {
            let any = {
                let w = s.get();
                ibuf.iter().any(|&f| w.available(f) > 0)
            };
            if any {
                break;
            }
            s.wait(Wait::Event(wake)).await;
        }
        {
            let mut w = s.get();
            for i in 0..PORTS {
                if w.available(ibuf[i]) > 0 {
                    valid |= 1 << i;
                    flits[i] = w.peek(ibuf[i]);
                } else {
                    valid &= !(1 << i);
                }
            }
            let mut out_dest = [0u8; PORTS];
            let r = &mut w.routers[router];
            for i in 0..PORTS {
                if valid >> i & 1 == 0 {
                    continue;
                }
                let flit = &flits[i];
                if flit.kind != FlitKind::Head {
                    out_dest[i] = r.route[i];
                } else {
                    let mut m = 0u8;
                    for (o, mask) in portmask.iter().enumerate() {
                        if flit.mask.intersects(mask) {
                            m |= 1 << o;
                        }
                    }
                    if m & (1 << i) != 0 {
                        if w.invalid_route.is_none() {
                            w.invalid_route = Some((router, w.kernel.now()));
                        }
                        return;
                    }
                    out_dest[i] = m;
                    r.route[i] = m;
                }
            }
            let num_free = std::array::from_fn(|o| w.free(obuf[o]));
            let result = w.routers[router].switch_allocation(&out_dest, valid, &flits, &num_free);
            let mut src_of = [0usize; PORTS];
            let mut reads = 0u8;
            let mut writes = 0u8;
            for (o, &m) in result.iter().enumerate() {
                if m != 0 {
                    for i in 0..PORTS {
                        if m >> i & 1 != 0 {
                            src_of[o] = i;
                            reads |= 1 << i;
                        }
                    }
                    writes |= 1 << o;
                }
            }
            for (i, &fifo) in ibuf.iter().enumerate() {
                if reads >> i & 1 != 0 {
                    w.read(fifo);
                }
            }
            for (o, &fifo) in obuf.iter().enumerate() {
                if writes >> o & 1 != 0 {
                    let mut flit = flits[src_of[o]];
                    if flit.kind == FlitKind::Head {
                        flit.mask &= portmask[o];
                    }
                    w.write(fifo, flit);
                }
            }
        }
        s.wait(Wait::Time(clk)).await;
    }
}
