use std::rc::Rc;

use super::{FifoId, Flit, FlitKind, Mask, Port, World};
use crate::kernel::{EventId, EventSet, Shared, Time, Wait};

pub const PORTS: usize = 5;
pub const LOCAL: usize = 0;
pub const NORTH: usize = 1;
pub const EAST: usize = 2;
pub const SOUTH: usize = 3;
pub const WEST: usize = 4;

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
    pub down: [Port; PORTS],
    pub up: [Port; PORTS],
    portmask: [Mask; PORTS],
}

impl Router {
    pub fn new(
        world: &mut World,
        id: usize,
        grid_x: usize,
        grid_y: usize,
        clk: Time,
        output_depth: u32,
    ) -> Self {
        let wake = world.kernel.event();
        let end_events = std::array::from_fn(|_| world.kernel.event());
        let fw_events = std::array::from_fn(|_| world.kernel.event());
        let ibuf = std::array::from_fn(|_| world.fifo(1, 0, 0));
        let obuf = std::array::from_fn(|_| world.fifo(output_depth, clk, clk));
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
            packet_flits: world.packet_flits,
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
            down: [Port::None; PORTS],
            up: [Port::None; PORTS],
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
        let locked = self.locked;
        let mut unicast = [0u8; PORTS];
        let mut grant = [0u8; PORTS];
        for i in 0..PORTS {
            if valid >> i & 1 == 0 {
                continue;
            }
            let is_multicast = multicast >> i & 1 != 0;
            let body = flits[i].kind != FlitKind::Head;
            let mut requested = 0u8;
            let mut granted = 0u8;
            for (o, &free) in num_free.iter().enumerate() {
                let bit = 1 << o;
                let request = out_dest[i] & bit != 0;
                let held = locked & bit != 0;
                if request && !is_multicast {
                    if free != 0 && !(!body && held) {
                        unicast[i] |= bit;
                    }
                } else if request && is_multicast {
                    requested |= bit;
                    if body || (!held && free >= self.packet_flits) {
                        granted |= bit;
                    }
                }
            }
            grant[i] = if requested == granted { granted } else { 0 };
        }
        let mut result = [0u8; PORTS];
        for i in 0..PORTS {
            let g = grant[i];
            if g == 0 {
                continue;
            }
            for (o, slot) in result.iter_mut().enumerate() {
                if g >> o & 1 != 0 {
                    *slot |= 1 << i;
                }
            }
            for later in grant.iter_mut().skip(i + 1) {
                let gj = *later;
                if gj != 0 && (0..PORTS).any(|o| gj >> o & 1 != 0 && result[o] != 0) {
                    *later = 0;
                }
            }
        }
        for (o, (slot, pointer)) in result
            .iter_mut()
            .zip(self.round_robin.iter_mut())
            .enumerate()
        {
            let mut candidates = 0u8;
            for (i, mask) in unicast.iter().enumerate() {
                if mask >> o & 1 != 0 {
                    candidates |= 1 << i;
                }
            }
            if candidates != 0 && *slot == 0 {
                let last = usize::from(*pointer);
                for step in 1..=PORTS {
                    let i = (last + step) % PORTS;
                    if candidates >> i & 1 != 0 {
                        *slot = 1 << i;
                        *pointer = i as u8;
                        break;
                    }
                }
            }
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

impl World {
    pub(super) fn router_receive(&mut self, router: usize, port: usize, flit: Flit) {
        let r = &mut self.routers[router];
        r.fw_payload[port] = flit;
        r.fw_flag[port] = true;
        let event = r.fw_events[port];
        self.kernel.notify(event, 0);
    }

    pub(super) fn router_end_request(&mut self, router: usize, port: usize) {
        let r = &mut self.routers[router];
        r.end_flag[port] = true;
        let event = r.end_events[port];
        self.kernel.notify(event, 0);
    }
}

pub async fn recv_flit(s: Rc<Shared<World>>, router: usize, port: usize) {
    let (clk, ibuf, fw_event, wake, up) = {
        let w = s.get();
        let r = &w.routers[router];
        (r.clk, r.ibuf[port], r.fw_events[port], r.wake, r.up[port])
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
    let (clk, obuf, end_event, down) = {
        let w = s.get();
        let r = &w.routers[router];
        (r.clk, r.obuf[port], r.end_events[port], r.down[port])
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
        let w = s.get();
        let r = &w.routers[router];
        (r.half, r.ibuf, r.obuf, EventSet::new(&r.fw_events))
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
