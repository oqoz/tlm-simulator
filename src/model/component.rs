use std::collections::VecDeque;
use std::rc::Rc;

use super::{FLIT_BYTES, FifoId, Flit, FlitKind, Mask, Port, World};
use crate::kernel::{EventId, Shared, Time, Wait};

pub const READ: i32 = 1;
pub const WRITE: i32 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Unmapped,
    Core,
    Dram,
}

#[derive(Clone, Debug)]
pub struct StoreOp {
    pub mask: Mask,
    pub multicast: bool,
    pub bytes: u64,
    pub flow: u32,
}

pub struct Component {
    pub id: u16,
    pub kind: Kind,
    noc: Time,
    pub clk: Time,
    macs: u32,
    start_load: EventId,
    start_compute: EventId,
    start_store: EventId,
    received: EventId,
    packet_ready: EventId,
    tail_in: EventId,
    output_done: EventId,
    end_ack: EventId,
    end_req: EventId,
    write_ready: EventId,
    turn: EventId,
    ififo: FifoId,
    ofifo: FifoId,
    arbiter: VecDeque<i32>,
    flag_received: bool,
    flag_packet: bool,
    flag_tail: bool,
    flag_output_done: bool,
    flag_end_req: bool,
    payload: Option<Flit>,
    pub router: Port,
    pub load_ops: Vec<(u16, u64)>,
    pub store_ops: Vec<StoreOp>,
    pub ops: u32,
    load_done: bool,
    compute_done: bool,
    store_done: bool,
    pub load_complete_at: Option<Time>,
    pub compute_complete_at: Option<Time>,
    pub store_complete_at: Option<Time>,
    pub dram_read_flits: u64,
    pub dram_write_flits: u64,
    completion_recorded: bool,
}

impl Component {
    pub fn new(world: &mut World, id: u16, kind: Kind, noc: Time, clk: Time, macs: u32) -> Self {
        let mut event = || world.kernel.event();
        let start_load = event();
        let start_compute = event();
        let start_store = event();
        let received = event();
        let packet_ready = event();
        let tail_in = event();
        let output_done = event();
        let end_ack = event();
        let end_req = event();
        let write_ready = event();
        let turn = event();
        let ififo = world.fifo(world.packet_flits, 0, 0);
        let output_capacity = if kind == Kind::Dram {
            2 * world.packet_flits
        } else {
            world.packet_flits
        };
        let ofifo = world.fifo(output_capacity, 0, 0);
        Self {
            id,
            kind,
            noc,
            clk,
            macs,
            start_load,
            start_compute,
            start_store,
            received,
            packet_ready,
            tail_in,
            output_done,
            end_ack,
            end_req,
            write_ready,
            turn,
            ififo,
            ofifo,
            arbiter: VecDeque::new(),
            flag_received: false,
            flag_packet: false,
            flag_tail: false,
            flag_output_done: false,
            flag_end_req: false,
            payload: None,
            router: Port::None,
            load_ops: Vec::new(),
            store_ops: Vec::new(),
            ops: 0,
            load_done: true,
            compute_done: true,
            store_done: true,
            load_complete_at: None,
            compute_complete_at: None,
            store_complete_at: None,
            dram_read_flits: 0,
            dram_write_flits: 0,
            completion_recorded: false,
        }
    }

    fn is_dram(&self) -> bool {
        self.kind == Kind::Dram
    }

    pub fn complete(&self) -> bool {
        self.load_done && self.compute_done && self.store_done
    }
}

impl World {
    pub(super) fn component_receive(&mut self, id: usize, flit: Flit) {
        let c = &mut self.components[id];
        c.payload = Some(flit);
        c.flag_received = true;
        let event = c.received;
        self.kernel.notify(event, 0);
    }

    fn record_completion_if_complete(&mut self, id: usize) {
        let c = &mut self.components[id];
        if c.complete() && !c.completion_recorded {
            c.completion_recorded = true;
            self.completion_order.push(id);
        }
    }

    pub(super) fn component_end_request(&mut self, id: usize) {
        let c = &mut self.components[id];
        c.flag_end_req = true;
        let (ack, req) = (c.end_ack, c.end_req);
        self.kernel.notify(ack, 0);
        self.kernel.notify(req, 0);
    }

    pub fn start_pass(
        &mut self,
        id: usize,
        load_ops: Vec<(u16, u64)>,
        ops: u32,
        store_ops: Vec<StoreOp>,
    ) {
        let c = &mut self.components[id];
        c.load_ops = load_ops;
        c.ops = ops;
        c.store_ops = store_ops;
        c.load_done = c.load_ops.is_empty();
        c.compute_done = c.ops == 0;
        c.store_done = c.store_ops.is_empty();
        if self.collect_execution_logs {
            c.load_complete_at = None;
            c.compute_complete_at = None;
            c.store_complete_at = None;
            c.completion_recorded = false;
        }
        let (noc, clk) = (c.noc, c.clk);
        let (load, compute, store) = (!c.load_done, !c.compute_done, !c.store_done);
        let (ev_load, ev_compute, ev_store) = (c.start_load, c.start_compute, c.start_store);
        if load {
            self.kernel.notify(ev_load, noc);
        }
        if compute {
            self.kernel.notify(ev_compute, clk);
        }
        if store {
            self.kernel.notify(ev_store, noc);
        }
    }
}

async fn read_flit(s: &Shared<World>, fifo: FifoId) -> Flit {
    loop {
        let (flit, event) = {
            let mut w = s.get();
            let event = w.written_event(fifo);
            (w.read(fifo), event)
        };
        if let Some(flit) = flit {
            return flit;
        }
        s.wait(Wait::Event(event)).await;
    }
}

fn align(now: Time, clk: Time) -> Option<Time> {
    let r = now.checked_rem(clk)?;
    (r != 0).then(|| clk - r)
}

pub async fn input_handler_thread(s: Rc<Shared<World>>, id: usize) {
    let (noc, fifo, received, tail_in, write_ready, dram, router) = {
        let w = s.get();
        let c = &w.components[id];
        (
            c.noc,
            c.ififo,
            c.received,
            c.tail_in,
            c.write_ready,
            c.is_dram(),
            c.router,
        )
    };
    loop {
        let flagged = s.get().components[id].flag_received;
        if !flagged {
            s.wait(Wait::Event(received)).await;
        }
        loop {
            let now = {
                let mut w = s.get();
                w.components[id].flag_received = false;
                w.kernel.now()
            };
            if let Some(delay) = align(now, noc) {
                s.wait(Wait::Time(delay)).await;
            }
            let Some(flit) = s.get().components[id].payload else {
                break;
            };
            loop {
                let written = s.get().write(fifo, flit);
                if written {
                    break;
                }
                s.wait(Wait::Time(noc)).await;
            }
            let again = {
                let mut w = s.get();
                if flit.kind == FlitKind::Tail {
                    if dram {
                        w.components[id].arbiter.push_back(WRITE);
                        w.kernel.notify(write_ready, 0);
                    }
                    w.components[id].flag_tail = true;
                    w.kernel.notify(tail_in, 0);
                }
                w.end_request(router);
                w.components[id].flag_received
            };
            if !again {
                break;
            }
        }
    }
}

pub async fn output_handler_thread(s: Rc<Shared<World>>, id: usize) {
    let (noc, fifo, packet_ready, end_req, output_done, router) = {
        let w = s.get();
        let c = &w.components[id];
        (
            c.noc,
            c.ofifo,
            c.packet_ready,
            c.end_req,
            c.output_done,
            c.router,
        )
    };
    loop {
        let mut flit = read_flit(&s, fifo).await;
        s.get().components[id].flag_end_req = false;
        if flit.kind == FlitKind::Head {
            let flits = u32::from(flit.flits);
            loop {
                let (available, flagged) = {
                    let w = s.get();
                    (w.available(fifo), w.components[id].flag_packet)
                };
                if available >= flits {
                    break;
                }
                if !flagged {
                    s.wait(Wait::Event(packet_ready)).await;
                }
                s.get().components[id].flag_packet = false;
            }
            let now = s.get().kernel.now();
            if let Some(delay) = align(now, noc) {
                s.wait(Wait::Time(delay)).await;
            }
            let mut sent = 0u32;
            loop {
                let acked = {
                    let mut w = s.get();
                    w.stats.hops += 1;
                    if w.collect_execution_logs && flit.kind == FlitKind::Head {
                        let now = w.kernel.now();
                        if let Some(first) = w.flow_first_inject_at.get_mut(flit.flow as usize) {
                            first.get_or_insert(now);
                        }
                    }
                    w.forward(router, flit);
                    w.components[id].flag_end_req
                };
                if !acked {
                    s.wait(Wait::Event(end_req)).await;
                }
                s.get().components[id].flag_end_req = false;
                s.wait(Wait::Time(noc)).await;
                sent += 1;
                if flits < sent {
                    break;
                }
                flit = read_flit(&s, fifo).await;
            }
        }
        let mut w = s.get();
        w.components[id].flag_output_done = true;
        w.kernel.notify(output_done, 0);
    }
}

pub async fn load_thread(s: Rc<Shared<World>>, id: usize) {
    let (noc, clk, fifo, start, tail_in, turn, write_ready, dram) = {
        let w = s.get();
        let c = &w.components[id];
        (
            c.noc,
            c.clk,
            c.ififo,
            c.start_load,
            c.tail_in,
            c.turn,
            c.write_ready,
            c.is_dram(),
        )
    };
    let turns = s.get().kernel.event_set(&[turn, write_ready]);
    s.wait(Wait::Time(noc)).await;
    let mut boundary = true;
    loop {
        let mut expected: Vec<(u16, u64)> = Vec::new();
        loop {
            s.wait(Wait::Event(start)).await;
            let w = s.get();
            let c = &w.components[id];
            expected.clear();
            for &(src, bytes) in &c.load_ops {
                match expected.iter_mut().find(|(s, _)| *s == src) {
                    Some(entry) => entry.1 += bytes,
                    None => expected.push((src, bytes)),
                }
            }
            if !c.load_ops.is_empty() || !c.load_done {
                break;
            }
        }
        let mut received: Vec<(u16, u64)> = expected.iter().map(|&(src, _)| (src, 0)).collect();
        loop {
            let (done, tail) = {
                let w = s.get();
                let c = &w.components[id];
                (c.load_done, c.flag_tail)
            };
            if done {
                break;
            }
            if !tail && boundary {
                s.wait(Wait::Event(tail_in)).await;
                s.get().components[id].flag_tail = false;
                boundary = true;
            }
            loop {
                if dram && s.get().components[id].arbiter.front() != Some(&WRITE) {
                    loop {
                        s.wait(Wait::Any(turns)).await;
                        if s.get().components[id].arbiter.front() == Some(&WRITE) {
                            break;
                        }
                    }
                }
                let flit = read_flit(&s, fifo).await;
                let now = s.get().kernel.now();
                if let Some(delay) = align(now, clk) {
                    s.wait(Wait::Time(delay)).await;
                }
                if flit.kind == FlitKind::Head {
                    boundary = false;
                } else {
                    if let Some(entry) = received.iter_mut().find(|(src, _)| *src == flit.src) {
                        entry.1 += u64::from(flit.bytes);
                    }
                    let mut w = s.get();
                    if dram {
                        w.stats.dram_writes += 1;
                        if w.collect_execution_logs {
                            w.components[id].dram_write_flits += 1;
                        }
                    } else {
                        w.stats.sram_writes += 1;
                    }
                    if w.collect_execution_logs && flit.kind == FlitKind::Tail {
                        let now = w.kernel.now();
                        if let Some(last) = w.flow_last_eject_at.get_mut(flit.flow as usize) {
                            *last = Some(last.map_or(now, |previous| previous.max(now)));
                        }
                    }
                }
                s.wait(Wait::Time(clk)).await;
                if flit.kind != FlitKind::Tail {
                    break;
                }
                let complete = expected
                    .iter()
                    .zip(&received)
                    .all(|(&(_, want), &(_, got))| got >= want);
                let (done, tail) = {
                    let mut w = s.get();
                    if dram {
                        w.components[id].arbiter.pop_front();
                        w.kernel.notify(turn, 0);
                    }
                    if complete {
                        w.components[id].load_done = true;
                        if w.collect_execution_logs {
                            w.components[id].load_complete_at = Some(w.kernel.now());
                            w.record_completion_if_complete(id);
                        }
                    }
                    let c = &w.components[id];
                    (c.load_done, c.flag_tail)
                };
                boundary = true;
                if done {
                    break;
                }
                if !tail {
                    s.wait(Wait::Event(tail_in)).await;
                    s.get().components[id].flag_tail = false;
                    continue;
                }
                break;
            }
        }
    }
}

pub async fn compute_thread(s: Rc<Shared<World>>, id: usize) {
    let (clk, macs, start) = {
        let w = s.get();
        let c = &w.components[id];
        (c.clk, c.macs, c.start_compute)
    };
    loop {
        s.wait(Wait::Event(start)).await;
        let ops = s.get().components[id].ops;
        if ops != 0 {
            let cycles = (clk as f64 * f64::from(ops) + 0.5) as i64;
            let delay = (cycles as f64 / f64::from(macs) + 0.5) as i64;
            s.wait(Wait::Time(delay as Time)).await;
        }
        let mut w = s.get();
        w.components[id].compute_done = true;
        if w.collect_execution_logs {
            if ops != 0 {
                w.components[id].compute_complete_at = Some(w.kernel.now());
            }
            w.record_completion_if_complete(id);
        }
    }
}

pub async fn store_thread(s: Rc<Shared<World>>, id: usize) {
    let (clk, fifo, start, packet_ready, output_done, turn, dram, src) = {
        let w = s.get();
        let c = &w.components[id];
        (
            c.clk,
            c.ofifo,
            c.start_store,
            c.packet_ready,
            c.output_done,
            c.turn,
            c.is_dram(),
            c.id,
        )
    };
    loop {
        s.wait(Wait::Event(start)).await;
        let packet_flits = s.get().packet_flits;
        let packet_bytes = u64::from(packet_flits - 1) * FLIT_BYTES;
        let ops = s.get().components[id].store_ops.clone();
        for op in ops {
            let packets = op.bytes.div_ceil(packet_bytes);
            let mut sent = 0u64;
            for _ in 0..packets {
                if dram {
                    loop {
                        let (free, flagged) = {
                            let w = s.get();
                            (w.free(fifo), w.components[id].flag_output_done)
                        };
                        if free > packet_flits - 1 {
                            break;
                        }
                        if !flagged {
                            s.wait(Wait::Event(output_done)).await;
                        }
                        s.get().components[id].flag_output_done = false;
                    }
                    let mine = {
                        let mut w = s.get();
                        let arbiter = &mut w.components[id].arbiter;
                        arbiter.push_back(READ);
                        arbiter.front() == Some(&READ)
                    };
                    if !mine {
                        loop {
                            s.wait(Wait::Event(turn)).await;
                            if s.get().components[id].arbiter.front() == Some(&READ) {
                                break;
                            }
                        }
                    }
                }
                let payload = packet_bytes.min(op.bytes - sent);
                let flits = payload.div_ceil(FLIT_BYTES) as u16;
                let head = Flit {
                    kind: FlitKind::Head,
                    multicast: op.multicast,
                    src,
                    flits,
                    bytes: 0,
                    mask: op.mask,
                    flow: op.flow,
                };
                loop {
                    let written = s.get().write(fifo, head);
                    if written {
                        break;
                    }
                    s.wait(Wait::Time(clk)).await;
                }
                for j in 0..u64::from(flits) {
                    let kind = if j + 1 >= u64::from(flits) {
                        FlitKind::Tail
                    } else {
                        FlitKind::Body
                    };
                    let bytes = if payload <= (j + 1) * FLIT_BYTES {
                        payload - j * FLIT_BYTES
                    } else {
                        FLIT_BYTES
                    };
                    let body = Flit {
                        kind,
                        bytes: bytes as u16,
                        ..head
                    };
                    loop {
                        let written = s.get().write(fifo, body);
                        if written {
                            break;
                        }
                        s.wait(Wait::Time(clk)).await;
                    }
                    {
                        let mut w = s.get();
                        if dram {
                            w.stats.dram_reads += 1;
                            if w.collect_execution_logs {
                                w.components[id].dram_read_flits += 1;
                            }
                        } else {
                            w.stats.sram_reads += 1;
                        }
                    }
                    s.wait(Wait::Time(clk)).await;
                }
                let mut w = s.get();
                if dram {
                    w.components[id].arbiter.pop_front();
                    w.kernel.notify(turn, 0);
                }
                w.components[id].flag_packet = true;
                sent += payload;
                w.kernel.notify(packet_ready, 0);
            }
        }
        let mut w = s.get();
        w.components[id].store_done = true;
        if w.collect_execution_logs {
            w.components[id].store_complete_at = Some(w.kernel.now());
            w.record_completion_if_complete(id);
        }
    }
}
