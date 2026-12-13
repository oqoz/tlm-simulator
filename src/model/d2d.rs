use std::collections::VecDeque;
use std::rc::Rc;

use super::{Connection, DeviceResources, FifoId, Flit, FlitKind, World};
use crate::kernel::{EventId, Kernel, Shared, Time, Wait};

pub struct D2d {
    clk: Time,
    nop_clk: Time,
    half: Time,
    port_events: [EventId; 2],
    end_events: [EventId; 2],
    tail_events: [EventId; 2],
    buf: [FifoId; 2],
    flag: [bool; 2],
    payload: [Flit; 2],
    packet_ready_at: [VecDeque<Time>; 2],
    connections: [Connection; 2],
}

impl D2d {
    pub(crate) fn new(
        resources: &mut DeviceResources<'_>,
        clk: Time,
        nop_clk: Time,
        connections: [Connection; 2],
    ) -> Self {
        let port_events = std::array::from_fn(|_| resources.event());
        let end_events = std::array::from_fn(|_| resources.event());
        let tail_events = std::array::from_fn(|_| resources.event());
        let buf = std::array::from_fn(|_| resources.fifo(resources.packet_flits() + 1, clk, clk));
        Self {
            clk,
            nop_clk,
            half: (clk as f64 * 0.5 + 0.5) as Time,
            port_events,
            end_events,
            tail_events,
            buf,
            flag: [false; 2],
            payload: [Flit::default(); 2],
            packet_ready_at: Default::default(),
            connections,
        }
    }

    pub(super) fn receive(&mut self, side: usize, flit: Flit, kernel: &mut Kernel) {
        self.payload[side] = flit;
        self.flag[side] = true;
        kernel.notify(self.port_events[side], 0);
    }

    pub(super) fn acknowledge(&self, side: usize, kernel: &mut Kernel) {
        kernel.notify(self.end_events[side], 0);
    }
}

pub async fn recv_flit(s: Rc<Shared<World>>, station: usize, side: usize) {
    let (clk, nop_clk, buf, port_event, tail_event, up) = {
        let w = s.get();
        let d = &w.d2ds[station];
        (
            d.clk,
            d.nop_clk,
            d.buf[side],
            d.port_events[side],
            d.tail_events[side],
            d.connections[side].reply_to,
        )
    };
    s.wait(Wait::Time(clk)).await;
    let mut zero = s.get().d2ds[station].flag[side];
    loop {
        if zero {
            s.wait(Wait::Time(0)).await;
        } else {
            s.wait(Wait::Event(port_event)).await;
        }
        zero = false;
        loop {
            let flit = {
                let mut w = s.get();
                let d = &mut w.d2ds[station];
                d.flag[side] = false;
                d.payload[side]
            };
            loop {
                let (free, event) = {
                    let w = s.get();
                    (w.free(buf), w.read_event(buf))
                };
                if free != 0 {
                    break;
                }
                s.wait(Wait::Event(event)).await;
            }
            s.get().write(buf, flit);
            s.wait(Wait::Time(nop_clk.saturating_sub(clk))).await;
            {
                let mut w = s.get();
                w.end_request(up);
                if flit.kind == FlitKind::Tail {
                    let ready_at = w.kernel.now() + clk;
                    w.d2ds[station].packet_ready_at[side].push_back(ready_at);
                    w.kernel.notify(tail_event, clk);
                }
            }
            s.wait(Wait::Time(clk)).await;
            let again = s.get().d2ds[station].flag[side];
            if !again {
                break;
            }
            s.wait(Wait::Time(0)).await;
        }
    }
}

pub async fn send_flit(s: Rc<Shared<World>>, station: usize, side: usize) {
    let (clk, buf, end_event, tail_event, down) = {
        let w = s.get();
        let d = &w.d2ds[station];
        (
            d.clk,
            d.buf[side],
            d.end_events[side],
            d.tail_events[side],
            d.connections[side].send_to,
        )
    };
    s.wait(Wait::Time(clk)).await;
    loop {
        let packet_ready_at = {
            let mut w = s.get();
            w.d2ds[station].packet_ready_at[side].pop_front()
        };
        let Some(packet_ready_at) = packet_ready_at else {
            s.wait(Wait::Event(tail_event)).await;
            continue;
        };
        let now = s.get().kernel.now();
        if packet_ready_at > now {
            s.wait(Wait::Time(packet_ready_at - now)).await;
        }
        loop {
            loop {
                let (available, event) = {
                    let w = s.get();
                    (w.available(buf), w.written_event(buf))
                };
                if available != 0 {
                    break;
                }
                s.wait(Wait::Event(event)).await;
            }
            let flit = {
                let mut w = s.get();
                let flit = w.peek(buf);
                w.forward(down, flit);
                flit
            };
            s.wait(Wait::Event(end_event)).await;
            s.get().read(buf);
            s.wait(Wait::Time(clk)).await;
            if flit.kind == FlitKind::Tail {
                break;
            }
        }
    }
}

pub async fn buf_log_thread(s: Rc<Shared<World>>, station: usize) {
    let (half, buf, events) = {
        let mut w = s.get();
        let (half, buf, port_events) = {
            let d = &w.d2ds[station];
            (d.half, d.buf[0], d.port_events)
        };
        (half, buf, w.kernel.event_set(&port_events))
    };
    loop {
        s.wait(Wait::Time(half)).await;
        let busy = s.get().available(buf) > 0;
        s.wait(Wait::Time(half)).await;
        if !busy {
            s.wait(Wait::Any(events)).await;
        }
    }
}
