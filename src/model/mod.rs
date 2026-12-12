pub mod component;
pub mod d2d;
pub mod router;

use std::collections::VecDeque;

use crate::kernel::{ChannelId, EventId, Kernel, Model, Time};
use component::Component;
use d2d::D2d;
use router::Router;

pub const FLIT_BYTES: u64 = 32;
pub const MAX_ROUTERS: usize = 256;
const MASK_WORDS: usize = MAX_ROUTERS / 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Mask([u64; MASK_WORDS]);

impl Mask {
    pub fn with(mut self, router: usize) -> Self {
        self.0[router / 64] |= 1 << (router % 64);
        self
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.0.iter().zip(&other.0).any(|(a, b)| a & b != 0)
    }
}

impl std::ops::BitAndAssign for Mask {
    fn bitand_assign(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= b;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FlitKind {
    #[default]
    Head,
    Body,
    Tail,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Flit {
    pub kind: FlitKind,
    pub multicast: bool,
    pub src: u16,
    pub flits: u16,
    pub bytes: u16,
    pub mask: Mask,
    pub flow: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FifoId(u32);

pub struct Fifo {
    size: u32,
    buf: VecDeque<Flit>,
    num_readable: u32,
    num_read: u32,
    num_written: u32,
    pending: bool,
    read_delay: Time,
    write_delay: Time,
    pub read_event: EventId,
    pub written_event: EventId,
}

#[derive(Clone, Copy, Debug)]
pub enum Port {
    None,
    Router { router: u16, port: u8 },
    D2d { station: u16, side: u8 },
    Component { id: u16 },
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub hops: u64,
    pub nop_hops: u64,
    pub sram_reads: u64,
    pub sram_writes: u64,
    pub dram_reads: u64,
    pub dram_writes: u64,
}

#[derive(Default)]
pub struct Control {
    pub start: Option<Time>,
}

pub struct World {
    pub packet_flits: u32,
    pub kernel: Kernel,
    pub fifos: Vec<Fifo>,
    pub routers: Vec<Router>,
    pub d2ds: Vec<D2d>,
    pub components: Vec<Component>,
    pub control: Control,
    pub invalid_route: Option<(usize, Time)>,
    pub stats: Stats,
    pub(crate) collect_execution_logs: bool,
    pub completion_order: Vec<usize>,
    pub flow_first_inject_at: Vec<Option<Time>>,
    pub flow_last_eject_at: Vec<Option<Time>>,
}

impl Model for World {
    fn kernel(&mut self) -> &mut Kernel {
        &mut self.kernel
    }

    fn update(&mut self, channel: ChannelId) {
        let fifo = &mut self.fifos[channel.0 as usize];
        fifo.pending = false;
        if fifo.num_read > 0 {
            self.kernel.notify(fifo.read_event, fifo.read_delay);
        }
        if fifo.num_written > 0 {
            self.kernel.notify(fifo.written_event, fifo.write_delay);
        }
        fifo.num_readable = fifo.buf.len() as u32;
        fifo.num_read = 0;
        fifo.num_written = 0;
    }
}

impl World {
    pub fn new(body_flits_per_packet: u32) -> Self {
        Self {
            packet_flits: body_flits_per_packet + 1,
            kernel: Kernel::new(),
            fifos: Vec::new(),
            routers: Vec::new(),
            d2ds: Vec::new(),
            components: Vec::new(),
            control: Control::default(),
            invalid_route: None,
            stats: Stats::default(),
            collect_execution_logs: false,
            completion_order: Vec::new(),
            flow_first_inject_at: Vec::new(),
            flow_last_eject_at: Vec::new(),
        }
    }

    pub fn fifo(&mut self, size: u32, read_delay: Time, write_delay: Time) -> FifoId {
        let read_event = self.kernel.event();
        let written_event = self.kernel.event();
        self.fifos.push(Fifo {
            size,
            buf: VecDeque::with_capacity(size as usize),
            num_readable: 0,
            num_read: 0,
            num_written: 0,
            pending: false,
            read_delay,
            write_delay,
            read_event,
            written_event,
        });
        FifoId((self.fifos.len() - 1) as u32)
    }

    pub fn free(&self, id: FifoId) -> u32 {
        let fifo = &self.fifos[id.0 as usize];
        fifo.size - fifo.num_readable - fifo.num_written
    }

    pub fn available(&self, id: FifoId) -> u32 {
        let fifo = &self.fifos[id.0 as usize];
        fifo.num_readable - fifo.num_read
    }

    pub fn read_event(&self, id: FifoId) -> EventId {
        self.fifos[id.0 as usize].read_event
    }

    pub fn written_event(&self, id: FifoId) -> EventId {
        self.fifos[id.0 as usize].written_event
    }

    fn request_update(&mut self, id: FifoId) {
        let fifo = &mut self.fifos[id.0 as usize];
        self.kernel
            .request_update(ChannelId(id.0), &mut fifo.pending);
    }

    pub fn write(&mut self, id: FifoId, flit: Flit) -> bool {
        if self.free(id) == 0 {
            return false;
        }
        let fifo = &mut self.fifos[id.0 as usize];
        fifo.num_written += 1;
        fifo.buf.push_back(flit);
        self.request_update(id);
        true
    }

    pub fn read(&mut self, id: FifoId) -> Option<Flit> {
        if self.available(id) == 0 {
            return None;
        }
        let fifo = &mut self.fifos[id.0 as usize];
        fifo.num_read += 1;
        let flit = fifo.buf.pop_front();
        self.request_update(id);
        flit
    }

    pub fn peek(&mut self, id: FifoId) -> Flit {
        self.request_update(id);
        self.fifos[id.0 as usize].buf[0]
    }

    pub fn forward(&mut self, to: Port, flit: Flit) {
        match to {
            Port::Router { router, port } => {
                self.router_receive(usize::from(router), usize::from(port), flit)
            }
            Port::D2d { station, side } => {
                self.d2d_receive(usize::from(station), usize::from(side), flit)
            }
            Port::Component { id } => self.component_receive(usize::from(id), flit),
            Port::None => panic!("flit sent to an unconnected port"),
        }
    }

    pub fn end_request(&mut self, to: Port) {
        match to {
            Port::Router { router, port } => {
                self.router_end_request(usize::from(router), usize::from(port))
            }
            Port::D2d { station, side } => {
                self.d2d_end_request(usize::from(station), usize::from(side))
            }
            Port::Component { id } => self.component_end_request(usize::from(id)),
            Port::None => panic!("END_REQ sent to an unconnected port"),
        }
    }
}
