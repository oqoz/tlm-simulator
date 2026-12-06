use std::cell::{Cell, RefCell, RefMut};
use std::collections::VecDeque;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

pub type Time = u64;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct EventId(u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ThreadId(u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ChannelId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EventSetId(u32);

#[derive(Clone, Copy, Debug)]
struct EventSet {
    ids: [EventId; 5],
    len: u8,
}

impl EventSet {
    fn new(events: &[EventId]) -> Self {
        let mut ids = [EventId::default(); 5];
        ids[..events.len()].copy_from_slice(events);
        Self {
            ids,
            len: events.len() as u8,
        }
    }

    fn as_slice(&self) -> &[EventId] {
        &self.ids[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Wait {
    Time(Time),
    Event(EventId),
    Any(EventSetId),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pending {
    None,
    Delta,
    Timed(u32),
}

struct Event {
    pending: Pending,
    threads: Vec<ThreadId>,
    thread_owning_this_timeout: Option<ThreadId>,
}

struct TimedSlot {
    time: Time,
    event: Option<EventId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trigger {
    None,
    Event,
    OrList,
    Timeout,
}

struct ThreadState {
    runnable: bool,
    trigger: Trigger,
    or_events: Option<EventSetId>,
    timeout: EventId,
}

pub struct Kernel {
    now: Time,
    delta_count: u64,
    heap: Vec<(Time, u32)>,
    slots: Vec<TimedSlot>,
    free_slots: Vec<u32>,
    events: Vec<Event>,
    event_sets: Vec<EventSet>,
    delta_events: Vec<EventId>,
    push: Vec<ThreadId>,
    pop: VecDeque<ThreadId>,
    updates: Vec<ChannelId>,
    threads: Vec<ThreadState>,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel {
    pub fn new() -> Self {
        Self {
            now: 0,
            delta_count: 0,
            heap: vec![(0, 0)],
            slots: Vec::new(),
            free_slots: Vec::new(),
            events: Vec::new(),
            event_sets: Vec::new(),
            delta_events: Vec::new(),
            push: Vec::new(),
            pop: VecDeque::new(),
            updates: Vec::new(),
            threads: Vec::new(),
        }
    }

    pub fn now(&self) -> Time {
        self.now
    }

    pub fn delta_count(&self) -> u64 {
        self.delta_count
    }

    pub fn event(&mut self) -> EventId {
        let id = EventId(self.events.len() as u32);
        self.events.push(Event {
            pending: Pending::None,
            threads: Vec::new(),
            thread_owning_this_timeout: None,
        });
        id
    }

    pub fn event_set(&mut self, events: &[EventId]) -> EventSetId {
        let id = EventSetId(self.event_sets.len() as u32);
        self.event_sets.push(EventSet::new(events));
        id
    }

    fn add_thread(&mut self) -> ThreadId {
        let timeout = self.event();
        let id = ThreadId(self.threads.len() as u32);
        self.events[timeout.0 as usize].thread_owning_this_timeout = Some(id);
        self.threads.push(ThreadState {
            runnable: false,
            trigger: Trigger::None,
            or_events: None,
            timeout,
        });
        id
    }

    fn slot(&mut self, time: Time, event: EventId) -> u32 {
        let slot = TimedSlot {
            time,
            event: Some(event),
        };
        match self.free_slots.pop() {
            Some(id) => {
                self.slots[id as usize] = slot;
                id
            }
            None => {
                self.slots.push(slot);
                (self.slots.len() - 1) as u32
            }
        }
    }

    fn time_of(&self, heap_index: usize) -> Time {
        self.heap[heap_index].0
    }

    fn heap_insert(&mut self, slot: u32) {
        let time = self.slots[slot as usize].time;
        self.heap.push((0, 0));
        let mut i = self.heap.len() - 1;
        while i > 1 && self.time_of(i >> 1) > time {
            self.heap[i] = self.heap[i >> 1];
            i >>= 1;
        }
        self.heap[i] = (time, slot);
    }

    fn heap_extract(&mut self) -> u32 {
        let top = self.heap[1].1;
        let last = self.heap.pop().unwrap_or_default();
        let n = self.heap.len() - 1;
        if n >= 1 {
            let (sinking_time, _) = last;
            let mut hole = 1;
            loop {
                let l = hole << 1;
                if l > n {
                    break;
                }
                let r = l + 1;
                let (mut earliest_child, earliest_time) = if self.time_of(l) < sinking_time {
                    (l, self.time_of(l))
                } else {
                    (hole, sinking_time)
                };
                if r <= n && self.time_of(r) < earliest_time {
                    earliest_child = r;
                }
                if earliest_child == hole {
                    break;
                }
                self.heap[hole] = self.heap[earliest_child];
                hole = earliest_child;
            }
            self.heap[hole] = last;
        }
        top
    }

    fn cancel_timed(&mut self, event: EventId) {
        if let Pending::Timed(slot) = self.events[event.0 as usize].pending {
            self.slots[slot as usize].event = None;
        }
        self.events[event.0 as usize].pending = Pending::None;
    }

    pub fn notify(&mut self, event: EventId, delay: Time) {
        let pending = self.events[event.0 as usize].pending;
        if pending == Pending::Delta {
            return;
        }
        if delay == 0 {
            self.cancel_timed(event);
            self.delta_events.push(event);
            self.events[event.0 as usize].pending = Pending::Delta;
            return;
        }
        if let Pending::Timed(slot) = pending {
            if self.slots[slot as usize].time <= self.now + delay {
                return;
            }
            self.cancel_timed(event);
        }
        let slot = self.slot(self.now + delay, event);
        self.heap_insert(slot);
        self.events[event.0 as usize].pending = Pending::Timed(slot);
    }

    pub fn request_update(&mut self, channel: ChannelId, pending: &mut bool) {
        if !*pending {
            *pending = true;
            self.updates.push(channel);
        }
    }

    pub fn take_updates(&mut self) -> Vec<ChannelId> {
        std::mem::take(&mut self.updates)
    }

    pub fn restore_updates(&mut self, mut updates: Vec<ChannelId>) {
        updates.clear();
        if self.updates.is_empty() {
            self.updates = updates;
        }
    }

    fn remove_waiter(&mut self, event: EventId, thread: ThreadId) {
        let list = &mut self.events[event.0 as usize].threads;
        if let Some(j) = list.iter().rposition(|&t| t == thread) {
            list.swap_remove(j);
        }
    }

    fn trigger(&mut self, event: EventId) {
        self.events[event.0 as usize].pending = Pending::None;
        if let Some(thread) = self.events[event.0 as usize].thread_owning_this_timeout {
            let state = &mut self.threads[thread.0 as usize];
            if state.trigger == Trigger::Timeout && !state.runnable {
                state.trigger = Trigger::None;
                state.runnable = true;
                self.push.push(thread);
            }
            return;
        }
        let mut list = std::mem::take(&mut self.events[event.0 as usize].threads);
        if !list.is_empty() {
            let order = std::iter::once(0).chain((1..list.len()).rev());
            for i in order {
                let thread = list[i];
                let state = &self.threads[thread.0 as usize];
                if state.runnable {
                    continue;
                }
                if state.trigger == Trigger::OrList
                    && let Some(set_id) = self.threads[thread.0 as usize].or_events.take()
                {
                    let set = self.event_sets[set_id.0 as usize];
                    for &other in set.as_slice().iter().rev() {
                        if other != event {
                            self.remove_waiter(other, thread);
                        }
                    }
                }
                let state = &mut self.threads[thread.0 as usize];
                state.trigger = Trigger::None;
                state.runnable = true;
                self.push.push(thread);
            }
        }
        list.clear();
        let slot = &mut self.events[event.0 as usize].threads;
        if slot.is_empty() {
            *slot = list;
        }
    }

    fn register(&mut self, thread: ThreadId, wait: Wait) {
        match wait {
            Wait::Time(delay) => {
                let timeout = self.threads[thread.0 as usize].timeout;
                if delay == 0 {
                    self.delta_events.push(timeout);
                    self.events[timeout.0 as usize].pending = Pending::Delta;
                } else {
                    let slot = self.slot(self.now + delay, timeout);
                    self.heap_insert(slot);
                    self.events[timeout.0 as usize].pending = Pending::Timed(slot);
                }
                self.threads[thread.0 as usize].trigger = Trigger::Timeout;
            }
            Wait::Event(event) => {
                self.events[event.0 as usize].threads.push(thread);
                self.threads[thread.0 as usize].trigger = Trigger::Event;
            }
            Wait::Any(set_id) => {
                let set = self.event_sets[set_id.0 as usize];
                for &event in set.as_slice().iter().rev() {
                    self.events[event.0 as usize].threads.push(thread);
                }
                let state = &mut self.threads[thread.0 as usize];
                state.or_events = Some(set_id);
                state.trigger = Trigger::OrList;
            }
        }
    }

    fn next_runnable(&mut self) -> Option<ThreadId> {
        if self.pop.is_empty() {
            self.pop.extend(self.push.drain(..));
        }
        let thread = self.pop.pop_front()?;
        self.threads[thread.0 as usize].runnable = false;
        Some(thread)
    }

    fn trigger_delta(&mut self) {
        let events = std::mem::take(&mut self.delta_events);
        for &event in events.iter().rev() {
            self.trigger(event);
        }
        let mut events = events;
        events.clear();
        if self.delta_events.is_empty() {
            self.delta_events = events;
        }
    }

    fn advance(&mut self) -> bool {
        loop {
            while self.heap.len() > 1 && self.slots[self.heap[1].1 as usize].event.is_none() {
                let slot = self.heap_extract();
                self.free_slots.push(slot);
            }
            if self.heap.len() == 1 {
                return false;
            }
            let time = self.time_of(1);
            self.now = time;
            loop {
                let slot = self.heap_extract();
                if let Some(event) = self.slots[slot as usize].event {
                    self.trigger(event);
                }
                self.free_slots.push(slot);
                if self.heap.len() == 1 || self.time_of(1) != time {
                    break;
                }
            }
            if !self.push.is_empty() {
                return true;
            }
        }
    }
}

pub trait Model {
    fn kernel(&mut self) -> &mut Kernel;
    fn update(&mut self, channel: ChannelId);
}

pub struct Shared<M> {
    model: RefCell<M>,
    wait: Cell<Option<Wait>>,
}

impl<M> Shared<M> {
    pub fn get(&self) -> RefMut<'_, M> {
        self.model.borrow_mut()
    }

    pub fn wait(&self, wait: Wait) -> WaitFuture<'_, M> {
        self.wait.set(Some(wait));
        WaitFuture {
            waiting_on: PhantomData,
            has_suspended_once: false,
        }
    }
}

pub struct WaitFuture<'a, M> {
    waiting_on: PhantomData<&'a Shared<M>>,
    has_suspended_once: bool,
}

impl<M> Future for WaitFuture<'_, M> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.has_suspended_once {
            Poll::Ready(())
        } else {
            self.has_suspended_once = true;
            Poll::Pending
        }
    }
}

type Process = Pin<Box<dyn Future<Output = ()>>>;

pub struct Simulator<M> {
    shared: Rc<Shared<M>>,
    processes: Vec<Option<Process>>,
}

impl<M: Model> Simulator<M> {
    pub fn new(model: M) -> Self {
        Self {
            shared: Rc::new(Shared {
                model: RefCell::new(model),
                wait: Cell::new(None),
            }),
            processes: Vec::new(),
        }
    }

    pub fn shared(&self) -> Rc<Shared<M>> {
        Rc::clone(&self.shared)
    }

    pub fn spawn(&mut self, process: impl Future<Output = ()> + 'static) {
        let thread = self.shared.get().kernel().add_thread();
        debug_assert_eq!(thread.0 as usize, self.processes.len());
        self.processes.push(Some(Box::pin(process)));
    }

    fn run_thread(&mut self, thread: ThreadId) {
        let Some(process) = self.processes[thread.0 as usize].as_mut() else {
            return;
        };
        let mut context = Context::from_waker(Waker::noop());
        match process.as_mut().poll(&mut context) {
            Poll::Ready(()) => {
                self.processes[thread.0 as usize] = None;
            }
            Poll::Pending => {
                let wait = self
                    .shared
                    .wait
                    .take()
                    .expect("a process suspended without a wait");
                self.shared.get().kernel().register(thread, wait);
            }
        }
    }

    fn crunch(&mut self) {
        loop {
            let mut empty = true;
            loop {
                loop {
                    let next = self.shared.get().kernel().next_runnable();
                    let Some(thread) = next else { break };
                    empty = false;
                    self.run_thread(thread);
                }
                if self.shared.get().kernel().push.is_empty() {
                    break;
                }
            }
            let mut model = self.shared.get();
            let updates = model.kernel().take_updates();
            for &channel in updates.iter().rev() {
                model.update(channel);
            }
            let kernel = model.kernel();
            kernel.restore_updates(updates);
            kernel.trigger_delta();
            if !empty {
                kernel.delta_count += 1;
            }
            if kernel.push.is_empty() {
                break;
            }
        }
    }

    pub fn run(&mut self, mut stop: impl FnMut(&M) -> bool) {
        {
            let mut model = self.shared.get();
            let kernel = model.kernel();
            for (i, state) in kernel.threads.iter_mut().enumerate() {
                state.runnable = true;
                kernel.push.push(ThreadId(i as u32));
            }
        }
        loop {
            self.crunch();
            if stop(&self.shared.model.borrow()) {
                return;
            }
            if !self.shared.get().kernel().advance() {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Probe {
        kernel: Kernel,
        trace: Vec<(Time, u32)>,
    }

    impl Model for Probe {
        fn kernel(&mut self) -> &mut Kernel {
            &mut self.kernel
        }

        fn update(&mut self, _: ChannelId) {}
    }

    fn mark(s: &Shared<Probe>, id: u32) {
        let mut p = s.get();
        let now = p.kernel.now();
        p.trace.push((now, id));
    }

    fn trace(sim: &Simulator<Probe>) -> Vec<(Time, u32)> {
        sim.shared().get().trace.clone()
    }

    fn events<const N: usize>(sim: &Simulator<Probe>) -> [EventId; N] {
        let s = sim.shared();
        let mut p = s.get();
        std::array::from_fn(|_| p.kernel.event())
    }

    #[test]
    fn equal_time_timeouts_follow_heap_order_not_fifo() {
        let mut sim = Simulator::new(Probe::default());
        for id in 0..3 {
            let s = sim.shared();
            sim.spawn(async move {
                s.wait(Wait::Time(5)).await;
                mark(&s, id);
            });
        }
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(5, 0), (5, 2), (5, 1)]);
    }

    #[test]
    fn delta_events_trigger_in_reverse_notification_order() {
        let mut sim = Simulator::new(Probe::default());
        let e = events::<2>(&sim);
        let s = sim.shared();
        sim.spawn(async move {
            {
                let mut p = s.get();
                p.kernel.notify(e[0], 0);
                p.kernel.notify(e[1], 0);
            }
        });
        for (id, &event) in e.iter().enumerate() {
            let s = sim.shared();
            sim.spawn(async move {
                s.wait(Wait::Event(event)).await;
                mark(&s, id as u32);
            });
        }
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(0, 1), (0, 0)]);
    }

    #[test]
    fn waiters_wake_first_then_in_reverse() {
        let mut sim = Simulator::new(Probe::default());
        let e = events::<1>(&sim)[0];
        for id in 0..4 {
            let s = sim.shared();
            sim.spawn(async move {
                s.wait(Wait::Event(e)).await;
                mark(&s, id);
            });
        }
        let s = sim.shared();
        sim.spawn(async move {
            s.wait(Wait::Time(1)).await;
            s.get().kernel.notify(e, 0);
        });
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(1, 0), (1, 3), (1, 2), (1, 1)]);
    }

    #[test]
    fn earlier_timed_notification_wins() {
        let mut sim = Simulator::new(Probe::default());
        let e = events::<2>(&sim);
        let s = sim.shared();
        sim.spawn(async move {
            let mut p = s.get();
            p.kernel.notify(e[0], 10);
            p.kernel.notify(e[0], 4);
            p.kernel.notify(e[1], 4);
            p.kernel.notify(e[1], 10);
        });
        for (id, &event) in e.iter().enumerate() {
            let s = sim.shared();
            sim.spawn(async move {
                s.wait(Wait::Event(event)).await;
                mark(&s, id as u32);
            });
        }
        sim.run(|_| false);
        let mut got = trace(&sim);
        got.sort_unstable();
        assert_eq!(got, vec![(4, 0), (4, 1)]);
    }

    #[test]
    fn delta_notification_cancels_a_timed_one() {
        let mut sim = Simulator::new(Probe::default());
        let e = events::<1>(&sim)[0];
        let s = sim.shared();
        sim.spawn(async move {
            let mut p = s.get();
            p.kernel.notify(e, 10);
            p.kernel.notify(e, 0);
        });
        let s = sim.shared();
        sim.spawn(async move {
            loop {
                s.wait(Wait::Event(e)).await;
                mark(&s, 0);
            }
        });
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(0, 0)]);
    }

    #[test]
    fn or_wait_wakes_once_and_leaves_the_other_event() {
        let mut sim = Simulator::new(Probe::default());
        let e = events::<2>(&sim);
        let s = sim.shared();
        sim.spawn(async move {
            let set = s.get().kernel.event_set(&e);
            s.wait(Wait::Any(set)).await;
            mark(&s, 0);
            s.wait(Wait::Time(100)).await;
            mark(&s, 1);
        });
        let s = sim.shared();
        sim.spawn(async move {
            s.wait(Wait::Time(1)).await;
            s.get().kernel.notify(e[1], 0);
            s.wait(Wait::Time(1)).await;
            s.get().kernel.notify(e[0], 0);
        });
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(1, 0), (101, 1)]);
    }

    #[test]
    fn zero_wait_runs_in_the_next_delta_after_current_runnables() {
        let mut sim = Simulator::new(Probe::default());
        let s = sim.shared();
        sim.spawn(async move {
            mark(&s, 0);
            s.wait(Wait::Time(0)).await;
            mark(&s, 2);
        });
        let s = sim.shared();
        sim.spawn(async move {
            mark(&s, 1);
        });
        sim.run(|_| false);
        assert_eq!(trace(&sim), vec![(0, 0), (0, 1), (0, 2)]);
        assert_eq!(sim.shared().get().kernel.delta_count(), 2);
    }
}
