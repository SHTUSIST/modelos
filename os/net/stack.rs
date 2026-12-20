// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-owner adapter over upstream smoltcp 0.12. Owned buffers use the
//! role's existing ObjectMemory-backed allocator, also used by text.
//!
//! The device under it is `crate::nic`; this module owns the sockets and
//! the TCP state, and asks the driver for frames. The serving owner serializes
//! every operation on this global stack.
use crate::{Error, Result};
use alloc::vec::Vec;
use core::{
    mem::MaybeUninit,
    ptr::{addr_of, addr_of_mut},
};
use smoltcp::{
    iface::{Config, Interface, SocketHandle, SocketSet, SocketStorage},
    phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken},
    socket::tcp,
    time::Instant,
    wire::{
        EthernetAddress, EthernetFrame, EthernetProtocol, HardwareAddress, IpCidr, IpProtocol,
        Ipv4Address, Ipv4Packet, TcpPacket,
    },
};
const RX: usize = 16384;
const TX: usize = 32768;
const INVALID: i32 = -22;
/// The device, as the stack calls it.
///
/// The image calls the NIC's Rust functions direct. Any other build has no
/// device: a test supplies the whole device by defining the `mos_nic_*` C
/// names, which is what it can do from outside this module.
#[cfg(all(feature = "kernel", not(test)))]
mod device {
    // Re-exports, not wrappers: a wrapper body is one more place to write the
    // wrong path, and a self-call there is legal Rust with no warning.
    pub use crate::nic::{poll, receive, rx_release, tx_acquire, tx_commit, tx_ready};
}
#[cfg(not(all(feature = "kernel", not(test))))]
mod device {
    extern "C" {
        #[link_name = "mos_nic_poll"]
        pub fn poll();
        #[link_name = "mos_nic_tx_ready"]
        pub fn tx_ready() -> i32;
        #[link_name = "mos_nic_tx_acquire"]
        pub fn tx_acquire(bytes: usize) -> *mut u8;
        #[link_name = "mos_nic_tx_commit"]
        pub fn tx_commit(bytes: usize) -> i32;
        #[link_name = "mos_nic_receive"]
        pub fn receive(length: *mut usize) -> *mut u8;
        #[link_name = "mos_nic_rx_release"]
        pub fn rx_release();
    }
}
struct Nic {
    // The service still listens when its fixed connection storage is full.
    // Defer passive opens instead of letting an absent Socket send a RST.
    blocked_port: Option<u16>,
    // Counters: SYNs deferred, and a deferral not yet described by a snapshot.
    deferred_syns: u64,
    snapshot_due: bool,
}
fn deferred_open(frame: &[u8], port: u16) -> bool {
    let Ok(ethernet) = EthernetFrame::new_checked(frame) else {
        return false;
    };
    if ethernet.ethertype() != EthernetProtocol::Ipv4 {
        return false;
    }
    let Ok(ip) = Ipv4Packet::new_checked(ethernet.payload()) else {
        return false;
    };
    if ip.next_header() != IpProtocol::Tcp {
        return false;
    }
    let Ok(tcp) = TcpPacket::new_checked(ip.payload()) else {
        return false;
    };
    tcp.dst_port() == port && tcp.syn() && !tcp.ack()
}
struct Receive<'a>(&'a [u8]);
impl Drop for Receive<'_> {
    fn drop(&mut self) {
        unsafe { device::rx_release() };
    }
}
struct Transmit;
impl RxToken for Receive<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.0)
    }
}
impl TxToken for Transmit {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        // The sole owner reserves one fixed DMA descriptor until consume ends.
        // smoltcp writes the complete frame directly into that DMA buffer.
        let buffer = unsafe { device::tx_acquire(len) };
        assert!(!buffer.is_null());
        let result = f(unsafe { core::slice::from_raw_parts_mut(buffer, len) });
        assert_eq!(unsafe { device::tx_commit(len) }, 0);
        result
    }
}
impl Device for Nic {
    type RxToken<'a> = Receive<'a>;
    type TxToken<'a> = Transmit;
    fn receive(&mut self, _: Instant) -> Option<(Receive<'_>, Transmit)> {
        if unsafe { device::tx_ready() } <= 0 {
            return None;
        }
        let mut length = 0;
        let buffer = unsafe { device::receive(&mut length) };
        if buffer.is_null() {
            return None;
        }
        let frame = Receive(unsafe { core::slice::from_raw_parts(buffer, length) });
        if self.blocked_port.is_some_and(|port| deferred_open(frame.0, port)) {
            // A full accept queue normally drops SYNs for TCP retransmission.
            // Existing data, ACKs and FINs still progress and release storage.
            self.deferred_syns += 1;
            self.snapshot_due = true;
            None
        } else {
            Some((frame, Transmit))
        }
    }
    fn transmit(&mut self, _: Instant) -> Option<Transmit> {
        if unsafe { device::tx_ready() } > 0 {
            Some(Transmit)
        } else {
            None
        }
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        caps
    }
}
/// What the owner gives the stack: the guest's address and the slot count.
/// A plain Rust struct now that `device` calls it in the same crate.
struct NetConfig {
    pub(crate) mac: [u8; 6],
    pub(crate) ipv4: [u8; 4],
    pub(crate) gateway: [u8; 4],
    pub(crate) prefix_len: u8,
    pub(crate) port: u16,
    // Connection count chosen by the owner; storage comes from the owner too.
    pub(crate) slots: u32,
    pub(crate) random_seed: u64,
}
fn filled<T>(count: usize, make: impl FnMut() -> T) -> Option<Vec<T>> {
    let mut storage = Vec::new();
    storage.try_reserve_exact(count).ok()?;
    storage.resize_with(count, make);
    Some(storage)
}
struct Stack {
    nic: Nic,
    iface: Interface,
    sockets: SocketSet<'static>,
    handles: Vec<Option<SocketHandle>>,
    listener: Option<usize>,
    // 0=listening, 1=owned, 2=closing. Only closed, released slots are rearmed.
    phase: Vec<u8>,
    port: u16,
    now: u64,
    // Deferrals observed by the owner, retained for failure capture.
    full_snapshots: u64,
    // Slots holding no socket at all; the listener's slot is not among them.
    empty: usize,
}
static mut STACK: MaybeUninit<Stack> = MaybeUninit::uninit();
static mut READY: bool = false;
unsafe fn stack() -> &'static mut Stack {
    &mut *addr_of_mut!(STACK).cast::<Stack>()
}
fn instant(ns: u64) -> Instant {
    Instant::from_micros((ns / 1000).min(i64::MAX as u64) as i64)
}
/// Current socket capacity for the growth fixture.
#[cfg(test)]
unsafe fn capacity() -> usize {
    if *addr_of!(READY) {
        stack().handles.len()
    } else {
        0
    }
}
/// Bring the device and the stack up, once, over storage from the one pool.
///
/// Returns the status the boot log reports; a NIC that is absent or a stack
/// that cannot allocate leaves the loop serving nothing rather than faulting,
/// because the CPU-only fixture test has no device.
pub unsafe fn bring_up(slots: u32, now: u64) -> i32 {
    let mut mac = [0u8; 6];
    if let Err(error) = crate::nic::init(&mut mac) {
        // The boot log's reader is a console, so the class becomes the errno
        // it always printed; the NIC itself reports classes now.
        return -(match error {
            Error::State => 16,
            Error::Invalid => 19,
            Error::Capacity => 12,
            Error::Engine => 95,
        });
    }
    let config = NetConfig {
        mac,
        ipv4: [10, 0, 2, 15],
        gateway: [10, 0, 2, 2],
        prefix_len: 24,
        port: 8000,
        slots,
        // A seed only has to differ from another boot's; the clock is one.
        random_seed: now,
    };
    init(&config, now)
}

/// Initialize the sole interface and owned socket tables.
unsafe fn init(c: &NetConfig, now: u64) -> i32 {
    if *addr_of!(READY) {
        return -16;
    }
    if c.prefix_len > 32 || c.port == 0 || c.mac[0] & 1 != 0 || c.slots == 0 {
        return INVALID;
    }
    let slots = c.slots as usize;
    let Some(entries) = filled(slots, || SocketStorage::EMPTY) else {
        return -12;
    };
    let Some(handles) = filled(slots, || None) else {
        return -12;
    };
    let Some(phase) = filled(slots, || 0u8) else {
        return -12;
    };
    let mut nic = Nic {
        blocked_port: None,
        deferred_syns: 0,
        snapshot_due: false,
    };
    let mut config = Config::new(HardwareAddress::Ethernet(EthernetAddress(c.mac)));
    config.random_seed = c.random_seed;
    let mut iface = Interface::new(config, &mut nic, instant(now));
    iface.update_ip_addrs(|ips| {
        ips.push(IpCidr::new(Ipv4Address::from(c.ipv4).into(), c.prefix_len))
            .unwrap();
    });
    if c.gateway != [0; 4] {
        if iface
            .routes_mut()
            .add_default_ipv4_route(Ipv4Address::from(c.gateway))
            .is_err()
        {
            return INVALID;
        }
    }
    let sockets = SocketSet::new(entries);
    addr_of_mut!(STACK).write(MaybeUninit::new(Stack {
        nic,
        iface,
        sockets,
        handles,
        listener: None,
        phase,
        port: c.port,
        now,
        full_snapshots: 0,
        empty: slots,
    }));
    ensure_listener(stack());
    addr_of_mut!(READY).write(true);
    0
}
/// Enlarge the existing stack without resetting its interface or TCP states.
/// Owned RX/TX buffers move with each Socket; unread and unacknowledged bytes
/// retain their original allocations. Only handle-table entries are rebound.
pub unsafe fn grow(slots: usize) -> Result<()> {
    if !*addr_of!(READY) {
        return Ok(());
    }
    let s = stack();
    let old = s.handles.len();
    if slots <= old {
        return Ok(());
    }
    let Some(entries) = filled(slots, || SocketStorage::EMPTY) else {
        return Err(Error::Capacity);
    };
    if s.handles.try_reserve_exact(slots - old).is_err()
        || s.phase.try_reserve_exact(slots - old).is_err()
    {
        return Err(Error::Capacity);
    }
    let mut replacement = SocketSet::new(entries);
    for i in 0..old {
        if let Some(handle) = s.handles[i] {
            let smoltcp::socket::Socket::Tcp(socket) = s.sockets.remove(handle);
            s.handles[i] = Some(replacement.add(socket));
        }
    }
    s.sockets = replacement;
    s.handles.resize(slots, None);
    s.phase.resize(slots, 0);
    s.empty += slots - old;
    ensure_listener(s);
    Ok(())
}
/// Configure only a fresh socket or an idle listener. Resetting the
/// congestion controller on an established socket would lose its window.
pub(crate) fn configure_tcp(socket: &mut tcp::Socket<'_>) {
    let algorithm = if crate::tuning::CONGESTION.get() == 1 {
        tcp::CongestionControl::Reno
    } else {
        tcp::CongestionControl::Cubic
    };
    if socket.congestion_control() != algorithm { socket.set_congestion_control(algorithm); }
    socket.set_nagle_enabled(crate::tuning::NAGLE.get() != 0);
    let delay = crate::tuning::ACK_DELAY.get();
    socket.set_ack_delay((delay != 0).then(|| smoltcp::time::Duration::from_millis(delay as u64)));
}

// Keep only one actual listening TCP state, replenished after each SYN.
// SocketSet has fixed storage but unused entries stay EMPTY; only live
// connections and the one listener take TCP dispatch work.
unsafe fn ensure_listener(s: &mut Stack) {
    if let Some(i) = s.listener {
        if let Some(h) = s.handles[i] {
            if s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Listen {
                s.nic.blocked_port = None;
                return;
            }
        }
    }
    s.listener = None;
    let Some(i) = s.handles.iter().position(Option::is_none) else {
        s.nic.blocked_port = Some(s.port);
        return;
    };
    s.nic.blocked_port = None;
    // Each TCP state owns its buffers, so table growth cannot invalidate them.
    let Some(rx) = filled(RX, || 0u8) else {
        s.nic.blocked_port = Some(s.port);
        return;
    };
    let Some(tx) = filled(TX, || 0u8) else {
        s.nic.blocked_port = Some(s.port);
        return;
    };
    let mut socket = tcp::Socket::new(tcp::SocketBuffer::new(rx), tcp::SocketBuffer::new(tx));
    configure_tcp(&mut socket);
    // The owner bounds header/body reads. An admitted Request may prefill
    // for longer than a network-idle interval; its Step fences own lifetime.
    socket.set_timeout(None);
    socket.listen(s.port).unwrap();
    s.handles[i] = Some(s.sockets.add(socket));
    s.empty -= 1;
    s.phase[i] = 0;
    s.listener = Some(i);
}
pub unsafe fn poll(now: u64) -> Result<()> {
    if !*addr_of!(READY) {
        return Err(Error::Engine);
    }
    let s = stack();
    if now < s.now {
        return Err(Error::Engine);
    }
    s.now = now;
    // The listener may predate a tuning transaction. Refresh before the
    // next SYN, without changing in-progress handshakes or accepted streams.
    if let Some(handle) = s.listener.and_then(|i| s.handles[i]) {
        let listener = s.sockets.get_mut::<tcp::Socket>(handle);
        if listener.is_listening() { configure_tcp(listener); }
    }
    unsafe { device::poll() };
    // Upstream's poll() drains until empty. Use bounded ingress/egress passes
    // so a flood cannot prevent Step progress or HTTP admission in the owner.
    for _ in 0..crate::tuning::INGRESS.load(core::sync::atomic::Ordering::Relaxed) {
        if s.iface
            .poll_ingress_single(instant(now), &mut s.nic, &mut s.sockets)
            == smoltcp::iface::PollIngressSingleResult::None
        {
            break;
        }
        ensure_listener(s);
    }
    if s.nic.snapshot_due {
        s.nic.snapshot_due = false;
        s.full_snapshots += 1;
    }
    // Upstream emits at most one segment per socket per pass. Drain a bounded
    // Step batch before publishing the NIC ring, including multi-MSS SSE.
    for _ in 0..crate::tuning::EGRESS.load(core::sync::atomic::Ordering::Relaxed) {
        if s.iface
            .poll_egress(instant(now), &mut s.nic, &mut s.sockets)
            == smoltcp::iface::PollResult::None
        {
            break;
        }
    }
    for i in 0..s.handles.len() {
        let Some(h) = s.handles[i] else {
            continue;
        };
        if s.phase[i] != 1 && s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Closed {
            s.sockets.remove(h);
            s.handles[i] = None;
            s.empty += 1;
            s.phase[i] = 0;
        }
    }
    ensure_listener(s);
    Ok(())
}
pub unsafe fn accept() -> Option<u32> {
    if !*addr_of!(READY) {
        return None;
    }
    let s = stack();
    for i in 0..s.handles.len() {
        let Some(h) = s.handles[i] else {
            continue;
        };
        let socket = s.sockets.get::<tcp::Socket>(h);
        if s.phase[i] == 0
            && matches!(
                socket.state(),
                tcp::State::Established | tcp::State::CloseWait
            )
        {
            s.phase[i] = 1;
            return Some(i as u32);
        }
    }
    None
}
unsafe fn owned(index: u32) -> Option<&'static mut tcp::Socket<'static>> {
    if !*addr_of!(READY) {
        return None;
    }
    let s = stack();
    let i = index as usize;
    if i >= s.handles.len() {
        return None;
    }
    if s.phase[i] != 1 {
        return None;
    }
    Some(s.sockets.get_mut::<tcp::Socket>(s.handles[i]?))
}
pub unsafe fn read(index: u32, out: &mut [u8]) -> Result<usize> {
    let socket = owned(index).ok_or(Error::Engine)?;
    if out.is_empty() {
        return Ok(0);
    }
    if socket.can_recv() {
        return socket.recv_slice(out).map_err(|_| Error::Engine);
    }
    if socket.may_recv() {
        Err(Error::State)
    } else if matches!(
        socket.state(),
        tcp::State::CloseWait | tcp::State::LastAck | tcp::State::TimeWait
    ) {
        Ok(0)
    } else {
        Err(Error::Engine)
    }
}

pub unsafe fn eof(index: u32) -> bool {
    owned(index).is_none_or(|socket| !socket.can_recv() && !socket.may_recv())
}

pub unsafe fn write(index: u32, bytes: &[u8]) -> Result<usize> {
    let socket = owned(index).ok_or(Error::Engine)?;
    if bytes.is_empty() {
        return Ok(0);
    }
    if !socket.may_send() {
        return Err(Error::Engine);
    }
    if !socket.can_send() {
        return Ok(0);
    }
    socket.send_slice(bytes).map_err(|_| Error::Engine)
}

unsafe fn release(index: u32, reset: bool) -> Result<()> {
    let socket = owned(index).ok_or(Error::Engine)?;
    if reset {
        socket.abort();
    } else {
        socket.close();
    }
    stack().phase[index as usize] = 2;
    Ok(())
}

/// Only the HTTP owner knows which connection is between Requests. Yield
/// one empty, fully acknowledged keep-alive while fewer empty slots remain
/// beside the listener's than passive opens the owner accepts in one pass
/// (4; at most 1/32 of storage, at least 1), so a burst of SYNs finds a
/// listener and storage to rearm into at once instead of waiting for SYN
/// retransmissions.
pub fn reclaim_idle(index: u32) -> Result<bool> {
    unsafe { reclaim(index) }
}

unsafe fn reclaim(index: u32) -> Result<bool> {
    if !*addr_of!(READY) {
        return Err(Error::Engine);
    }
    let s = stack();
    let spare = (s.handles.len() / 32).clamp(1, 4);
    if s.empty >= spare
        || s.handles.iter().enumerate().any(|(i, h)| {
            s.phase[i] == 2
                && h.is_some_and(|h| s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Closed)
        })
    {
        return Ok(false);
    }
    let socket = owned(index).ok_or(Error::Engine)?;
    if socket.recv_queue() != 0 || socket.send_queue() != 0 {
        return Ok(false);
    }
    release(index, true)?;
    Ok(true)
}

/// Take the deferred count, so one observation is answered once.
pub fn take_deferred_syns() -> u64 {
    unsafe {
        if *addr_of!(READY) {
            core::mem::take(&mut stack().nic.deferred_syns)
        } else {
            0
        }
    }
}
pub fn close(index: u32) -> Result<()> {
    unsafe { release(index, false) }
}
pub fn abort(index: u32) -> Result<()> {
    unsafe { release(index, true) }
}

#[cfg(test)]
#[path = "stack_tests.rs"]
pub(crate) mod tests;
