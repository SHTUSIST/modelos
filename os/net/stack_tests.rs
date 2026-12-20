// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the real TCP adapter against an upstream client over a frame link.
extern crate std;
use super::*;
use std::{collections::VecDeque, sync::Mutex, vec, vec::Vec};
use core::sync::atomic::{AtomicUsize, Ordering};
static POLLS: AtomicUsize = AtomicUsize::new(0);
static SERVER_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static CLIENT_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static mut SERVER_TX: [u8; 1536] = [0; 1536];
#[no_mangle]
extern "C" fn mos_nic_poll() {
    POLLS.fetch_add(1, Ordering::Relaxed);
}
#[no_mangle]
unsafe extern "C" fn mos_nic_receive(length: *mut usize) -> *mut u8 {
    let mut frames = SERVER_RX.lock().unwrap();
    let Some(frame) = frames.front_mut() else { return core::ptr::null_mut() };
    length.write(frame.len());
    frame.as_mut_ptr()
}
#[no_mangle]
extern "C" fn mos_nic_tx_ready() -> i32 {
    1
}
#[no_mangle]
extern "C" fn mos_nic_tx_acquire(bytes: usize) -> *mut u8 {
    assert!(bytes <= 1536);
    addr_of_mut!(SERVER_TX).cast::<u8>()
}
#[no_mangle]
unsafe extern "C" fn mos_nic_tx_commit(bytes: usize) -> i32 {
    CLIENT_RX
        .lock()
        .unwrap()
        .push_back(core::slice::from_raw_parts(addr_of!(SERVER_TX).cast::<u8>(), bytes).to_vec());
    0
}
#[no_mangle]
extern "C" fn mos_nic_rx_release() {
    SERVER_RX.lock().unwrap().pop_front().unwrap().fill(0);
}
struct ClientNic;
struct ClientRx(Vec<u8>);
struct ClientTx;
impl RxToken for ClientRx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}
impl TxToken for ClientTx {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut frame = vec![0; len];
        let result = f(&mut frame);
        SERVER_RX.lock().unwrap().push_back(frame);
        result
    }
}
impl Device for ClientNic {
    type RxToken<'a> = ClientRx;
    type TxToken<'a> = ClientTx;
    fn receive(&mut self, _: Instant) -> Option<(ClientRx, ClientTx)> {
        CLIENT_RX
            .lock()
            .unwrap()
            .pop_front()
            .map(|frame| (ClientRx(frame), ClientTx))
    }
    fn transmit(&mut self, _: Instant) -> Option<ClientTx> {
        Some(ClientTx)
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps
    }
}
fn pump(iface: &mut Interface, nic: &mut ClientNic, sockets: &mut SocketSet<'_>, now: &mut u64) {
    *now += 1_000_000;
    iface.poll(instant(*now), nic, sockets);
    assert_eq!(unsafe { poll(*now) }, Ok(()));
}
static SERIAL: Mutex<()> = Mutex::new(());
/// The stack is one per process, so a test that drives the NIC holds this for
/// its whole run; it starts from a stack of `slots` with no socket in use.
pub(crate) fn exclusive(slots: usize) -> std::sync::MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        if *addr_of!(READY) {
            core::ptr::drop_in_place(stack());
            *addr_of_mut!(READY) = false;
        }
    }
    SERVER_RX.lock().unwrap().clear();
    CLIENT_RX.lock().unwrap().clear();
    let config = NetConfig {
        mac: [2, 0, 0, 0, 0, 15],
        ipv4: [10, 0, 2, 15],
        gateway: [0; 4],
        prefix_len: 24,
        port: 8000,
        slots: slots as u32,
        random_seed: 1,
    };
    assert_eq!(unsafe { init(&config, 0) }, 0);
    guard
}

fn client_interface(nic: &mut ClientNic) -> Interface {
    let config = Config::new(EthernetAddress([2, 0, 0, 0, 0, 2]).into());
    let mut iface = Interface::new(config, nic, instant(0));
    iface.update_ip_addrs(|ips| ips.push(IpCidr::new(Ipv4Address::new(10, 0, 2, 2).into(), 24)).unwrap());
    iface
}
/// A client over the frame link, for serving tests: it
/// holds the stack, connects sockets to it and moves bytes both ways.
pub(crate) struct Peer {
    _stack: std::sync::MutexGuard<'static, ()>,
    nic: ClientNic,
    iface: Interface,
    sockets: SocketSet<'static>,
    handles: Vec<SocketHandle>,
    received: Vec<Vec<u8>>,
    pub(crate) now: u64,
}
impl Peer {
    pub(crate) fn new(slots: usize) -> Self {
        let _stack = exclusive(slots);
        let mut nic = ClientNic;
        let iface = client_interface(&mut nic);
        Self {
            _stack,
            nic,
            iface,
            sockets: SocketSet::new(Vec::new()),
            handles: Vec::new(),
            received: Vec::new(),
            now: 0,
        }
    }
    pub(crate) fn polls(&self) -> usize {
        POLLS.load(Ordering::Relaxed)
    }
    /// Move frames both ways until both sides are idle, and collect what each
    /// client has received.
    pub(crate) fn pump(&mut self) {
        for _ in 0..8 {
            self.now += 1_000_000;
            self.iface
                .poll(instant(self.now), &mut self.nic, &mut self.sockets);
            assert_eq!(unsafe { poll(self.now) }, Ok(()));
        }
        for (client, handle) in self.handles.iter().enumerate() {
            let socket = self.sockets.get_mut::<tcp::Socket>(*handle);
            while socket.can_recv() {
                let mut chunk = [0u8; 4096];
                let n = socket.recv_slice(&mut chunk).unwrap();
                self.received[client].extend_from_slice(&chunk[..n]);
            }
        }
    }
    /// A new client connected and established, not yet accepted by the server.
    pub(crate) fn dial(&mut self) -> usize {
        let mut socket = tcp::Socket::new(
            tcp::SocketBuffer::new(vec![0; 65536]),
            tcp::SocketBuffer::new(vec![0; 65536]),
        );
        let remote = (Ipv4Address::new(10, 0, 2, 15), 8000);
        socket.connect(self.iface.context(), remote, 10000 + self.handles.len() as u16).unwrap();
        let handle = self.sockets.add(socket);
        self.handles.push(handle);
        self.received.push(Vec::new());
        self.pump();
        assert_eq!(self.sockets.get::<tcp::Socket>(handle).state(), tcp::State::Established);
        self.handles.len() - 1
    }
    /// A dialed client the server has accepted, with its server-side index.
    pub(crate) fn connect(&mut self) -> (usize, u32) {
        let client = self.dial();
        (client, unsafe { accept() }.expect("the server accepts"))
    }
    pub(crate) fn tcp_options(&self, index: u32) -> (bool, Option<u64>, tcp::CongestionControl) {
        let socket = unsafe { owned(index) }.unwrap();
        (socket.nagle_enabled(), socket.ack_delay().map(|d| d.total_millis()), socket.congestion_control())
    }
    pub(crate) fn send(&mut self, client: usize, bytes: &[u8]) {
        let socket = self.sockets.get_mut::<tcp::Socket>(self.handles[client]);
        assert_eq!(socket.send_slice(bytes), Ok(bytes.len()));
        self.pump();
    }
    /// Fill the connection's send buffer with filler, leaving `room` bytes of
    /// it free once the client has taken what was queued before. The filler
    /// is the next thing the client receives; its length is returned.
    pub(crate) fn fill(&mut self, index: u32, room: usize) -> usize {
        self.pump();
        let filler = vec![b'x'; TX - room];
        assert_eq!(unsafe { write(index, &filler) }, Ok(filler.len()));
        filler.len()
    }
    /// Everything the client has received since it last asked.
    pub(crate) fn received(&mut self, client: usize) -> Vec<u8> {
        self.pump();
        core::mem::take(&mut self.received[client])
    }
    /// The client resets its connection.
    pub(crate) fn abort(&mut self, client: usize) {
        self.sockets.get_mut::<tcp::Socket>(self.handles[client]).abort();
        self.pump();
    }
}

// The owner chooses the count at run time; any count behaves the same.
const SLOTS: usize = 5;
#[test]
fn full_listener_defers_syn_without_resetting_existing_connections() {
    let mut now = 0;
    let _stack = exclusive(SLOTS);
    let mut nic = ClientNic;
    let mut iface = client_interface(&mut nic);
    let mut sockets = SocketSet::new(Vec::new());
    let mut handles = Vec::new();
    let mut accepted = Vec::new();
    let connect = |sockets: &mut SocketSet<'_>, iface: &mut Interface, i: usize| {
        let rx = vec![0; RX];
        let tx = vec![0; TX];
        let mut socket = tcp::Socket::new(tcp::SocketBuffer::new(rx), tcp::SocketBuffer::new(tx));
        socket.connect(iface.context(), (Ipv4Address::new(10, 0, 2, 15), 8000), 10000 + i as u16).unwrap();
        sockets.add(socket)
    };
    for i in 0..SLOTS {
        let h = connect(&mut sockets, &mut iface, i);
        handles.push(h);
        for _ in 0..100 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
            if sockets.get::<tcp::Socket>(h).state() == tcp::State::Established {
                break;
            }
        }
        assert_eq!(sockets.get::<tcp::Socket>(h).state(), tcp::State::Established);
        for _ in 0..3 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        accepted.push(unsafe { accept() }.unwrap());
    }
    let mut bytes = [0; 16];
    let mut read = |index: u32| {
        assert_eq!(unsafe { read(index, &mut bytes) }, Ok(5));
        assert_eq!(&bytes[..5], b"hello");
    };
    for &h in &handles {
        sockets
            .get_mut::<tcp::Socket>(h)
            .send_slice(b"hello")
            .unwrap();
    }
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    for &a in &accepted {
        assert_eq!(
            reclaim_idle(a),
            Ok(false),
            "unread Request bytes must never be evicted"
        );
    }
    let late = connect(&mut sockets, &mut iface, SLOTS);
    handles.push(late);
    for _ in 0..20 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(late).state(),
        tcp::State::SynSent,
        "full service defers the SYN, never a closed-port RST"
    );
    assert_eq!(unsafe { accept() }, None);
    read(accepted[0]);
    assert_eq!(unsafe { write(accepted[0], b"later") }, Ok(5));
    assert_eq!(
        reclaim_idle(accepted[0]),
        Ok(false),
        "unacknowledged response bytes must never be evicted"
    );
    // The client acknowledges after its delayed-ACK interval.
    for _ in 0..30 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(
        reclaim_idle(accepted[0]),
        Ok(true),
        "a drained keep-alive yields while no slot is empty"
    );
    read(accepted[1]);
    assert_eq!(
        reclaim_idle(accepted[1]),
        Ok(false),
        "one eviction pending at a time"
    );
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    now += 2_000_000_000;
    for _ in 0..100 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
        if sockets.get::<tcp::Socket>(late).state() == tcp::State::Established {
            break;
        }
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(late).state(),
        tcp::State::Established,
        "retransmitted SYN must use released storage"
    );
    for _ in 0..3 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(unsafe { accept() }, Some(accepted[0]));
    // Full again: drained keep-alives yield until the listener and one empty
    // slot are ready, then every other keep-alive stays.
    assert_eq!(reclaim_idle(accepted[1]), Ok(true));
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[2]);
    assert_eq!(reclaim_idle(accepted[2]), Ok(true));
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[3]);
    assert_eq!(
        reclaim_idle(accepted[3]),
        Ok(false),
        "a listener and an empty slot are ready"
    );
    let next = connect(&mut sockets, &mut iface, SLOTS + 1);
    handles.push(next);
    for _ in 0..10 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
        if sockets.get::<tcp::Socket>(next).state() == tcp::State::Established {
            break;
        }
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(next).state(),
        tcp::State::Established,
        "the next passive open is accepted at once"
    );
    for _ in 0..3 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert!(unsafe { accept() }.is_some());
    assert_eq!(sockets.get::<tcp::Socket>(handles[4]).state(), tcp::State::Established);
    assert_eq!(sockets.get::<tcp::Socket>(handles[3]).state(), tcp::State::Established);
    // Socket 4 still has its original unread hello. Queue a response before
    // growing, then use both original endpoints afterwards.
    assert_eq!(unsafe { write(accepted[4], b"queued") }, Ok(6));
    assert_eq!(unsafe { grow(17) }, Ok(()));
    assert_eq!(unsafe { capacity() }, 17);
    read(accepted[4]);
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    let mut received = [0u8; 16];
    assert_eq!(
        sockets
            .get_mut::<tcp::Socket>(handles[4])
            .recv_slice(&mut received),
        Ok(6)
    );
    assert_eq!(&received[..6], b"queued");
    sockets
        .get_mut::<tcp::Socket>(handles[4])
        .send_slice(b"hello")
        .unwrap();
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[4]);
    assert_eq!(unsafe { grow(7) }, Ok(()));
    assert_eq!(
        unsafe { capacity() },
        17,
        "growth never shrinks a live table"
    );
    for i in SLOTS + 2..SLOTS + 14 {
        let h = connect(&mut sockets, &mut iface, i);
        for _ in 0..20 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
            if sockets.get::<tcp::Socket>(h).state() == tcp::State::Established {
                break;
            }
        }
        assert_eq!(sockets.get::<tcp::Socket>(h).state(), tcp::State::Established);
        for _ in 0..3 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert!(
            unsafe { accept() }.is_some(),
            "expanded storage accepts new sockets beyond the old count"
        );
    }
    assert_eq!(sockets.get::<tcp::Socket>(handles[4]).state(), tcp::State::Established);

    // Release the original fixture's live connections, then send many more
    // short HTTP sessions through the real server/transport/stack path. A
    // write EOF marks the HTTP connection but does not release TCP ownership
    // until the serving owner returns that exact idle slot.
    for i in 0..unsafe { capacity() } {
        let _ = abort(i as u32);
    }
    for _ in 0..50 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    for sequence in 0..17 + 96 {
        if sequence == 17 {
            // The former production caller stopped after marking EOF.
            // Every HTTP response completed, yet all sockets remain owned
            // CloseWait entries and another connect cannot get a listener.
            let s = unsafe { stack() };
            assert!(s.listener.is_none());
            assert_eq!(
                s.handles
                    .iter()
                    .enumerate()
                    .filter(|(i, h)| s.phase[*i] == 1
                        && h.is_some_and(
                            |h| s.sockets.get::<tcp::Socket>(h).state() == tcp::State::CloseWait
                        ))
                    .count(),
                17
            );
            let late = connect(&mut sockets, &mut iface, 500);
            for _ in 0..20 {
                pump(&mut iface, &mut nic, &mut sockets, &mut now);
            }
            assert_eq!(
                sockets.get::<tcp::Socket>(late).state(),
                tcp::State::SynSent
            );
            sockets.get_mut::<tcp::Socket>(late).abort();
            for i in 0..17 {
                assert_eq!(abort(i), Ok(()));
            }
            for _ in 0..50 {
                pump(&mut iface, &mut nic, &mut sockets, &mut now);
            }
        }
        let h = connect(&mut sockets, &mut iface, 100 + sequence);
        for _ in 0..20 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert_eq!(sockets.get::<tcp::Socket>(h).state(), tcp::State::Established);
        let index = unsafe { accept() }.unwrap();
        sockets
            .get_mut::<tcp::Socket>(h)
            .send_slice(b"GET /server_info HTTP/1.1

")
            .unwrap();
        for _ in 0..10 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        let mut request = [0u8; 64];
        assert!(unsafe { super::read(index, &mut request) }.unwrap() > 0);
        assert!(unsafe { write(index, b"HTTP/1.1 200 OK

") }.unwrap() > 0);
        for _ in 0..30 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        let mut bytes = [0u8; 1024];
        assert!(
            sockets
                .get_mut::<tcp::Socket>(h)
                .recv_slice(&mut bytes)
                .unwrap()
                > 0
        );
        sockets.get_mut::<tcp::Socket>(h).close();
        for _ in 0..10 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert_eq!(unsafe { super::read(index, &mut request) }, Ok(0));
        if sequence < 17 {
            continue;
        }
        assert_eq!(close(index), Ok(()));
        for _ in 0..30 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
    }
}
