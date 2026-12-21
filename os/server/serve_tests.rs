//! Serving: connection storage and framing over the NIC's sockets.
extern crate std;
use super::*;
use crate::engine::Handle;
use crate::net::stack::tests::Peer;
use crate::server::stage::{Connection, Phase};
const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";

#[test]
fn waiting_for_output_does_not_poll_tcp_again_after_serving() {
    let mut p = Peer::new(4);
    let (_, index) = p.connect();
    assert_eq!(index, 0);
    let mut connections = [Connection::EMPTY];
    let c = &mut connections[0];
    c.used = true;
    c.phase = Phase::Stream;
    c.head_sent = true;
    c.live = 1;
    let mut output = std::vec![0; 1024];
    for _ in 0..8 {
        // The serving pass has already progressed TCP before polling the Step.
        unsafe { stack::poll(p.now) }.unwrap();
        let polls = p.polls();
        assert_eq!(drain(
            p.now, &mut connections, &[], &mut output,
            |_, _| panic!("no terminal output"),
            |_, _, _, _, _| panic!("no token"),
            |_| panic!("live decoder"),
        ), Ok(0));
        assert_eq!(p.polls(), polls);
        assert_eq!(connections[0].live, 1);
    }
    // Initial headers remain an immediate write and flush before GPU output.
    connections[0].head_sent = false;
    let polls = p.polls();
    assert_eq!(drain(
        p.now, &mut connections, &[], &mut output,
        |_, _| panic!("no terminal output"),
        |_, _, _, _, _| panic!("no token"),
        |_| panic!("live decoder"),
    ), Ok(SSE_HEAD.len()));
    assert_eq!(p.polls(), polls + 1);
}

#[test]
fn idle_reads_keep_buffers_and_a_reset_does_not_delay_another_connection() {
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut connections = [Connection::EMPTY; 2];
    connections[0] = Connection { used: true, unsent: Vec::with_capacity(512), ..Connection::EMPTY };
    assert_eq!(read(&mut connections, 1), Ok(0));
    assert_eq!(connections[0].input.len(), 1024);
    let buffer = (connections[0].input.as_ptr(), connections[0].unsent.as_ptr());
    for now in 2..10 {
        assert_eq!(read(&mut connections, now), Ok(0));
        assert_eq!(connections[0].input.len(), 1024);
        assert_eq!(connections[0].input.as_ptr(), buffer.0);
        assert_eq!((connections[0].have, connections[0].read_eof), (0, false));
    }

    p.send(client, b"GET /server_info HTTP/1.1\r\n");
    assert_eq!(read(&mut connections, 10), Ok(0));
    let have = connections[0].have;
    assert!(have > 0);
    assert_eq!(read(&mut connections, 11), Ok(0));
    assert_eq!((connections[0].have, connections[0].input.as_ptr()), (have, buffer.0));
    p.send(client, b"\r\nGET /server_info HTTP/1.1\r\n\r\n");
    assert_eq!(read(&mut connections, 12), Ok(1));
    let mut out = [0u8; 512];
    assert_eq!(reply(&mut connections, &mut out), Ok(1));
    assert!(p.received(client).ends_with(b"\r\n\r\n{\"internal_states\":[]}"));
    assert_eq!((connections[0].phase, connections[0].input.as_ptr(), connections[0].input.capacity()), (Phase::Head, buffer.0, 1024));
    assert_eq!(read(&mut connections, 13), Ok(1));
    assert_eq!(reply(&mut connections, &mut out), Ok(1));
    assert_eq!((connections[0].unsent.as_ptr(), connections[0].unsent.capacity()), (buffer.1, 512));
    p.received(client);
    let mut handoff = crate::engine::boot::Handoff::Idle;
    for (request, expected) in [("POST /modelos/control/gpu-handoff", "queued"), ("GET /readyz", "503"), ("GET /modelos/control/gpu-handoff", "queued")] {
        p.send(client, std::format!("{request} HTTP/1.1\r\n\r\n").as_bytes());
        for _ in 0..8 { if read(&mut connections, 14).unwrap() != 0 { break; } p.pump(); }
        assert_eq!(reply_with_handoff(&mut connections, &mut out, Some(&mut handoff)), Ok(1), "{request}");
        assert!(std::str::from_utf8(&p.received(client)).unwrap().contains(expected));
    }
    p.abort(client);
    let (healthy, index) = p.connect();
    connections[index as usize].used = true;
    p.send(healthy, b"GET /server_info HTTP/1.1\r\n\r\n");
    assert_eq!(read(&mut connections, 13), Ok(2));
    assert_eq!(connections[index as usize].phase, Phase::Body);
    assert_eq!(retire_connections(
        &mut connections,
        |index, lost| if lost { crate::net::abort(index) } else { crate::net::close(index) },
        crate::net::reclaim_idle,
    ), 1);
    assert_eq!((connections[0].used, connections[0].input.capacity()), (false, 0));
    reply(&mut connections, &mut out).unwrap(); p.received(healthy);
    drop(p); for (path, header, status) in [("/healthz", "Connection: close\r\n", "200"), ("/v1/models/%+1", "", "400")] {
        let mut p = Peer::new(4); let (client, _) = p.connect(); let mut connections = [Connection { used: true, ..Connection::EMPTY }];
        p.send(client, std::format!("GET {path} HTTP/1.1\r\n{header}\r\nGET /healthz HTTP/1.1\r\n\r\n").as_bytes());
        for _ in 0..8 { read(&mut connections, 14).unwrap(); reply(&mut connections, &mut out).unwrap(); if connections[0].read_eof { break; } } let wire = std::string::String::from_utf8(p.received(client)).unwrap();
        assert!(wire.starts_with(&std::format!("HTTP/1.1 {status}")) && wire.contains("Connection: close\r\n") && wire.matches("HTTP/1.1").count() == 1, "{wire}");
        assert!(connections[0].read_eof && connections[0].have == 0); assert_eq!(retire_connections(&mut connections, |index, _| crate::net::close(index), crate::net::reclaim_idle), 1); }
}

#[test]
fn cumulative_decoder_frames_grow_the_same_buffer_and_release_after_terminal_flush() {
    use core::cell::Cell;
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut connections = [Connection::EMPTY];
    let c = &mut connections[0];
    c.used = true;
    c.phase = Phase::Stream;
    c.session = 7;
    c.instance = 9;
    c.text_id = 101;
    c.count = 1;
    c.live = 1;
    let event = Event { handle: Handle { slot: 0 }, token: 42, ..token(7, 101, 1, 1) };
    let finish = std::format!(
        "data: {{\"text\":\"{}\",\"finish\":true}}\n\n",
        "x".repeat(12000)
    );
    let fed = Cell::new(0);
    let released = Cell::new(0);
    let dropped = Cell::new(0);
    let mut output = std::vec![0u8; 2048];
    drain(
        p.now,
        &mut connections,
        &[Some(event)],
        &mut output,
        |instance, observed| {
            assert_eq!((instance, observed.handle), (9, event.handle));
            released.set(released.get() + 1);
            Ok(())
        },
        |id, op, sequence, value, out| {
            assert_eq!((id, sequence), (101, 1));
            let payload = match op {
                16 => {
                    assert_eq!(value, 42);
                    fed.set(fed.get() + 1);
                    finish.as_bytes()
                }
                18 => finish.as_bytes(),
                _ => panic!("unexpected decoder operation"),
            };
            if payload.len() <= out.len() {
                out[..payload.len()].copy_from_slice(payload);
            }
            Ok(Some(if payload.len() > out.len() { out.len() * 2 + 1 } else { payload.len() }))
        },
        |id| {
            assert_eq!(id, 101);
            assert_eq!(released.get(), 1);
            dropped.set(dropped.get() + 1);
        },
    )
    .unwrap();
    assert!(output.len() > 2048);
    assert_eq!((fed.get(), released.get(), dropped.get()), (1, 1, 1));
    let written = p.received(client);
    assert!(written
        .windows(finish.len())
        .any(|bytes| bytes == finish.as_bytes()));
    assert!(written.ends_with(b"0\r\n\r\n"));
    assert_eq!(connections[0].phase, Phase::Head);
}

#[test]
fn control_plane_reply_survives_a_full_send_buffer_and_short_writes_without_a_model() {
    let mut p = Peer::new(4);
    let (client, index) = p.connect();
    let mut c = [Connection::EMPTY];
    c[0].used = true;
    c[0].phase = Phase::Body;
    // Hardware observations are missing on a host; short writes retain them.
    c[0].route = crate::server::http::Route::Stats;
    let mut out = std::vec![0u8; 256];
    let mut filler = p.fill(index, 0);
    assert_eq!(reply(&mut c, &mut out), Ok(0));
    assert!(!c[0].unsent.is_empty(), "the reply waits on its connection");
    filler += p.fill(index, 3);
    for _ in 0..100 {
        reply(&mut c, &mut out).unwrap();
        if c[0].phase == Phase::Head {
            break;
        }
        p.pump();
    }
    let body = b"{\"cpu_cycles\":null,\"cpu_cycle_mask\":null,\"threads\":null,\"interrupts\":null}";
    let mut expected = [0u8; 256];
    let n = crate::server::http::response_head(crate::server::http::OK, Some(body.len()), "application/json", false, None, false, &mut expected)
        .unwrap();
    expected[n..n + body.len()].copy_from_slice(body);
    assert_eq!(p.received(client)[filler..], expected[..n + body.len()]);
    assert!(c[0].served);
    assert_eq!(c[0].phase, Phase::Head);
    assert_eq!(reply(&mut c, &mut out), Ok(0));
    assert!(p.received(client).is_empty());
}
#[test]
fn fragmented_body_admits_without_consuming_the_pipelined_request() {
    use crate::server::body::{MAGIC, VERSION};
    let body: std::vec::Vec<u8> = [MAGIC, VERSION, 32, 1, 7, 1, 3, 0, 1.0f32.to_bits(), 0, 0, 42]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let head = b"POST /generate HTTP/1.1\r\nContent-Length: 48\r\n\r\n";
    let next = b"GET /modelos_stats HTTP/1.1\r\n\r\n";
    let mut p = Peer::new(4);
    let client = p.dial();
    p.send(client, head);
    let mut connections = [Connection::EMPTY; 1];
    accept(&mut connections, 41);
    read(&mut connections, 2).unwrap();
    assert_eq!(connections[0].length, head.len());
    assert!(body_range(&connections[0]).is_none());
    p.send(client, &body[..12]);
    read(&mut connections, 3).unwrap();
    assert!(body_range(&connections[0]).is_none());
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    let mut words = [0u32; 128];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            3,
            &mut connections[0],
            &mut words,
        ),
        Err(Error::State)
    );
    assert_eq!(instance.accounting().live, 0);
    p.send(client, &body[12..]);
    p.send(client, next);
    read(&mut connections, 4).unwrap();
    let end = head.len() + body.len();
    assert_eq!(body_range(&connections[0]), Some(head.len()..end));
    assert_ne!(
        connections[0].have, connections[0].body,
        "header and pipelined bytes are not body bytes"
    );
    assert_eq!(
        admit_body(
            (19, &mut instance),
            4,
            &mut connections[0],
            &mut words,
        ),
        Ok((1, 0))
    );
    assert_eq!(connections[0].phase, Phase::Stream);
    assert_eq!(instance.accounting().live, 1);
    let mut left = [0u8; 64];
    assert_eq!(unsafe { stack::read(0, &mut left) }, Ok(next.len()));
    assert_eq!(&left[..next.len()], next);
}

#[test]
fn terminal_request_releases_only_after_flush_and_retries_the_same_handle() {
    let event = Event { handle: Handle { slot: 4 }, token: 3, ..token(7, 9, 128, 128) };
    let mut connections = [Connection::EMPTY];
    connections[0].used = true;
    connections[0].phase = Phase::Stream;
    connections[0].instance = 2;
    connections[0].session = 7;
    connections[0].live = 1;
    connections[0].count = 1;
    connections[0].length = 3;
    connections[0].input = b"oldGET /server_info HTTP/1.1\r\n\r\n".to_vec();
    connections[0].have = connections[0].input.len();
    connections[0].unsent = Vec::with_capacity(256);
    let buffers = (connections[0].input.as_ptr(), connections[0].unsent.as_ptr());
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut output = std::vec![0u8; 1024];
    let mut attempts = 0;
    // A stack that cannot advance to the pass's instant cannot send.
    assert_eq!(
        drain(
            0, &mut connections, &[Some(event)], &mut output,
            |_, _| {
                attempts += 1;
                Ok(())
            },
            |_, _, _, _, _| Ok(None),
            |_| {},
        ),
        Err(Error::Engine)
    );
    assert_eq!((attempts, connections[0].live), (0, 1));
    assert_eq!(connections[0].terminal_rows[0].unwrap().handle, event.handle);
    assert_eq!(
        drain(
            p.now, &mut connections, &[], &mut output,
            |id, e| {
                assert_eq!(id, 2);
                assert_eq!(e.handle, event.handle);
                attempts += 1;
                Err(Error::State)
            },
            |_, _, _, _, _| Ok(None),
            |_| {},
        ),
        Err(Error::State)
    );
    assert_eq!(connections[0].live, 1);
    assert!(connections[0].released < connections[0].ended);
    drain(
        p.now, &mut connections, &[], &mut output,
        |id, e| {
            assert_eq!((id, e.session, e.handle), (2, 7, event.handle));
            attempts += 1;
            Ok(())
        },
        |_, _, _, _, _| Ok(None),
        |_| {},
    )
    .unwrap();
    assert_eq!(attempts, 2);
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].released, connections[0].ended);
    assert_eq!((connections[0].input.as_ptr(), connections[0].unsent.as_ptr()), buffers);
    assert_eq!((connections[0].have, connections[0].send_at), (b"GET /server_info HTTP/1.1\r\n\r\n".len(), 0));
    assert_eq!(read(&mut connections, p.now), Ok(1));
    assert_eq!(connections[0].route, http::Route::ServerInfo);
    assert!(!p.received(client).is_empty(), "the frame left once");
    drain(
        p.now, &mut connections, &[], &mut output,
        |_, _| panic!("terminal released twice"),
        |_, _, _, _, _| Ok(None),
        |_| {},
    )
    .unwrap();
    assert!(p.received(client).is_empty());
}

#[test]
fn one_http_batch_routes_sixteen_decoders_and_finishes_after_every_row_ack() {
    use std::cell::RefCell;
    let mut c = Connection::EMPTY;
    c.used = true;
    c.phase = Phase::Stream;
    c.session = 77;
    c.instance = 19;
    c.count = 16;
    c.live = 16;
    c.admitted_rows = 16;
    c.text_id = 101;
    let mut connections = [c];
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut written = std::vec::Vec::new();
    let mut output = std::vec![0u8; 4096];
    let seen = RefCell::new([0u32; 16]);
    let finished = RefCell::new([false; 16]);
    let released = RefCell::new(std::vec::Vec::new());
    let dropped = RefCell::new(std::vec::Vec::new());
    let decode =
        |id: u32, op: u32, sequence: u32, value: u32, out: &mut [u8]| -> Result<Option<usize>> {
            let at = (id - 101) as usize;
            assert!(at < 16);
            assert_eq!(op, 16);
            seen.borrow_mut()[at] += 1;
            assert!(seen.borrow()[at] <= 128);
            assert_eq!(value, at as u32);
            if at == 0 || sequence == 128 {
                assert!(!finished.borrow()[at]);
                finished.borrow_mut()[at] = true;
            }
            out[..10].copy_from_slice(b"data: {}\n\n");
            Ok(Some(10))
        };
    let drop_row = |id| {
        assert!(released.borrow().contains(&id));
        assert!(!dropped.borrow().contains(&id));
        dropped.borrow_mut().push(id);
    };
    let mut duplicate = None;
    for step in 0..128 {
        let mut events = std::vec::Vec::new();
        for row in (0..16).rev() {
            if row == 0 && step != 0 {
                continue;
            }
            let event = Event { handle: Handle { slot: row }, token: row,
                terminal: row == 0 || step == 127, ..token(77, 101 + row, step + 1, 128) };
            if row == 0 {
                duplicate = Some(event);
            }
            events.push(Some(event));
        }
        if step > 0 {
            events.push(duplicate);
        }
        // The last pass's stack cannot advance, so its frames stay queued.
        let result = drain(
            if step == 127 { 0 } else { p.now },
            &mut connections,
            &events,
            &mut output,
            |instance, e| {
                assert_eq!(instance, 19);
                released.borrow_mut().push(e.request);
                Ok(())
            },
            decode,
            drop_row,
        );
        if step == 127 {
            assert_eq!(result, Err(Error::Engine));
        } else {
            result.unwrap();
        }
        written.extend(p.received(client));
        if step == 0 {
            assert_eq!(connections[0].phase, Phase::Stream);
            assert_eq!(connections[0].live, 15);
            assert!(!written.windows(6).any(|w| w == b"[DONE]"));
        }
    }
    assert_eq!(seen.borrow()[0], 1);
    assert!(seen.borrow()[1..].iter().all(|n| *n == 128));
    assert!(finished.borrow().iter().all(|v| *v));
    assert_eq!(released.borrow().len(), 1);
    assert_eq!(connections[0].ended, 16);
    assert_eq!(connections[0].live, 15);
    assert_eq!(
        drain(
            p.now,
            &mut connections,
            &[],
            &mut output,
            |_, e| {
                if e.request == 108 {
                    return Err(Error::State);
                }
                released.borrow_mut().push(e.request);
                Ok(())
            },
            decode,
            drop_row
        ),
        Err(Error::State)
    );
    assert!(connections[0].released < connections[0].ended);
    drain(
        p.now,
        &mut connections,
        &[],
        &mut output,
        |_, e| {
            assert!(!released.borrow().contains(&e.request));
            released.borrow_mut().push(e.request);
            Ok(())
        },
        decode,
        drop_row,
    )
    .unwrap();
    assert_eq!(released.borrow().len(), 16);
    assert_eq!(dropped.borrow().len(), 16);
    assert!(p.received(client).is_empty(), "the releases wrote nothing");
    assert_eq!(connections[0].phase, Phase::Head);
    assert_eq!(connections[0].text_id, 0);
    assert_eq!(connections[0].released, connections[0].ended);
    assert_eq!(
        written
            .windows(SSE_HEAD.len())
            .filter(|w| *w == SSE_HEAD)
            .count(),
        1
    );
    assert_eq!(written.windows(6).filter(|w| *w == b"[DONE]").count(), 1);
    assert!(written.ends_with(b"0\r\n\r\n"));
}

#[test]
fn partial_batch_retries_only_its_unadmitted_suffix_while_streaming() {
    use crate::engine::Admission;
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
    let mut occupied = std::vec::Vec::new();
    for request in 1..=7 {
        occupied.push(
            instance
                .admit(
                    Admission { session: 1, sharing_scope: 0, request, output: 1, first_deadline: 100, token_interval: 1, sampling: Default::default() },
                    &[1],
                )
                .unwrap(),
        );
    }
    let wire = [
        body::MAGIC,
        body::VERSION,
        64,
        2,
        101, 1, 3, 0, 0x3f80_0000, 0, 0, 42,
        102, 1, 4, 0, 0x3f80_0000, 0, 0, 43,
    ];
    let mut input = std::vec![0u8; 512];
    input[0] = b'H';
    for (at, w) in wire.iter().enumerate() {
        input[1 + 4 * at..5 + 4 * at].copy_from_slice(&w.to_le_bytes());
    }
    let original = input.clone();
    let mut c = Connection::EMPTY;
    c.input = input;
    c.used = true;
    c.phase = Phase::Body;
    c.session = 41;
    c.length = 1;
    c.body = wire.len() * 4;
    c.have = 1 + c.body;
    let mut words = [0u32; 128];
    assert_eq!(
        admit_body(
            (19, &mut instance),
            10,
            &mut c,
            &mut words,
        ),
        Ok((1, 1))
    );
    assert_eq!(c.admitted_rows, 1);
    assert_eq!(c.count, 2);
    assert_eq!(c.live, 1);
    assert_eq!(c.phase, Phase::Stream);
    assert_eq!(c.input, original, "binary admission retains the original bytes");
    assert_eq!(body_range(&c), Some(49..81));
    assert_eq!(c.pending_state_tokens(), Some(5));
    instance.cancel(1, occupied[0]).unwrap();
    let mut events = [None; 16];
    instance.poll_step(&mut events, 0).unwrap();
    instance.acknowledge(1, occupied[0], 0).unwrap();
    words.fill(0xdeadbeef);
    assert_eq!(
        admit_body(
            (19, &mut instance),
            11,
            &mut c,
            &mut words[..8],
        ),
        Ok((1, 0))
    );
    assert!(words[8..].iter().all(|&word| word == 0xdeadbeef));
    assert_eq!(c.admitted_rows, 2);
    assert_eq!(c.live, 2);
    assert_eq!(c.input, original);
    assert!(body_range(&c).is_none());
    assert_eq!(c.pending_state_tokens(), None);
    assert_eq!(instance.accounting().live, 8);
}

#[test]
fn a_posted_policy_object_attaches_to_the_instance_it_names() {
    // Send the real shared object through the NIC to the registered Instance.
    use crate::engine::owner::registry;
    let _pool = crate::platform::objects::HostPool::new(16 << 20);
    let header = crate::image::Envelope {
        key: 23, bytes: 1 << 20, layers: 8, hidden: 512, kv_heads: 2, vocab: 1000,
        family: 1, programs: 12, sequence: 32, output: 16, batch: 2, rows: 4,
    };
    let id = unsafe {
        crate::engine::owner::create_from_image(&header, b"posted-policy", 1 << 18, crate::Policy::Deadline, false)
            .expect("the Image alone must be enough")
    };
    let before = unsafe { registry::get(id).unwrap().policy_table() };
    assert_eq!(before.pcie_num, -1, "the Image's own table before the object");
    let object = crate::engine::policy::loaded::tests::sample();
    let mut wire = std::format!(
        "POST /modelos/control/policy-object/{id}/1 HTTP/1.1\r\nContent-Length: {}\r\n\r\n", object.len()
    ).into_bytes();
    wire.extend_from_slice(object);
    let mut p = Peer::new(4);
    let client = p.dial();
    p.send(client, &wire);
    let mut connections = [Connection::EMPTY; 1];
    let mut out = std::vec![0u8; 4096];
    accept(&mut connections, 100);
    read(&mut connections, 101).unwrap();
    assert_eq!(connections[0].route, http::Route::PolicyObject { instance: id, expected: Some(1) });
    assert_eq!(connections[0].body, object.len());
    for now in 102..104 {
        p.pump();
        read(&mut connections, now).unwrap();
        reply(&mut connections, &mut out).unwrap();
    }
    let text = std::string::String::from_utf8_lossy(&p.received(client)).into_owned();
    assert!(text.contains("\"accepted\":true,\"installed\":true"), "{text}");
    let after = unsafe { registry::get(id).unwrap().policy_table() };
    assert!(after.lru != 0 && after.pcie_num == 3);
    let stale = control_body(&std::format!("POST /modelos/control/policy-object/{id}/1 HTTP/1.1"));
    assert!(stale.contains(r#""accepted":false"#));
    let status = || control_body(&std::format!("GET /modelos/control/policy-object/{id} HTTP/1.1"));
    assert!(text.contains(r#""update":2"#) && status().contains(r#""active":2"#) && status().contains(r#""latest":2"#), "{text}");
    let rollback = |version| control_body(&std::format!("POST /modelos/control/policy-rollback/{id}/{version} HTTP/1.1"));
    assert!(rollback(1).contains(r#""accepted":false"#));
    assert!(rollback(2).contains(r#""accepted":true"#));
    assert!(status().contains(r#""rolled_back":2"#));
    assert_eq!(unsafe { registry::get(id).unwrap().policy_table() }, before);
    assert!(rollback(2).contains(r#""accepted":false"#));
    assert!(control_body(&std::format!("POST /modelos/control/policy-cancel/{id}/3 HTTP/1.1")).contains(r#""rolled_back":3"#));
    assert!(control_body(&std::format!("POST /modelos/control/policy-object/{id}/2 HTTP/1.1")).contains(r#""accepted":false"#) && status().contains(r#""latest":3"#));
    for ready in [false, true] {
        if ready { unsafe { registry::get(id).unwrap().complete_activation(); } }
        for (prompt, valid) in [(r#""hello""#, true), (r#"["hello"]"#, true), ("[]", false), (r#"["a","b"]"#, false), ("[1]", false), (r#"[""]"#, false), ("null", false)] {
            let json = std::format!(r#"x{{"model":"posted-policy","prompt":{prompt},"stream":false}}"#).into_bytes();
            let mut api = Connection { used: true, phase: Phase::Body, route: http::Route::OpenAi(false), length: 1, body: json.len() - 1, have: json.len(), input: json, ..Connection::EMPTY };
            assert_eq!(openai_target(&mut api), if !valid { Err(Refusal::Invalid) } else if ready { Ok(id) } else { Err(Refusal::Unavailable) }); assert!(!api.streaming);
        }
    }
    assert!(control_body("GET /v1/models HTTP/1.1").contains("\"id\":\"posted-policy\""));
    connections[0].route = http::Route::Ready; connections[0].phase = Phase::Body;
    reply(&mut connections, &mut out).unwrap();
    assert!(p.received(client).starts_with(http::OK));
    drop(p);
    for name in ["posted-policy", "%70osted-policy"] {
        let wire = answered(&std::format!("GET /v1/models/{name} HTTP/1.1\r\n\r\n"));
        assert!(wire.starts_with("HTTP/1.1 200 OK") && wire.ends_with("{\"id\":\"posted-policy\",\"object\":\"model\",\"created\":0,\"owned_by\":\"modelos\"}"), "{wire}");
        std::println!("MODEL_LOOKUP_BEGIN\n{wire}\nMODEL_LOOKUP_END");
    }
    unsafe {
        registry::get(id).unwrap().quiesce().unwrap();
        registry::get(id).unwrap().retire().unwrap();
        registry::tests::destroy(id).unwrap();
    }
}

fn streaming(session: u64) -> Connection {
    let mut c = Connection::EMPTY;
    c.used = true;
    c.phase = Phase::Stream;
    c.instance = 2;
    c.session = session;
    c.live = 1;
    c.count = 1;
    c.admitted_rows = 1;
    c
}

#[test]
fn terminal_streams_release_reset_peers_and_yield_idle_slots_under_pressure() {
    for reset in [false, true] {
        let event = Event { handle: Handle { slot: 4 }, token: 0, cancelled: reset, ..token(7, 9, 3, 3) };
        let mut connections = [streaming(7)];
        let mut p = Peer::new(2);
        let (client, _) = p.connect();
        if reset { p.abort(client); }
        let mut output = std::vec![0u8; 1024];
        let mut released = 0;
        let written = drain(
            p.now, &mut connections, &[Some(event)], &mut output,
            |_, e| { assert_eq!(e.handle, event.handle); released += 1; Ok(()) },
            |_, _, _, _, _| Ok(None), |_| {},
        ).unwrap();
        assert_eq!((released, connections[0].live), (1, 0));
        if reset {
            assert_eq!(written, 0);
            assert_eq!(connections[0].phase, Phase::Lost);
            assert!(p.received(client).is_empty());
        } else {
            assert_eq!(connections[0].phase, Phase::Head);
            assert_eq!(chunked_frames(&p.received(client)), Some((std::vec!["data: [DONE]\n\n".into()], true)));
        }
        p.pump();
        assert_eq!(retire_connections(
            &mut connections,
            |index, lost| if lost { crate::net::abort(index) } else { crate::net::close(index) },
            crate::net::reclaim_idle,
        ), 1, "completed streams must yield their idle transport slot under pressure");
        assert!(!connections[0].used);
        p.connect();
        assert_eq!(p.connect().1, 0, "the retired slot accepts a fresh connection");
    }
}
/// The SSE frames a chunked response carries after its head, in order, and
/// whether its zero chunk ended it; `None` when a chunk is cut or a byte
/// stands outside one, where a client's chunked reader stops (R14j).
fn chunked_frames(stream: &[u8]) -> Option<(std::vec::Vec<std::string::String>, bool)> {
    let mut at = stream.strip_prefix(SSE_HEAD)?;
    let mut frames = std::vec::Vec::new();
    while !at.is_empty() {
        let line = at.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(core::str::from_utf8(&at[..line]).ok()?, 16).ok()?;
        at = &at[line + 2..];
        if size == 0 {
            return (at == b"\r\n").then_some((frames, true));
        }
        if at.get(size..size + 2)? != b"\r\n" {
            return None;
        }
        frames.push(std::string::String::from_utf8(at[..size].to_vec()).ok()?);
        at = &at[size + 2..];
    }
    Some((frames, false))
}

/// A cumulative decoder like the text component's: each token's frame
/// carries every token so far, about 8 KB near the end, as Flash's did.
fn cumulative(op: u32, sequence: u32, budget: u32, out: &mut [u8]) -> Result<Option<usize>> {
    let finish = match op {
        16 | 18 if sequence == budget => "\"length\"",
        16 | 18 => "null",
        17 | 19 => "\"abort\"",
        _ => panic!("unexpected decoder operation"),
    };
    let frame = std::format!(
        "data: {{\"completion_tokens\":{sequence},\"text\":\"{}\",\"finish_reason\":{finish}}}\n\n",
        "x".repeat(700 * sequence as usize)
    );
    if frame.len() <= out.len() {
        out[..frame.len()].copy_from_slice(frame.as_bytes());
    }
    Ok(Some(frame.len()))
}

fn token(session: u64, request: u32, sequence: u32, output: u32) -> Event {
    Event {
        handle: Handle {
            slot: request,
        },
        request,
        session,
        token: sequence,
        sequence,
        terminal: sequence == output,
        cancelled: false,
    }
}

#[test]
fn a_frame_the_send_buffer_takes_in_parts_reaches_the_peer_whole_and_in_order() {
    // Retain partial frames in order, then sustain a queue across enough
    // output to require reclaiming its already transmitted prefix.
    const OUTPUT: u32 = 128;
    let mut c = streaming(7);
    c.text_id = 101;
    let mut connections = [c];
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut output = std::vec![0u8; 8192];
    let mut released = 0;
    // Fill TCP first, then append one frame per pass while the client reads.
    for pass in 0..400 {
        let (first, count) = if pass < 4 { (3 * pass + 1, 3) } else { (pass + 9, 1) };
        let events: std::vec::Vec<Option<Event>> = (first..first + count)
            .filter(|s| *s <= OUTPUT)
            .map(|s| Some(token(7, 101, s, OUTPUT)))
            .collect();
        drain(
            p.now,
            &mut connections,
            &events,
            &mut output,
            |instance, e| {
                assert_eq!((instance, e.request, e.sequence), (2, 101, OUTPUT));
                released += 1;
                Ok(())
            },
            |id, op, sequence, _value, out| {
                assert_eq!(id, 101);
                cumulative(op, sequence, OUTPUT, out)
            },
            |id| assert_eq!(id, 101),
        )
        .unwrap();
        assert!(connections[0].unsent.len() <= UNSENT_BYTES, "sent prefixes must be reclaimed");
        if pass == 3 {
            assert!(!connections[0].unsent.is_empty(), "pass {pass} owes bytes");
            assert_eq!(released, 0, "no release while its bytes are owed");
            assert_eq!(connections[0].live, 1);
        }
        if pass > 3 {
            p.pump();
        }
        if released == 1 {
            break;
        }
    }
    assert_eq!(released, 1);
    assert!(connections[0].unsent.is_empty());
    assert_eq!(connections[0].live, 0);
    assert_eq!(connections[0].phase, Phase::Head, "the socket serves again");
    let (frames, ended) = chunked_frames(&p.received(client)).expect("every chunk whole");
    assert!(ended, "the zero chunk ends the response");
    assert_eq!(
        frames.len(),
        OUTPUT as usize + 1,
        "every token, then [DONE]"
    );
    for (at, frame) in frames[..OUTPUT as usize].iter().enumerate() {
        let finish = if at + 1 == OUTPUT as usize { "\"length\"" } else { "null" };
        assert_eq!(frame, &std::format!("data: {{\"completion_tokens\":{},\"text\":\"{}\",\"finish_reason\":{finish}}}\n\n", at + 1, "x".repeat(700 * (at + 1))));
    }
    assert_eq!(frames[OUTPUT as usize], "data: [DONE]\n\n");
}
#[test]
fn a_request_whose_kv_growth_was_refused_is_answered_507_and_the_connection_serves_again() {
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut connections = [Connection::EMPTY];
    let c = &mut connections[0];
    c.used = true;
    c.phase = Phase::Adopt;
    c.session = 3;
    c.instance = 9;
    c.refusal = Some(crate::server::stage::Refusal::KvState {
        tokens: 262_144,
    });
    let mut out = [0u8; 512];
    assert_eq!(reply(&mut connections, &mut out), Ok(1));
    let written = p.received(client);
    let text = std::str::from_utf8(&written).unwrap();
    assert!(
        text.starts_with("HTTP/1.1 507 Insufficient Storage\r\n"),
        "{text}"
    );
    assert!(
        text.ends_with(
            "\r\n\r\n{\"error\":\"kv_state_refused\",\"instance\":9,\"state_tokens\":262144}"
        ),
        "{text}"
    );
    let c = &connections[0];
    assert!(c.used && c.served && c.refusal.is_none());
    assert_eq!(c.phase, Phase::Head);
    assert_eq!(c.session, 3);
    assert_eq!(
        reply(&mut connections, &mut out),
        Ok(0),
        "answered once"
    );
}

#[test]
fn a_waiting_requests_deadline_reaches_its_instance() {
    let mut p = Peer::new(4);
    let client = p.dial();
    p.send(client, b"POST /generate/2 HTTP/1.1\r\nContent-Length: 0\r\nX-Deadline-Ms: 250\r\nX-Token-Interval-Ms: 100\r\n\r\n");
    let mut c = [Connection::EMPTY];
    accept(&mut c, 1);
    read(&mut c, 1_000).unwrap();
    let deadline = c[0].request_deadline;
    assert_eq!(deadline, 250_001_000);
    assert_eq!(c[0].token_interval, 100_000_000);
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 2);
    assert_eq!(instance.waiting_deadline(), None);
    for due in [deadline + 5, deadline, 0, deadline + 9] {
        instance.note_waiting_deadline(due);
    }
    assert_eq!(instance.waiting_deadline(), Some(deadline));
}

/// The body the control plane writes for the route `line` names.
fn control_body(line: &str) -> std::string::String {
    let mut out = std::vec![0u8; 512];
    let mut json = Buffer { bytes: &mut out, used: 0 };
    write_control(&mut json, &Connection { route: http::route(line.as_bytes()), ..Connection::EMPTY }, 1).unwrap();
    std::string::String::from_utf8(json.bytes[..json.used].to_vec()).unwrap()
}

#[test]
fn owner_object_status_tracks_staging_activation_and_rejection() {
    use crate::engine::{owner::registry::tests, owner_loop, policy::loaded};
    let _pool = crate::platform::objects::HostPool::new(16 << 20);
    let mut live = owner_loop::Live::new(None);
    let control = |live: &mut owner_loop::Live, method, path: &str, bytes: &[u8]| -> serde_json::Value {
        let route = http::route(std::format!("{method} /modelos/control/{path} HTTP/1.1").as_bytes());
        let mut json = Buffer { bytes: &mut [0; 512], used: 0 };
        write_live_control(&mut json, &Connection { route, body: bytes.len(), input: bytes.to_vec(), ..Connection::EMPTY }, 1, Some(live)).unwrap();
        serde_json::from_slice(&json.bytes[..json.used]).unwrap()
    };
    let path = "owner-object";
    let first = control(&mut live, "POST", path, loaded::DEFAULT);
    let undo = std::format!("owner-rollback/{}", first["ticket"]);
    assert_eq!(first["state"], "staged");
    assert_eq!(control(&mut live, "POST", path, loaded::tests::sample())["accepted"], false);
    unsafe { owner_loop::pass_once(&mut live, 1).unwrap(); }
    assert_eq!(control(&mut live, "GET", path, &[])["state"], "staged");
    assert_eq!(control(&mut live, "POST", &undo, &[])["rolled_back"], first["ticket"]);
    let id = unsafe { tests::registered() };
    let guarded = std::format!("owner-object/{}", first["ticket"]);
    let next = control(&mut live, "POST", &guarded, loaded::DEFAULT);
    assert_eq!(control(&mut live, "POST", &guarded, loaded::DEFAULT)["accepted"], false);
    unsafe { owner_loop::pass_once(&mut live, 2).unwrap(); }
    let status = control(&mut live, "GET", path, &[]);
    assert_eq!((&status["active"], &status["previous"]), (&next["ticket"], &first["active"]));
    assert_eq!(control(&mut live, "POST", &undo, &[])["accepted"], false);
    let undo = std::format!("owner-rollback/{}", next["ticket"]);
    assert_eq!(control(&mut live, "POST", &undo, &[])["active"], first["active"]);
    assert_eq!(control(&mut live, "POST", &undo, &[])["accepted"], false);
    let late = next["ticket"].as_u64().unwrap();
    assert_eq!(control(&mut live, "POST", &std::format!("owner-cancel/{}", late + 1), &[])["rolled_back"], late + 1);
    assert_eq!(control(&mut live, "POST", &std::format!("owner-object/{late}"), loaded::DEFAULT)["accepted"], false);
    let bad = owner_loop::install(loaded::tests::forged_owner());
    unsafe { owner_loop::pass_once(&mut live, 3).unwrap(); }
    let status = control(&mut live, "GET", path, &[]);
    assert_eq!(status["state"], "rejected");
    assert_eq!((status["ticket"].as_u64(), &status["active"]), (Some(bad), &first["active"]));
    unsafe { tests::discard_unbound_fixture(id).unwrap(); }
}

#[test]
fn the_harness_routes_answer_without_a_model() {
    assert_eq!(control_body("GET /server_info HTTP/1.1"), "{\"internal_states\":[]}");
}

/// The whole reply a client reads for `request`, sent through the NIC and
/// taken by accept, read and reply.
fn answered(request: &str) -> std::string::String {
    let mut p = Peer::new(4);
    let client = p.dial();
    p.send(client, request.as_bytes());
    let mut c = [Connection::EMPTY];
    accept(&mut c, 1);
    read(&mut c, 2).unwrap();
    let mut out = std::vec![0u8; 512];
    for _ in 0..4 {
        reply(&mut c, &mut out).unwrap();
        p.pump();
    }
    std::string::String::from_utf8(p.received(client)).unwrap()
}

#[test]
fn the_harness_routes_reach_a_client_through_the_stack() {
    let missing = answered("GET /nowhere HTTP/1.1\r\n\r\n");
    assert!(missing.starts_with("HTTP/1.1 404 Not Found\r\n"), "{missing}");
    let info = answered("GET /server_info HTTP/1.1\r\n\r\n");
    assert!(info.starts_with("HTTP/1.1 200 OK\r\n"), "{info}");
    assert!(info.ends_with("\r\n\r\n{\"internal_states\":[]}"), "{info}");
    let flushed = answered("POST /flush_cache HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    assert!(flushed.starts_with("HTTP/1.1 200 OK\r\n"), "{flushed}");
    assert!(
        flushed.contains("{\"accepted\":") && flushed.contains("\"instance\":0,\"state\":0,\"live\":0"),
        "{flushed}"
    );
}

#[test]
fn control_commands_for_an_instance_nobody_holds_are_refused_in_their_own_shape() {
    // Instance numbers count up from 1, so this one is never registered.
    let none = u64::MAX;
    for verb in ["park", "activate", "prefix-flush", "unload"] {
        let body = control_body(&std::format!(
            "POST /modelos/control/{verb}/{none} HTTP/1.1"
        ));
        assert!(
            body.starts_with(&std::format!("{{\"accepted\":false,\"instance\":{none},")),
            "{verb}: {body}"
        );
    }
    for (path, fields) in [
        (std::format!("state/{none}"), &[][..]),
        (std::format!("class/{none}/batch"), &["\"class\":null", "\"applies\":\"new-channel\""][..]),
        (std::format!("vram-share/{none}/0"), &["\"applies\":\"placement\""][..]),
        (std::format!("policy/{none}/deadline"), &["\"policy\":\"deadline\""][..]),
    ] {
        let method = if path.starts_with("state/") { "GET" } else { "POST" };
        let body = control_body(&std::format!("{method} /modelos/control/{path} HTTP/1.1"));
        assert!(body.contains("\"accepted\":false") && fields.iter().all(|s| body.contains(s)), "{body}");
    }
}

#[test]
fn training_control_waits_for_its_complete_body_before_admission() {
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut connections = [Connection::EMPTY];
    connections[0].used = true;
    // A short body is refused at the external decoder, before registry lookup.
    p.send(client, b"POST /modelos/control/training/7 HTTP/1.1\r\nContent-Length: 2\r\n\r\nA");
    assert_eq!(read(&mut connections, 1), Ok(1));
    let mut out = [0; 512];
    assert_eq!((reply(&mut connections, &mut out), connections[0].served), (Ok(0), false));
    p.send(client, b"B");
    read(&mut connections, 2).unwrap();
    assert_eq!(reply(&mut connections, &mut out), Ok(1));
    assert!(p.received(client).ends_with(b"{\"accepted\":false,\"error\":0}"));
}

#[test]
fn probes_metrics_and_api_errors_use_the_original_transport() {
    let _serial = crate::platform::objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for (path, status, bytes) in [("/healthz?probe=lb", "200 OK", 2), ("/readyz", "503 Service Unavailable", 103),
        ("/v1/models/%+1", "400 Bad Request", 136)] {
        let wire = answered(&std::format!("HEAD {path} HTTP/1.1\r\n\r\n"));
        let (head, body) = wire.split_once("\r\n\r\n").unwrap();
        assert!(head.contains(status) && head.contains(&std::format!("Content-Length: {bytes}")) && body.is_empty(), "{wire}");
    }
    for header in ["Expect: 100-continue, x", "eXpEcT: custom", "Transfer-Encoding: chunked", "Content-Length: x", "Content-Length: -1", "Content-Length: 2"] {
        let wire = answered(&std::format!("POST /v1/completions HTTP/1.1\r\n{header}\r\nContent-Length: 100\r\n\r\n"));
        assert!(wire.starts_with("HTTP/1.1 400 ") && wire.contains("Connection: close\r\n") && wire.contains("\"type\":\"invalid_request_error\""), "{wire}");
    }
    let wire = answered("PUT /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}");
    assert!(wire.starts_with("HTTP/1.1 405 ") && wire.contains("Allow: POST\r\n") && wire.contains("method_not_allowed")); assert!(answered("OPTIONS /v1/models HTTP/1.1\r\n\r\n").contains("204 No Content\r\n") && wire.contains("Allow: POST"));
    for path in ["/v1/completions", "/v1/chat/completions", "/v1/models", "/v1/models/example", "/healthz", "/readyz", "/metrics", "/modelos_stats"] {
        let wire = answered(&std::format!("POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n", http::BODY_BYTES + 1));
        assert!(wire.starts_with("HTTP/1.1 413 ") && wire.contains("\"code\":\"request_too_large\"") && wire.contains("\"type\":\"invalid_request_error\""), "{wire}");
    }
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut c = [Connection { used: true, phase: Phase::Body, ..Connection::EMPTY }];
    let mut out = [0; 4096];
    for (route, refusal, status, body) in [(http::Route::OpenAi(true), Some(Refusal::TooLarge), "413 Content Too Large", "request_too_large"),
        (http::Route::Health, None, "200 OK", "{}"),
        (http::Route::Ready, None, "503 Service Unavailable", "model_unavailable"),
        (http::Route::Models, None, "200 OK", "\"object\":\"list\""),
        (http::Route::Model, None, "404 Not Found", "model_not_found"),
        (http::Route::Metrics, None, "200 OK", "modelos_active_connections 1\n"),
        (http::Route::OpenAi(false), Some(Refusal::Busy), "429 Too Many Requests", "capacity_exceeded"),
        (http::Route::OpenAi(true), Some(Refusal::Unavailable), "503 Service Unavailable", "model_unavailable"),
        (http::Route::OpenAi(true), Some(openai_target(&mut Connection { used: true, phase: Phase::Body, length: 1, body: 1, have: 2, input: b"x{".to_vec(), ..Connection::EMPTY }).unwrap_err()), "400 Bad Request", "invalid_request_error"),
        (http::Route::OpenAi(false), Some(Refusal::Model), "404 Not Found", "model_not_found"),
    ] {
        c[0].route = route; c[0].refusal = refusal;
        c[0].phase = if refusal.is_some() { Phase::Adopt } else { Phase::Body };
        reply(&mut c, &mut out).unwrap();
        let wire = std::string::String::from_utf8(p.received(client)).unwrap();
        assert!(wire.starts_with(&std::format!("HTTP/1.1 {status}\r\n")) && (!status.starts_with("429") && !status.starts_with("503") || wire.contains("Retry-After: 1\r\n")), "{wire}");
        assert!(wire.contains(body), "{wire}");
        std::println!("API_RESPONSE_BEGIN\n{wire}\nAPI_RESPONSE_END");
        if route == http::Route::Metrics {
            std::println!("PROMETHEUS_SCRAPE_BEGIN\n{}PROMETHEUS_SCRAPE_END", wire.split_once("\r\n\r\n").unwrap().1);
            assert!(wire.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"));
            for (name, kind) in [("cpu_cycles_total", "counter"), ("interrupts_total", "counter"),
                ("requests_admitted_total", "counter"), ("requests_rejected_total", "counter"), ("prompt_tokens_total", "counter"), ("completion_tokens_total", "counter"), ("ttft_seconds_sum", "counter"), ("active_requests", "gauge"), ("instances", "gauge"), ("vram_free_bytes", "gauge"), ("ram_free_bytes", "gauge")] {
                assert!(wire.contains(&std::format!("# HELP modelos_{name} ")) && wire.contains(&std::format!("# TYPE modelos_{name} {kind}\n")));
            }
        }
    }
    c[0].route = http::Route::Metrics; c[0].phase = Phase::Body; reply(&mut c, &mut out).unwrap();
    std::println!("PROMETHEUS_SCRAPE_BEGIN\n{}PROMETHEUS_SCRAPE_END", std::str::from_utf8(&p.received(client)).unwrap().split_once("\r\n\r\n").unwrap().1);
}
#[test]
fn disconnected_waiters_retire_and_stream_cancellation_retries_once() {
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut c = [streaming(7)];
    c[0].count = 2; c[0].text_id = 101;
    c[0].input = [102u32, 1, 5, 42].into_iter().flat_map(u32::to_le_bytes).collect();
    c[0].body = c[0].input.len(); c[0].have = c[0].body;
    p.abort(client);
    assert_eq!(cancel_gone(&mut c, |_, _| Err(Error::State)), 0);
    assert_eq!((c[0].cancelled, c[0].count, c[0].body), (false, 1, 0));
    assert_eq!(cancel_gone(&mut c, |instance, session| { assert_eq!((instance, session), (2, 7)); Ok(1) }), 1);
    assert_eq!(cancel_gone(&mut c, |_, _| panic!("already cancelled")), 0);
    c[0] = Connection { used: true, phase: Phase::Adopt, route: http::Route::Generate(0), state_tokens: 8, ..Connection::EMPTY };
    assert_eq!(cancel_gone(&mut c, |_, _| panic!("unadmitted")), 0);
    assert_eq!((c[0].phase, c[0].state_tokens, c[0].live, c[0].text_id), (Phase::Lost, 0, 0, 0));
}
#[test]
fn nonstreaming_completion_waits_and_returns_one_json_body() {
    let mut p = Peer::new(4);
    let (client, _) = p.connect();
    let mut c = streaming(7); c.streaming = false; c.text_id = 101; c.route = http::Route::OpenAi(false);
    let mut c = [c]; let mut out = std::vec![0; 1024];
    for sequence in 1..=2 {
        drain(p.now, &mut c, &[Some(token(7, 101, sequence, 2))], &mut out,
            |_, _| Ok(()), |_, op, sequence, _, output| {
                assert_eq!(op, if sequence == 2 { 22 } else { 16 });
                if sequence != 2 { return Ok(Some(0)); }
                output[..2].copy_from_slice(b"{}"); Ok(Some(2))
            }, |_| {}).unwrap();
        let wire = p.received(client);
        if sequence == 1 { assert!(wire.is_empty()); }
        else { assert!(wire.starts_with(http::OK)); assert!(wire.ends_with(b"\r\n\r\n{}")); assert!(!wire.windows(5).any(|s| s == b"data:")); }
    }
    assert_eq!((c[0].phase, c[0].served), (Phase::Head, true));
}
