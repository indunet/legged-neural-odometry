//! Tiny HTTP server for the trajectory view (std only, no extra crates).
//!
//! `GET /` serves the page, `GET /api/trail` the JSON from [`Trail::query`],
//! and `POST /api/reset` drops the drawn trail without resetting the estimator.
//! Every request is answered once and the connection is closed; the page
//! polls and asks only for points newer than its cursor.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::trail::{Query, Trail};

const PAGE: &str = include_str!("trail.html");
const MAX_CONNECTIONS: usize = 16;
const MAX_REQUEST: usize = 8192;
const IO_TIMEOUT: Duration = Duration::from_secs(3);

struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Bind and serve on background threads. Binding errors are returned to the caller.
pub fn spawn(bind: &str, port: u16, trail: Arc<Mutex<Trail>>) -> io::Result<SocketAddr> {
    let listener = TcpListener::bind((bind, port))?;
    let addr = listener.local_addr()?;
    let active = Arc::new(AtomicUsize::new(0));
    thread::Builder::new()
        .name("trail-web".into())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                if active.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    active.fetch_sub(1, Ordering::SeqCst);
                    let _ = respond(&mut stream, "503 Service Unavailable", "text/plain", b"busy");
                    continue;
                }
                let trail = Arc::clone(&trail);
                // Dropped with the closure, so the slot is also released if the thread fails to start.
                let slot = Slot(Arc::clone(&active));
                let _ = thread::Builder::new().name("trail-conn".into()).spawn(move || {
                    let _slot = slot;
                    let _ = handle(stream, &trail);
                });
            }
        })?;
    Ok(addr)
}

fn handle(mut stream: TcpStream, trail: &Mutex<Trail>) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 512];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        if buf.len() >= MAX_REQUEST {
            return respond(&mut stream, "431 Request Header Fields Too Large", "text/plain", b"too large");
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let head = String::from_utf8_lossy(&buf);
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let (status, content_type, body) = route(method, target, trail);
    respond(&mut stream, status, content_type, &body)
}

fn route(method: &str, target: &str, trail: &Mutex<Trail>) -> (&'static str, &'static str, Vec<u8>) {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    if path == "/api/reset" {
        if method != "POST" {
            return ("405 Method Not Allowed", "text/plain", b"method not allowed".to_vec());
        }
        trail
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .reset_trail();
        return ("200 OK", "application/json", b"{}".to_vec());
    }
    if method != "GET" {
        return ("405 Method Not Allowed", "text/plain", b"method not allowed".to_vec());
    }
    match path {
        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", PAGE.as_bytes().to_vec()),
        "/api/trail" => {
            let value = trail
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .query(&Query::parse(query));
            ("200 OK", "application/json", value.to_string().into_bytes())
        }
        _ => ("404 Not Found", "text/plain", b"not found".to_vec()),
    }
}

fn respond(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uncertainty::Quality;

    fn get(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut out = String::new();
        stream.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn serves_page_and_incremental_json() {
        let trail = Arc::new(Mutex::new(Trail::new(0.0, 0.0)));
        for i in 0..5 {
            trail
                .lock()
                .unwrap()
                .push(i * 20, [i as f64 * 0.05, 0.0, 0.0], [0.5, 0.0], Quality::Ok);
        }
        let addr = spawn("127.0.0.1", 0, Arc::clone(&trail)).unwrap();

        let page = get(addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(page.starts_with("HTTP/1.1 200 OK"));
        assert!(page.contains("api/trail"));

        let reply = get(addr, "GET /api/trail HTTP/1.1\r\nHost: x\r\n\r\n");
        let body = reply.split("\r\n\r\n").nth(1).unwrap();
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(json["points"].as_array().unwrap().len(), 5);
        let (cursor, epoch) = (json["cursor"].as_i64().unwrap(), json["epoch"].as_u64().unwrap());

        let reply = get(
            addr,
            &format!("GET /api/trail?since={cursor}&epoch={epoch} HTTP/1.1\r\n\r\n"),
        );
        let json: serde_json::Value =
            serde_json::from_str(reply.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(json["full"], false);
        assert!(json["points"].as_array().unwrap().is_empty());

        assert!(get(addr, "GET /nope HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 404"));
        assert!(get(addr, "POST /api/trail HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 405"));
        assert!(page.contains("api/reset"));
    }

    #[test]
    fn post_reset_clears_the_drawn_trail_only() {
        let trail = Arc::new(Mutex::new(Trail::new(0.0, 0.0)));
        trail.lock().unwrap().push(0, [1.0, 2.0, 0.3], [0.4, -0.2], Quality::Ok);
        trail.lock().unwrap().push(200, [1.25, 2.0, 0.3], [0.4, -0.2], Quality::Ok);
        let addr = spawn("127.0.0.1", 0, Arc::clone(&trail)).unwrap();

        let before = get(addr, "GET /api/trail HTTP/1.1\r\nHost: x\r\n\r\n");
        let before: serde_json::Value =
            serde_json::from_str(before.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert!(before["points"].as_array().unwrap().len() >= 1);
        assert!(!before["speeds"].as_array().unwrap().is_empty());
        let epoch = before["epoch"].as_u64().unwrap();

        let posted = get(addr, "POST /api/reset HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
        assert!(posted.starts_with("HTTP/1.1 200 OK"));

        let after = get(addr, "GET /api/trail HTTP/1.1\r\nHost: x\r\n\r\n");
        let after: serde_json::Value =
            serde_json::from_str(after.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(after["epoch"], epoch + 1);
        assert!(after["points"].as_array().unwrap().is_empty());
        assert!(after["speeds"].as_array().unwrap().is_empty());
        assert_eq!(after["ready"], true);
        assert_eq!(after["pose"], before["pose"]);
        assert_eq!(after["velocity"], before["velocity"]);
        assert_eq!(after["path_length"], 0.0);
        assert!(get(addr, "GET /api/reset HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 405"));
    }
}
