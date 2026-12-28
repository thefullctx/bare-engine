//! HTTP client for the bare server checkpoint routes.
//!
//! Wire contract (see `bare_server::checkpoints` and the server handler):
//! `GET /v1/bare/checkpoints`, `POST /v1/bare/checkpoints` (201),
//! `POST /v1/bare/checkpoints/restore`, `POST /v1/bare/checkpoints/verify`,
//! and `POST /v1/bare/checkpoints/unpin` (all other routes expect 200).
//!
//! Auth choice: an empty `api_key` is treated as `None` (no
//! `Authorization` header is sent). A key containing whitespace or any
//! ASCII control character (including CR/LF) is rejected by `new`, so a
//! header value can never be split or injected.
//!
//! Only the standard library plus `serde_json` and
//! `bare_server::checkpoints` are used. `bare-cli` has no direct `serde`
//! dependency, so internal envelopes are parsed through
//! `serde_json::Value` and DTOs are decoded with `serde_json::from_slice`
//! / `from_value`.

use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use bare_server::checkpoints::*;

const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(65);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointClientError {
    Server { status: u16, error: CheckpointError },
    Http { status: u16, message: String },
    Transport(String),
    Decode(String),
}

impl fmt::Display for CheckpointClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Server { status, error } => write!(f, "checkpoint server error {status}: {error}"),
            Self::Http { status, message } => write!(f, "HTTP {status}: {message}"),
            Self::Transport(message) => write!(f, "transport error: {message}"),
            Self::Decode(message) => write!(f, "decode error: {message}"),
        }
    }
}

impl std::error::Error for CheckpointClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Server { error, .. } => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckpointHttpClient {
    host: String,
    port: u16,
    authority: String,
    #[cfg_attr(not(test), allow(dead_code))]
    base_url: String,
    api_key: Option<String>,
    timeout: Duration,
}

impl CheckpointHttpClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Result<Self, String> {
        let api_key = match api_key {
            None => None,
            Some(key) if key.is_empty() => None,
            Some(key) => {
                if key.chars().any(|c| c.is_whitespace() || c.is_ascii_control()) {
                    return Err(
                        "API key must not contain whitespace or control characters".to_owned(),
                    );
                }
                Some(key)
            }
        };
        let (host, port, authority) = parse_base_url(base_url)?;
        Ok(Self {
            base_url: format!("http://{authority}"),
            host,
            port,
            authority,
            api_key,
            timeout: DEFAULT_TIMEOUT,
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn list(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointClientError> {
        let body = self.request("GET", "/v1/bare/checkpoints", None, 200)?;
        let value: serde_json::Value =
            serde_json::from_slice(&body).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        let Some(items) = value.get("checkpoints").and_then(serde_json::Value::as_array) else {
            return Err(CheckpointClientError::Decode(
                "list response missing 'checkpoints' array".to_owned(),
            ));
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(
                serde_json::from_value::<CheckpointSummaryDto>(item.clone())
                    .map_err(|e| CheckpointClientError::Decode(e.to_string()))?,
            );
        }
        Ok(out)
    }

    pub fn save(
        &self,
        req: &SaveCheckpointRequest,
    ) -> Result<SaveCheckpointResponse, CheckpointClientError> {
        let body_bytes =
            serde_json::to_vec(req).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        let body = self.request("POST", "/v1/bare/checkpoints", Some(&body_bytes), 201)?;
        serde_json::from_slice(&body).map_err(|e| CheckpointClientError::Decode(e.to_string()))
    }

    pub fn restore(
        &self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointClientError> {
        let body_bytes =
            serde_json::to_vec(req).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        let body = self.request("POST", "/v1/bare/checkpoints/restore", Some(&body_bytes), 200)?;
        serde_json::from_slice(&body).map_err(|e| CheckpointClientError::Decode(e.to_string()))
    }

    pub fn verify(
        &self,
        selector: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointClientError> {
        let payload = SelectorCheckpointRequest { selector: selector.clone() };
        let body_bytes =
            serde_json::to_vec(&payload).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        let body = self.request("POST", "/v1/bare/checkpoints/verify", Some(&body_bytes), 200)?;
        serde_json::from_slice(&body).map_err(|e| CheckpointClientError::Decode(e.to_string()))
    }

    pub fn unpin(&self, selector: &CheckpointSelectorDto) -> Result<bool, CheckpointClientError> {
        let payload = SelectorCheckpointRequest { selector: selector.clone() };
        let body_bytes =
            serde_json::to_vec(&payload).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        let body = self.request("POST", "/v1/bare/checkpoints/unpin", Some(&body_bytes), 200)?;
        let value: serde_json::Value =
            serde_json::from_slice(&body).map_err(|e| CheckpointClientError::Decode(e.to_string()))?;
        value
            .get("unpinned")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| {
                CheckpointClientError::Decode("unpin response missing boolean 'unpinned'".to_owned())
            })
    }

    fn connect(&self) -> Result<TcpStream, CheckpointClientError> {
        let addrs: Vec<std::net::SocketAddr> = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| {
                CheckpointClientError::Transport(format!("resolving {}:{}: {e}", self.host, self.port))
            })?
            .collect();
        if addrs.is_empty() {
            return Err(CheckpointClientError::Transport(format!(
                "host {}:{} has no addresses",
                self.host, self.port
            )));
        }
        let mut last_err: Option<std::io::Error> = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, self.timeout) {
                Ok(stream) => {
                    stream
                        .set_read_timeout(Some(self.timeout))
                        .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
                    stream
                        .set_write_timeout(Some(self.timeout))
                        .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
                    return Ok(stream);
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(CheckpointClientError::Transport(
            last_err.map_or_else(
                || format!("could not connect to {}:{}", self.host, self.port),
                |e| e.to_string(),
            ),
        ))
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        expected: u16,
    ) -> Result<Vec<u8>, CheckpointClientError> {
        let mut stream = self.connect()?;
        let mut header = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n",
            self.authority
        );
        if let Some(key) = &self.api_key {
            header.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        if let Some(body) = body {
            header.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            ));
        }
        header.push_str("\r\n");
        stream
            .write_all(header.as_bytes())
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        if let Some(body) = body {
            stream
                .write_all(body)
                .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        }
        stream
            .flush()
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        let mut reader = BufReader::new(stream);
        let (status, response_body) = read_response(&mut reader)?;
        if status == expected {
            Ok(response_body)
        } else {
            Err(map_error(status, &response_body))
        }
    }
}

fn parse_base_url(base_url: &str) -> Result<(String, u16, String), String> {
    let rest = base_url.strip_prefix("http://").ok_or_else(|| {
        "only HTTP (http://) URLs are supported; HTTPS and other schemes are not supported"
            .to_owned()
    })?;
    let (authority, path) = match rest.split_once('/') {
        Some((authority, suffix)) => (authority, format!("/{suffix}")),
        None => (rest, String::new()),
    };
    if !matches!(path.as_str(), "" | "/" | "/v1" | "/v1/") {
        return Err(format!(
            "unsupported URL path '{path}': only empty, '/', '/v1' or '/v1/' are allowed"
        ));
    }
    if authority.is_empty() {
        return Err("empty host in URL".to_owned());
    }
    if authority.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!("invalid authority '{authority}' in URL"));
    }
    let (host, port_str): (String, Option<&str>) = if let Some(after_bracket) =
        authority.strip_prefix('[')
    {
        let Some(close) = after_bracket.find(']') else {
            return Err(format!("invalid IPv6 authority '{authority}' in URL"));
        };
        let host = &after_bracket[..close];
        let remainder = &after_bracket[close + 1..];
        host.parse::<std::net::Ipv6Addr>()
            .map_err(|_| format!("invalid IPv6 host '[{host}]' in URL"))?;
        let port = if remainder.is_empty() {
            None
        } else if let Some(port) = remainder.strip_prefix(':') {
            if port.is_empty() {
                return Err(format!("invalid port in authority '{authority}'"));
            }
            Some(port)
        } else {
            return Err(format!("invalid IPv6 authority '{authority}' in URL"));
        };
        (host.to_owned(), port)
    } else {
        if authority.contains('[') || authority.contains(']') {
            return Err(format!("invalid authority '{authority}' in URL"));
        }
        match authority.split_once(':') {
            Some((host, port)) => {
                if port.is_empty() {
                    return Err(format!("invalid port in authority '{authority}'"));
                }
                if host.is_empty() {
                    return Err("empty host in URL".to_owned());
                }
                if !host
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
                {
                    return Err(format!("invalid host '{host}' in URL"));
                }
                (host.to_owned(), Some(port))
            }
            None => {
                if authority.is_empty() {
                    return Err("empty host in URL".to_owned());
                }
                if !authority
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
                {
                    return Err(format!("invalid host '{authority}' in URL"));
                }
                (authority.to_owned(), None)
            }
        }
    };
    let port = match port_str {
        Some(port) => port.parse::<u16>().ok().filter(|&n| n > 0).ok_or_else(|| {
            format!("invalid port '{port}': expected a port from 1 to 65535")
        })?,
        None => 80,
    };
    Ok((host, port, authority.to_owned()))
}

fn read_response(
    reader: &mut BufReader<TcpStream>,
) -> Result<(u16, Vec<u8>), CheckpointClientError> {
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
    if n == 0 {
        return Err(CheckpointClientError::Transport(
            "connection closed before HTTP response".to_owned(),
        ));
    }
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(CheckpointClientError::Transport(format!(
            "unsupported HTTP version in status line: {status_line:?}"
        )));
    }
    let status: u16 = parts
        .next()
        .ok_or_else(|| CheckpointClientError::Transport(format!("malformed status line: {status_line:?}")))?
        .parse()
        .map_err(|_| {
            CheckpointClientError::Transport(format!("malformed status code in: {status_line:?}"))
        })?;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        if n == 0 {
            return Err(CheckpointClientError::Transport(
                "connection closed while reading response headers".to_owned(),
            ));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(CheckpointClientError::Transport(format!(
                "malformed response header: {line:?}"
            )));
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                if content_length.is_none() {
                    content_length = Some(value.parse::<usize>().map_err(|_| {
                        CheckpointClientError::Transport(format!(
                            "invalid Content-Length header: {value:?}"
                        ))
                    })?);
                }
            }
            "transfer-encoding"
                if value.split(',').any(|token| token.trim().eq_ignore_ascii_case("chunked")) => {
                    chunked = true;
                }
            _ => {}
        }
    }
    if chunked {
        Ok((status, read_chunked_body(reader)?))
    } else if let Some(len) = content_length {
        if len > MAX_BODY_BYTES {
            return Err(CheckpointClientError::Transport(
                "response body exceeds 16 MiB limit".to_owned(),
            ));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        Ok((status, buf))
    } else {
        let mut body = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
            if n == 0 {
                break;
            }
            if n > MAX_BODY_BYTES.saturating_sub(body.len()) {
                return Err(CheckpointClientError::Transport(
                    "response body exceeds 16 MiB limit".to_owned(),
                ));
            }
            body.extend_from_slice(&buf[..n]);
        }
        Ok((status, body))
    }
}

fn read_chunked_body(
    reader: &mut BufReader<TcpStream>,
) -> Result<Vec<u8>, CheckpointClientError> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        if n == 0 {
            return Err(CheckpointClientError::Transport(
                "connection closed while reading chunk size".to_owned(),
            ));
        }
        let size_str = size_line.trim().split(';').next().unwrap_or("").trim();
        if size_str.is_empty() {
            return Err(CheckpointClientError::Transport(
                "empty chunk size in chunked response".to_owned(),
            ));
        }
        let size = usize::from_str_radix(size_str, 16).map_err(|_| {
            CheckpointClientError::Transport(format!("invalid chunk size '{size_str}'"))
        })?;
        if size == 0 {
            loop {
                let mut trailer = String::new();
                let n = reader
                    .read_line(&mut trailer)
                    .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
                if n == 0 {
                    return Err(CheckpointClientError::Transport(
                        "connection closed while reading chunk trailers".to_owned(),
                    ));
                }
                if trailer == "\r\n" || trailer == "\n" || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if size > MAX_BODY_BYTES.saturating_sub(body.len()) {
            return Err(CheckpointClientError::Transport(
                "response body exceeds 16 MiB limit".to_owned(),
            ));
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        let mut crlf = String::new();
        reader
            .read_line(&mut crlf)
            .map_err(|e| CheckpointClientError::Transport(e.to_string()))?;
        if crlf != "\r\n" && crlf != "\n" {
            return Err(CheckpointClientError::Transport(format!(
                "expected CRLF after chunk, got {crlf:?}"
            )));
        }
    }
    Ok(body)
}

fn map_error(status: u16, body: &[u8]) -> CheckpointClientError {
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) {
        if let Some(error_value) = value.get("error") {
            if let Ok(error) = serde_json::from_value::<CheckpointError>(error_value.clone()) {
                return CheckpointClientError::Server { status, error };
            }
            if let Some(message) = error_value.get("message").and_then(serde_json::Value::as_str) {
                return CheckpointClientError::Http { status, message: message.to_owned() };
            }
            if let Some(message) = error_value.as_str() {
                return CheckpointClientError::Http { status, message: message.to_owned() };
            }
        }
    }
    CheckpointClientError::Http {
        status,
        message: String::from_utf8_lossy(body).trim().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn summary() -> CheckpointSummaryDto {
        CheckpointSummaryDto {
            id: 7,
            parent_id: None,
            tag: Some("snap".to_owned()),
            tier: CheckpointTierDto::KvRestore,
            created_unix_ms: 123,
            committed_tokens: 8,
            stored_bytes: 4096,
            pinned: true,
        }
    }

    fn write_response(stream: &mut TcpStream, status: &str, body: &str) {
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        stream.flush().unwrap();
    }

    fn read_request(reader: &mut BufReader<TcpStream>) -> String {
        let mut head = String::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(!line.is_empty(), "connection closed while reading request headers");
            head.push_str(&line);
            if line == "\r\n" || line == "\n" {
                break;
            }
        }
        let content_length = head
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body).unwrap();
        }
        format!("{head}{}", String::from_utf8(body).unwrap())
    }

    fn serve_single(status: &str, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let status = status.to_owned();
        let body = body.to_owned();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let _ = read_request(&mut reader);
            write_response(&mut stream, &status, &body);
        });
        format!("http://{addr}")
    }

    fn serve_round_trip() -> (String, Arc<Mutex<Vec<String>>>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_clone = Arc::clone(&recorded);
        let handle = thread::spawn(move || {
            for _ in 0..5 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let raw = read_request(&mut reader);
                let first_line = raw.lines().next().unwrap_or("").to_owned();
                recorded_clone.lock().unwrap().push(raw);
                let summary_json = serde_json::to_string(&summary()).unwrap();
                let (status, body) = match first_line.as_str() {
                    "GET /v1/bare/checkpoints HTTP/1.1" => {
                        ("200 OK", format!(r#"{{"checkpoints":[{summary_json}]}}"#))
                    }
                    "POST /v1/bare/checkpoints HTTP/1.1" => (
                        "201 Created",
                        format!(r#"{{"checkpoint":{summary_json},"written_bytes":4096}}"#),
                    ),
                    "POST /v1/bare/checkpoints/restore HTTP/1.1" => (
                        "200 OK",
                        r#"{"id":7,"tier":"kv_restore","restored_tokens":8,"reprefill_tokens":0}"#
                            .to_owned(),
                    ),
                    "POST /v1/bare/checkpoints/verify HTTP/1.1" => (
                        "200 OK",
                        r#"{"id":7,"valid":true,"pages_checked":1,"bytes_checked":4096}"#.to_owned(),
                    ),
                    "POST /v1/bare/checkpoints/unpin HTTP/1.1" => {
                        ("200 OK", r#"{"unpinned":true}"#.to_owned())
                    }
                    other => panic!("unexpected request line: {other}"),
                };
                write_response(&mut stream, status, &body);
            }
        });
        (format!("http://{addr}"), recorded, handle)
    }

    #[test]
    fn parses_ipv4_ipv6_default_port_and_v1_suffix_and_rejects_bad_urls() {
        let client = CheckpointHttpClient::new("http://127.0.0.1", None).unwrap();
        assert_eq!(client.host, "127.0.0.1");
        assert_eq!(client.port, 80);
        assert_eq!(client.base_url(), "http://127.0.0.1");
        assert_eq!(client.timeout, Duration::from_secs(65));

        for url in [
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080/",
            "http://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1/",
        ] {
            let client = CheckpointHttpClient::new(url, None).unwrap();
            assert_eq!(client.port, 8080, "{url}");
            assert_eq!(client.base_url(), "http://127.0.0.1:8080", "{url}");
        }

        let client = CheckpointHttpClient::new("http://[::1]:8080", None).unwrap();
        assert_eq!(client.host, "::1");
        assert_eq!(client.port, 8080);
        assert_eq!(client.authority, "[::1]:8080");
        let client = CheckpointHttpClient::new("http://[::1]:8080/v1", None).unwrap();
        assert_eq!(client.port, 8080);
        let client = CheckpointHttpClient::new("http://[::1]", None).unwrap();
        assert_eq!(client.port, 80);
        let client = CheckpointHttpClient::new("http://example.com", None).unwrap();
        assert_eq!(client.port, 80);

        let timed = CheckpointHttpClient::new("http://127.0.0.1:8080", None)
            .unwrap()
            .with_timeout(Duration::from_secs(5));
        assert_eq!(timed.timeout, Duration::from_secs(5));

        // Empty key is treated as no key; whitespace/control keys are rejected.
        let client = CheckpointHttpClient::new("http://127.0.0.1:8080", Some(String::new())).unwrap();
        assert!(client.api_key.is_none());
        assert!(CheckpointHttpClient::new("http://127.0.0.1:8080", Some("bad\nkey".into())).is_err());
        assert!(CheckpointHttpClient::new("http://127.0.0.1:8080", Some("bad key".into())).is_err());

        for url in [
            "",
            "https://127.0.0.1:8080",
            "127.0.0.1:8080",
            "http://",
            "http://:8080",
            "http:///v1",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:0",
            "http://127.0.0.1:",
            "http://127.0.0.1:8080/v2",
            "http://127.0.0.1:8080/v1/foo",
            "http://127.0.0.1:8080/foo",
            "http://127.0.0.1:8080/v1?x=1",
            "http://[::1",
            "http://[::1]:abc",
            "http://[not-ip]:8080",
            "http://[::1]:",
            "http://[::1]extra",
        ] {
            assert!(CheckpointHttpClient::new(url, None).is_err(), "{url:?}");
        }
        let err = CheckpointHttpClient::new("https://127.0.0.1:8080", None).unwrap_err();
        assert!(err.contains("HTTP"), "{err}");
    }

    #[test]
    fn list_save_restore_verify_unpin_round_trip_with_bearer_auth() {
        let (base, recorded, handle) = serve_round_trip();
        let client = CheckpointHttpClient::new(&base, Some("secret".to_owned())).unwrap();

        assert_eq!(client.list().unwrap(), vec![summary()]);

        let save_req = SaveCheckpointRequest {
            tag: Some("snap".to_owned()),
            tier: CheckpointTierDto::KvRestore,
            pin: true,
        };
        assert_eq!(
            client.save(&save_req).unwrap(),
            SaveCheckpointResponse { checkpoint: summary(), written_bytes: 4096 }
        );

        let restore_req = RestoreCheckpointRequest {
            selector: CheckpointSelectorDto::Id(7),
            min_tier: CheckpointTierDto::KvRestore,
            allow_context_fallback: false,
        };
        assert_eq!(
            client.restore(&restore_req).unwrap(),
            RestoreCheckpointResponse {
                id: 7,
                tier: CheckpointTierDto::KvRestore,
                restored_tokens: 8,
                reprefill_tokens: 0,
            }
        );

        assert_eq!(
            client.verify(&CheckpointSelectorDto::Tag("snap".to_owned())).unwrap(),
            VerifyCheckpointResponse {
                id: 7,
                valid: true,
                pages_checked: 1,
                bytes_checked: 4096,
                error: None,
            }
        );
        assert!(client.unpin(&CheckpointSelectorDto::Tag("snap".to_owned())).unwrap());

        handle.join().unwrap();
        let recorded = recorded.lock().unwrap();
        assert_eq!(recorded.len(), 5);
        for raw in recorded.iter() {
            assert!(raw.contains("Authorization: Bearer secret\r\n"), "{raw}");
            assert!(raw.contains(&format!("Host: {}\r\n", base.trim_start_matches("http://"))), "{raw}");
            assert!(raw.contains("Accept: application/json\r\n"), "{raw}");
            assert!(raw.contains("Connection: close\r\n"), "{raw}");
        }
        let by_line = |line: &str| {
            recorded
                .iter()
                .find(|raw| raw.starts_with(line))
                .unwrap_or_else(|| panic!("missing request {line}"))
                .clone()
        };
        let get = by_line("GET /v1/bare/checkpoints HTTP/1.1");
        assert!(!get.contains("Content-Type:"), "{get}");
        assert!(!get.contains("Content-Length:"), "{get}");

        let check_post = |line: &str, expected: serde_json::Value| {
            let raw = by_line(line);
            let (head, body) = raw.split_once("\r\n\r\n").unwrap();
            assert!(head.contains("Content-Type: application/json\r\n"), "{raw}");
            let length: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            assert_eq!(length, body.len(), "{raw}");
            assert_eq!(serde_json::from_str::<serde_json::Value>(body).unwrap(), expected, "{raw}");
        };
        check_post(
            "POST /v1/bare/checkpoints HTTP/1.1",
            serde_json::json!({"tag": "snap", "tier": "kv_restore", "pin": true}),
        );
        check_post(
            "POST /v1/bare/checkpoints/restore HTTP/1.1",
            serde_json::json!({"selector": {"id": 7}, "min_tier": "kv_restore", "allow_context_fallback": false}),
        );
        check_post(
            "POST /v1/bare/checkpoints/verify HTTP/1.1",
            serde_json::json!({"selector": {"tag": "snap"}}),
        );
        check_post(
            "POST /v1/bare/checkpoints/unpin HTTP/1.1",
            serde_json::json!({"selector": {"tag": "snap"}}),
        );
    }

    #[test]
    fn decodes_chunked_transfer_encoding_responses() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let _ = read_request(&mut reader);
            let body = format!(r#"{{"checkpoints":[{}]}}"#, serde_json::to_string(&summary()).unwrap());
            let split = body.len() / 2;
            let (first, second) = body.split_at(split);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x};ext=1\r\n{first}\r\n{:x}\r\n{second}\r\n0\r\nX-Trailer: yes\r\n\r\n",
                first.len(),
                second.len()
            )
            .unwrap();
            stream.flush().unwrap();
        });
        let client = CheckpointHttpClient::new(&format!("http://{addr}"), None).unwrap();
        assert_eq!(client.list().unwrap(), vec![summary()]);
    }

    #[test]
    fn maps_structured_checkpoint_error_envelopes() {
        let cases: Vec<(&str, &str, u16)> = vec![
            ("404 Not Found", r#"{"error":{"code":"not_found","message":"gone"}}"#, 404),
            ("501 Not Implemented", r#"{"error":{"code":"unsupported"}}"#, 501),
            ("409 Conflict", r#"{"error":{"code":"incompatible","message":"layout"}}"#, 409),
            ("422 Unprocessable Entity", r#"{"error":{"code":"integrity","message":"page"}}"#, 422),
        ];
        for (status, body, expected_status) in cases {
            let client = CheckpointHttpClient::new(&serve_single(status, body), None).unwrap();
            let err = client.list().unwrap_err();
            match err {
                CheckpointClientError::Server { status, error } => {
                    assert_eq!(status, expected_status);
                    match expected_status {
                        404 => assert!(matches!(error, CheckpointError::NotFound(m) if m == "gone")),
                        501 => assert!(matches!(error, CheckpointError::Unsupported)),
                        409 => assert!(matches!(error, CheckpointError::Incompatible(m) if m == "layout")),
                        422 => assert!(matches!(error, CheckpointError::Integrity(m) if m == "page")),
                        _ => unreachable!(),
                    }
                }
                other => panic!("expected Server error for {status}, got {other:?}"),
            }
        }
    }

    #[test]
    fn maps_openai_401_and_plain_text_http_errors() {
        let client = CheckpointHttpClient::new(
            &serve_single("401 Unauthorized", r#"{"error":{"message":"invalid api key"}}"#),
            None,
        )
        .unwrap();
        assert_eq!(
            client.list().unwrap_err(),
            CheckpointClientError::Http { status: 401, message: "invalid api key".to_owned() }
        );

        let client = CheckpointHttpClient::new(
            &serve_single("400 Bad Request", "  plain failure  "),
            None,
        )
        .unwrap();
        assert_eq!(
            client.list().unwrap_err(),
            CheckpointClientError::Http { status: 400, message: "plain failure".to_owned() }
        );
    }

    #[test]
    fn reports_decode_error_on_malformed_json_body() {
        let client = CheckpointHttpClient::new(&serve_single("200 OK", "not json"), None).unwrap();
        assert!(matches!(client.list(), Err(CheckpointClientError::Decode(_))));
    }

    #[test]
    fn reports_transport_error_on_connection_refused() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let client = CheckpointHttpClient::new(&format!("http://{addr}"), None).unwrap();
        assert!(matches!(client.list(), Err(CheckpointClientError::Transport(_))));
    }
}
