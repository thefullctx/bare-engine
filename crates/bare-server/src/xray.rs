//! Live speculative-decoding provenance for `bare xray` (`GET /xray/v1/stream`).
//!
//! Backends report what a drafter proposed and what the target kept. The hub fans those
//! events out to a few watchers over bounded queues: a slow watcher loses events and never
//! delays decoding or an API stream. Without a watcher nothing is recorded or sent.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const XRAY_STREAM_PATH: &str = "/xray/v1/stream";
/// Streams that may be open at once. Each one holds a connection for as long as it is watched.
pub const MAX_XRAY_WATCHERS: usize = 8;
/// Events a watcher may fall behind before it loses some.
const QUEUE: usize = 256;

/// What produced a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    /// The model itself, not a proposal.
    Target,
    Dflash2,
    Dspark,
    /// Copied from earlier text.
    Lookup,
    Mtp,
    Solospec,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenChannel {
    #[default]
    Content,
    Reasoning,
    ToolCall,
}

/// One generated token. `text` is empty for control tokens and for the first bytes of a
/// character that a later token completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XrayToken {
    pub text: String,
    pub source: TokenSource,
    pub channel: TokenChannel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum XrayEvent {
    Hello {
        instance_id: String,
        model: String,
        gpu_power_mw: Option<u32>,
    },
    RequestStart {
        request_id: u64,
        lane: usize,
        model: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        ts_ms: u64,
    },
    Prefill {
        request_id: u64,
        lane: usize,
        tokens: usize,
        ts_ms: u64,
    },
    /// The primary chain of a proposal, before the target's verdict.
    Draft {
        request_id: u64,
        lane: usize,
        round: u64,
        source: TokenSource,
        tokens: Vec<String>,
        ts_ms: u64,
    },
    /// The tokens that one target pass produced.
    Round {
        request_id: u64,
        lane: usize,
        round: u64,
        tokens: Vec<XrayToken>,
        proposed: usize,
        rejected_text: Option<String>,
        round_ms: Option<f64>,
        gpu_power_mw: Option<u32>,
        ts_ms: u64,
    },
    RequestEnd {
        request_id: u64,
        lane: usize,
        finish_reason: String,
        completion_tokens: usize,
        decode_tok_s: Option<f64>,
        accepted_per_round: Option<f64>,
        accept_rate_pct: Option<f64>,
        ts_ms: u64,
    },
    Heartbeat {
        ts_ms: u64,
        gpu_power_mw: Option<u32>,
    },
}

type Subscribers = Arc<Mutex<Vec<(u64, mpsc::SyncSender<XrayEvent>)>>>;

/// Fans events out to the watchers of one server.
#[derive(Default)]
pub struct XrayHub {
    watchers: Arc<AtomicUsize>,
    next_request_id: AtomicU64,
    next_subscriber: AtomicU64,
    subscribers: Subscribers,
    traced: AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl XrayHub {
    pub fn new() -> Self {
        Self::default()
    }

    /// `None` if `MAX_XRAY_WATCHERS` streams are open.
    pub fn subscribe(&self) -> Option<XraySubscription> {
        self.watchers
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < MAX_XRAY_WATCHERS).then_some(n + 1)
            })
            .ok()?;
        let id = self.next_subscriber.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = mpsc::sync_channel(QUEUE);
        lock(&self.subscribers).push((id, sender));
        Some(XraySubscription {
            id,
            receiver,
            watchers: self.watchers.clone(),
            subscribers: self.subscribers.clone(),
        })
    }

    /// The watcher count, for engines that record nothing while it is zero.
    pub fn active_counter(&self) -> Arc<AtomicUsize> {
        self.watchers.clone()
    }

    pub fn has_watchers(&self) -> bool {
        self.watchers.load(Ordering::Relaxed) > 0
    }

    pub fn next_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Never blocks. A watcher whose queue is full misses the event.
    pub fn publish(&self, event: XrayEvent) {
        if !self.has_watchers() {
            return;
        }
        lock(&self.subscribers).retain(|(_, sender)| {
            !matches!(
                sender.try_send(event.clone()),
                Err(mpsc::TrySendError::Disconnected(_))
            )
        });
    }

    /// Whether the backend attributes its own tokens. See `InferenceBackend::reports_xray`.
    pub(crate) fn set_traced(&self, traced: bool) {
        self.traced.store(traced, Ordering::Relaxed);
    }

    pub(crate) fn traced(&self) -> bool {
        self.traced.load(Ordering::Relaxed)
    }
}

/// One watcher. Dropping it frees its place.
pub struct XraySubscription {
    id: u64,
    receiver: mpsc::Receiver<XrayEvent>,
    watchers: Arc<AtomicUsize>,
    subscribers: Subscribers,
}

impl XraySubscription {
    pub fn recv_timeout(&self, timeout: Duration) -> Result<XrayEvent, mpsc::RecvTimeoutError> {
        self.receiver.recv_timeout(timeout)
    }

    pub fn try_recv(&self) -> Result<XrayEvent, mpsc::TryRecvError> {
        self.receiver.try_recv()
    }
}

impl Drop for XraySubscription {
    fn drop(&mut self) {
        lock(&self.subscribers).retain(|(id, _)| *id != self.id);
        self.watchers.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        serve_connections, BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats,
        InferenceBackend, ServeConfig, StreamEvent,
    };
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::time::Instant;

    const WAIT: Duration = Duration::from_secs(10);

    fn token(text: &str, source: TokenSource) -> XrayToken {
        XrayToken {
            text: text.into(),
            source,
            channel: TokenChannel::Content,
        }
    }

    fn beat(ts_ms: u64) -> XrayEvent {
        XrayEvent::Heartbeat {
            ts_ms,
            gpu_power_mw: None,
        }
    }

    #[test]
    fn watchers_are_capped_and_their_places_reused() {
        let hub = XrayHub::new();
        assert!(!hub.has_watchers());
        let mut open: Vec<_> = (0..MAX_XRAY_WATCHERS)
            .map(|_| hub.subscribe().unwrap())
            .collect();
        assert!(hub.subscribe().is_none());
        assert_eq!(
            hub.active_counter().load(Ordering::Relaxed),
            MAX_XRAY_WATCHERS
        );
        open.pop();
        assert_eq!(lock(&hub.subscribers).len(), MAX_XRAY_WATCHERS - 1);
        open.push(hub.subscribe().unwrap());
        drop(open);
        assert!(!hub.has_watchers() && lock(&hub.subscribers).is_empty());
    }

    #[test]
    fn a_full_queue_drops_events_without_blocking_or_hurting_others() {
        let hub = XrayHub::new();
        let slow = hub.subscribe().unwrap();
        let started = Instant::now();
        for i in 0..QUEUE as u64 + 50 {
            hub.publish(beat(i));
        }
        assert!(started.elapsed() < Duration::from_secs(5));
        let fresh = hub.subscribe().unwrap();
        hub.publish(beat(9999));
        assert_eq!(fresh.try_recv().unwrap(), beat(9999));
        let kept: Vec<_> = std::iter::from_fn(|| slow.try_recv().ok()).collect();
        assert_eq!(kept, (0..QUEUE as u64).map(beat).collect::<Vec<_>>());
        // It is still subscribed.
        hub.publish(beat(1));
        assert_eq!(slow.try_recv().unwrap(), beat(1));
    }

    #[test]
    fn request_ids_grow_and_events_use_snake_case_tags() {
        let hub = XrayHub::new();
        assert!(hub.next_request_id() < hub.next_request_id());
        let round = XrayEvent::Round {
            request_id: 1,
            lane: 0,
            round: 2,
            tokens: vec![token("a", TokenSource::Dflash2)],
            proposed: 4,
            rejected_text: Some("b".into()),
            round_ms: None,
            gpu_power_mw: Some(5),
            ts_ms: 6,
        };
        let value = serde_json::to_value(&round).unwrap();
        assert_eq!(value["type"], "round");
        assert_eq!(
            value["tokens"][0],
            json!({"text":"a","source":"dflash2","channel":"content"})
        );
        assert_eq!(serde_json::from_value::<XrayEvent>(value).unwrap(), round);
        assert_eq!(
            serde_json::to_value(TokenChannel::ToolCall).unwrap(),
            "tool_call"
        );
        assert_eq!(
            serde_json::to_value(TokenSource::Solospec).unwrap(),
            "solospec"
        );
    }

    /// With `rounds`, a speculative backend. Otherwise one that only streams text.
    struct Script {
        rounds: bool,
        reports: bool,
    }

    impl InferenceBackend for Script {
        fn model_id(&self) -> &str {
            "script"
        }
        fn reports_xray(&self) -> bool {
            self.reports
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            event(StreamEvent::Start {
                prompt_tokens: 7,
                cached_tokens: 3,
            });
            event(StreamEvent::PrefillTokens(4));
            if self.rounds {
                assert!(event(StreamEvent::XrayDraft {
                    round: 1,
                    source: TokenSource::Lookup,
                    tokens: vec!["XRAYDRAFT".into()],
                }));
                assert!(event(StreamEvent::XrayRound {
                    round: 1,
                    tokens: vec![
                        token("XRAYTOKEN", TokenSource::Lookup),
                        token("!", TokenSource::Target)
                    ],
                    proposed: 3,
                    rejected_text: Some("XRAYREJECTED".into()),
                    round_ms: Some(1.5),
                }));
            }
            event(StreamEvent::Reasoning("think".into()));
            event(StreamEvent::Content(format!("echo {}", params.max_tokens)));
            Ok(GenerateStats {
                prompt_tokens: 7,
                completion_tokens: 2,
                finish_reason: "stop".into(),
                decode_tok_s: Some(50.0),
                accepted_per_round: Some(1.0),
                accept_rate_pct: Some(33.0),
                ..Default::default()
            })
        }
    }

    fn start(
        backend: impl BatchInferenceBackend + Send + 'static,
        api_key: Option<&str>,
    ) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let config = ServeConfig {
            api_key: api_key.map(str::to_owned),
            ..Default::default()
        };
        std::thread::spawn(move || {
            let connections =
                std::iter::from_fn(move || Some(listener.accept().map(|(stream, _)| stream)));
            serve_connections(connections, backend, config).unwrap();
        });
        addr
    }

    fn send(
        addr: SocketAddr,
        method: &str,
        path: &str,
        key: Option<&str>,
        body: &str,
    ) -> TcpStream {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(WAIT)).unwrap();
        let auth = key.map_or(String::new(), |key| {
            format!("Authorization: Bearer {key}\r\n")
        });
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        stream
    }

    fn read_all(mut stream: TcpStream) -> String {
        let mut text = String::new();
        stream.read_to_string(&mut text).unwrap();
        text
    }

    struct Watch(BufReader<TcpStream>);

    impl Watch {
        fn open(addr: SocketAddr, key: Option<&str>) -> (String, Self) {
            let mut reader = BufReader::new(send(addr, "GET", XRAY_STREAM_PATH, key, ""));
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(reader.read_line(&mut head).unwrap() > 0, "{head}");
            }
            (head, Self(reader))
        }
        fn next(&mut self) -> XrayEvent {
            loop {
                let mut line = String::new();
                assert!(self.0.read_line(&mut line).unwrap() > 0, "stream closed");
                if let Some(data) = line.strip_prefix("data: ") {
                    return serde_json::from_str(data).unwrap();
                }
            }
        }
        /// Events of one request, without heartbeats.
        fn request(&mut self) -> Vec<XrayEvent> {
            let mut events = Vec::new();
            while !matches!(events.last(), Some(XrayEvent::RequestEnd { .. })) {
                match self.next() {
                    XrayEvent::Heartbeat { .. } => {}
                    event => events.push(event),
                }
            }
            events
        }
    }

    fn chat(stream: bool) -> String {
        json!({"model":"script","messages":[{"role":"user","content":"hi"}],"stream":stream,"max_tokens":9}).to_string()
    }

    #[test]
    fn stream_needs_the_api_key() {
        let addr = start(
            Script {
                rounds: true,
                reports: true,
            },
            Some("secret"),
        );
        for key in [None, Some("wrong")] {
            let reply = read_all(send(addr, "GET", XRAY_STREAM_PATH, key, ""));
            assert!(reply.starts_with("HTTP/1.1 401"), "{reply}");
        }
        let (head, mut watch) = Watch::open(addr, Some("secret"));
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        for line in [
            "Content-Type: text/event-stream",
            "Cache-Control: no-store",
            "X-Accel-Buffering: no",
            "Connection: close",
        ] {
            assert!(head.contains(line), "{head}");
        }
        assert!(
            matches!(watch.next(), XrayEvent::Hello { model, instance_id, .. }
            if model == "script" && !instance_id.is_empty())
        );
        assert!(matches!(watch.next(), XrayEvent::Heartbeat { .. }));
    }

    #[test]
    fn ninth_watcher_is_refused_until_one_leaves() {
        let addr = start(
            Script {
                rounds: true,
                reports: true,
            },
            None,
        );
        let mut open: Vec<_> = (0..MAX_XRAY_WATCHERS)
            .map(|_| Watch::open(addr, None).1)
            .collect();
        let reply = read_all(send(addr, "GET", XRAY_STREAM_PATH, None, ""));
        assert!(
            reply.starts_with("HTTP/1.1 429") && reply.contains("\"error\""),
            "{reply}"
        );
        open.pop();
        let deadline = Instant::now() + WAIT;
        loop {
            let (head, watch) = Watch::open(addr, None);
            if head.starts_with("HTTP/1.1 200") {
                open.push(watch);
                break;
            }
            assert!(Instant::now() < deadline, "the place was not freed");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn speculative_requests_stream_their_rounds_once() {
        let addr = start(
            Script {
                rounds: true,
                reports: true,
            },
            None,
        );
        let (_, mut watch) = Watch::open(addr, None);
        watch.next();
        assert!(read_all(send(
            addr,
            "POST",
            "/v1/chat/completions",
            None,
            &chat(true)
        ))
        .contains("echo 9"));
        let events = watch.request();
        assert!(
            matches!(
                &events[..],
                [
                    XrayEvent::RequestStart {
                        prompt_tokens: 7,
                        cached_tokens: 3,
                        ..
                    },
                    XrayEvent::Prefill { tokens: 4, .. },
                    XrayEvent::Draft {
                        round: 1,
                        source: TokenSource::Lookup,
                        ..
                    },
                    XrayEvent::Round {
                        round: 1,
                        proposed: 3,
                        rejected_text: Some(_),
                        ..
                    },
                    XrayEvent::RequestEnd {
                        completion_tokens: 2,
                        accepted_per_round: Some(_),
                        ..
                    },
                ]
            ),
            "{events:?}"
        );
    }

    #[test]
    fn plain_backends_fall_back_to_target_rounds() {
        let addr = start(
            Script {
                rounds: false,
                reports: false,
            },
            None,
        );
        let (_, mut watch) = Watch::open(addr, None);
        watch.next();
        read_all(send(
            addr,
            "POST",
            "/v1/chat/completions",
            None,
            &chat(false),
        ));
        let rounds: Vec<_> = watch
            .request()
            .into_iter()
            .filter_map(|event| match event {
                XrayEvent::Round {
                    round,
                    tokens,
                    proposed,
                    ..
                } => Some((round, tokens, proposed)),
                _ => None,
            })
            .collect();
        let target = |text: &str, channel| {
            vec![XrayToken {
                text: text.into(),
                source: TokenSource::Target,
                channel,
            }]
        };
        assert_eq!(
            rounds,
            [
                (0, target("think", TokenChannel::Reasoning), 0),
                (1, target("echo 9", TokenChannel::Content), 0),
            ]
        );
    }

    #[test]
    fn backends_that_report_provenance_never_get_made_up_rounds() {
        let addr = start(
            Script {
                rounds: false,
                reports: true,
            },
            None,
        );
        let (_, mut watch) = Watch::open(addr, None);
        watch.next();
        read_all(send(
            addr,
            "POST",
            "/v1/chat/completions",
            None,
            &chat(false),
        ));
        assert!(!watch
            .request()
            .iter()
            .any(|event| matches!(event, XrayEvent::Round { .. })));
    }

    #[test]
    fn api_replies_carry_nothing_of_the_xray() {
        let addr = start(
            Script {
                rounds: true,
                reports: true,
            },
            None,
        );
        let bare = start(
            Script {
                rounds: false,
                reports: true,
            },
            None,
        );
        let (_, _watch) = Watch::open(addr, None);
        let completion = |stream| json!({"prompt":"hi","stream":stream,"max_tokens":9}).to_string();
        let responses = |stream| json!({"model":"script","input":"hi","stream":stream}).to_string();
        let messages = |stream| {
            json!({"model":"script","messages":[{"role":"user","content":"hi"}],"stream":stream,"max_tokens":9})
                .to_string()
        };
        type Body<'a> = &'a dyn Fn(bool) -> String;
        let routes: [(&str, Body); 4] = [
            ("/v1/chat/completions", &chat),
            ("/v1/completions", &completion),
            ("/v1/responses", &responses),
            ("/v1/messages", &messages),
        ];
        // The same shape of reply as without any X-Ray event: count SSE frames or JSON keys.
        let shape = |reply: &str| {
            let body = reply.split_once("\r\n\r\n").unwrap().1;
            match serde_json::from_str::<Value>(body) {
                Ok(value) => value
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>(),
                Err(_) => vec![body.matches("data: ").count().to_string()],
            }
        };
        for (path, body) in routes {
            for stream in [false, true] {
                let reply = read_all(send(addr, "POST", path, None, &body(stream)));
                assert!(
                    reply.starts_with("HTTP/1.1 200") && reply.contains("echo"),
                    "{path}: {reply}"
                );
                assert!(!reply.to_lowercase().contains("xray"), "{path}: {reply}");
                assert!(!reply.contains("rejected_text"), "{path}: {reply}");
                let plain = read_all(send(bare, "POST", path, None, &body(stream)));
                assert_eq!(shape(&reply), shape(&plain), "{path} stream={stream}");
            }
        }
    }

    #[test]
    fn requests_end_once_per_choice_even_if_nothing_finishes_them() {
        let metrics = Arc::new(crate::ServerMetrics::new());
        let watch = metrics.xray.subscribe().unwrap();
        let (job, _response) =
            BatchRequest::channel(GenerateParams::default(), 2, false, metrics.clone());
        for lane in 0..2 {
            job.event(
                lane,
                StreamEvent::Start {
                    prompt_tokens: 1,
                    cached_tokens: 0,
                },
            );
            job.event(
                lane,
                StreamEvent::Start {
                    prompt_tokens: 1,
                    cached_tokens: 0,
                },
            );
        }
        let done = Ok(GenerateStats::default());
        job.finish_telemetry(0, &done);
        job.finish(0, done);
        drop(job);
        let events: Vec<_> = std::iter::from_fn(|| watch.try_recv().ok()).collect();
        let starts = events
            .iter()
            .filter(|e| matches!(e, XrayEvent::RequestStart { .. }))
            .count();
        let ends: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                XrayEvent::RequestEnd {
                    lane,
                    finish_reason,
                    ..
                } => Some((*lane, finish_reason.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(starts, 2, "{events:?}");
        assert_eq!(ends, [(0, "stop"), (1, "cancelled")]);
    }

    #[test]
    fn a_late_watcher_still_learns_about_the_request() {
        let metrics = Arc::new(crate::ServerMetrics::new());
        let (job, _response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        job.event(
            0,
            StreamEvent::Start {
                prompt_tokens: 12,
                cached_tokens: 5,
            },
        );
        let watch = metrics.xray.subscribe().unwrap();
        job.event(0, StreamEvent::Content("late".into()));
        assert!(matches!(
            watch.try_recv().unwrap(),
            XrayEvent::RequestStart {
                prompt_tokens: 12,
                cached_tokens: 5,
                ..
            }
        ));
        assert!(matches!(
            watch.try_recv().unwrap(),
            XrayEvent::Prefill { tokens: 7, .. }
        ));
        assert!(matches!(watch.try_recv().unwrap(), XrayEvent::Round { .. }));
    }
}
