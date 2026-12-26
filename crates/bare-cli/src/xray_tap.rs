//! Turns what an engine leaves in its `Tap` into the server's X-Ray events.
//!
//! A backend passes every event of a reply through `observe` and calls `token` once the text
//! of a token is out, so that the X-Ray shows the same text as the reply.

use std::cell::{Cell, RefCell};

use bare_model::xray::{Report, Source, Tap, Tracker};
use bare_server::xray::{TokenChannel, TokenSource, XrayToken};
use bare_server::StreamEvent;

type Emit<'a> = &'a mut dyn FnMut(StreamEvent) -> bool;

fn source(source: Source) -> TokenSource {
    match source {
        Source::Target => TokenSource::Target,
        Source::Dflash2 => TokenSource::Dflash2,
        Source::Dspark => TokenSource::Dspark,
        Source::Lookup => TokenSource::Lookup,
        Source::Mtp => TokenSource::Mtp,
        Source::Solospec => TokenSource::Solospec,
    }
}

/// Text of each token. The one that completes a character gets all of it.
#[derive(Default)]
struct Words(Vec<u32>);

impl Words {
    fn step(&mut self, id: u32, decode: &dyn Fn(&[u32]) -> Option<String>) -> String {
        self.0.push(id);
        let text = decode(&self.0).unwrap_or_default();
        // A character has at most four bytes.
        if text.ends_with('\u{fffd}') && self.0.len() < 4 {
            return String::new();
        }
        self.0.clear();
        text
    }
}

/// Text of token ids.
type Decode<'a> = Box<dyn Fn(&[u32]) -> Option<String> + Send + 'a>;

pub(crate) struct Tracer<'a> {
    tap: Tap,
    tracker: RefCell<Tracker<(String, TokenChannel)>>,
    decode: Decode<'a>,
    /// Text sent since the last token.
    text: RefCell<String>,
    channel: Cell<TokenChannel>,
    tool: RefCell<Words>,
}

impl<'a> Tracer<'a> {
    /// For one reply of an engine that uses `tap`.
    pub(crate) fn new(tap: &Tap, decode: impl Fn(&[u32]) -> Option<String> + Send + 'a) -> Self {
        Self::with(Tracker::new(tap.clone()), tap, decode)
    }

    /// For a decode loop without a drafter: every token is the target's own.
    pub(crate) fn plain(tap: &Tap, decode: impl Fn(&[u32]) -> Option<String> + Send + 'a) -> Self {
        Self::with(Tracker::plain(tap.clone()), tap, decode)
    }

    fn with(
        tracker: Tracker<(String, TokenChannel)>,
        tap: &Tap,
        decode: impl Fn(&[u32]) -> Option<String> + Send + 'a,
    ) -> Self {
        Self {
            tap: tap.clone(),
            tracker: RefCell::new(tracker),
            decode: Box::new(decode),
            text: RefCell::default(),
            channel: Cell::default(),
            tool: RefCell::default(),
        }
    }

    /// Notes the text of an event on its way to the client.
    pub(crate) fn observe(&self, event: &StreamEvent) {
        if !self.tap.active() {
            return;
        }
        let (text, channel) = match event {
            StreamEvent::Content(text) => (text, TokenChannel::Content),
            StreamEvent::Reasoning(text) => (text, TokenChannel::Reasoning),
            _ => return,
        };
        self.text.borrow_mut().push_str(text);
        self.channel.set(channel);
    }

    /// Shows a draft that waits for its verdict.
    pub(crate) fn poll(&self, event: Emit) {
        if self.tap.active() {
            self.tracker
                .borrow_mut()
                .poll(&mut |report| self.send(report, event));
        }
    }

    /// Attributes token `id`, whose text has been sent. `in_tool` if it belongs to a tool call,
    /// which clients only get as a whole.
    pub(crate) fn token(&self, id: u32, in_tool: bool, event: Emit) {
        let mut value = (String::new(), self.channel.get());
        if self.tap.active() {
            value.0 = std::mem::take(&mut *self.text.borrow_mut());
            if value.0.is_empty() && in_tool {
                value = (
                    self.tool.borrow_mut().step(id, &self.decode),
                    TokenChannel::ToolCall,
                );
            }
        } else {
            self.text.borrow_mut().clear();
        }
        // Without a watcher this only notes that the reply has started.
        self.tracker
            .borrow_mut()
            .token(id, value, &mut |report| self.send(report, event));
    }

    /// `token` for a callback that does not know the ID.
    pub(crate) fn emitted(&self, event: Emit) {
        if let Some(id) = self.tap.take_emitted() {
            self.token(id, false, event);
        }
    }

    /// Shows the tokens of a pass that the end of the reply cut short.
    pub(crate) fn finish(&self, event: Emit) {
        if self.tap.active() {
            self.tracker
                .borrow_mut()
                .finish(&mut |report| self.send(report, event));
        }
    }

    fn send(&self, report: Report<(String, TokenChannel)>, event: Emit) {
        // A client that left shows up at the next event of its own.
        event(match report {
            Report::Draft {
                round,
                source: from,
                ids,
            } => {
                let mut words = Words::default();
                StreamEvent::XrayDraft {
                    round,
                    source: source(from),
                    tokens: ids
                        .into_iter()
                        .map(|id| words.step(id, &self.decode))
                        .collect(),
                }
            }
            Report::Round {
                round,
                tokens,
                proposed,
                rejected,
                ms,
            } => StreamEvent::XrayRound {
                round,
                tokens: tokens
                    .into_iter()
                    .map(|((text, channel), from)| XrayToken {
                        text,
                        source: source(from),
                        channel,
                    })
                    .collect(),
                proposed,
                rejected_text: rejected.and_then(|id| (self.decode)(&[id])),
                round_ms: ms,
            },
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_model::xray::Proposal;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Token 100 is the first half of an "é" that 101 completes. Others are letters.
    fn decode(ids: &[u32]) -> Option<String> {
        Some(match ids {
            [100] => "\u{fffd}".into(),
            [100, 101] => "é".into(),
            ids => ids.iter().map(|&id| char::from(id as u8)).collect(),
        })
    }

    fn id(c: char) -> u32 {
        c as u32
    }

    #[test]
    fn rounds_carry_the_text_channel_and_rejection() {
        let tap = Tap::new(Arc::new(AtomicUsize::new(1)));
        let tracer = Tracer::new(&tap, decode);
        let mut out = Vec::new();
        let mut event = |ev: StreamEvent| {
            tracer.observe(&ev);
            out.push(ev);
            true
        };
        event(StreamEvent::Reasoning("a".into()));
        tracer.token(id('a'), false, &mut event);
        tap.publish(|| Proposal::chain(&[id('a'), id('b'), 100, 101, id('z')], Source::Dflash2));
        tracer.poll(&mut event);
        event(StreamEvent::Content("b".into()));
        tracer.token(id('b'), false, &mut event);
        tracer.token(100, true, &mut event);
        tracer.token(101, true, &mut event);
        event(StreamEvent::Content("c".into()));
        tracer.token(id('c'), false, &mut event);
        tracer.finish(&mut event);

        let drafts: Vec<_> = out
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::XrayDraft {
                    round,
                    source,
                    tokens,
                } => Some((*round, *source, tokens.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            drafts,
            [(
                1,
                TokenSource::Dflash2,
                ["b", "", "é", "z"].map(String::from).to_vec()
            )]
        );
        let StreamEvent::XrayRound {
            round: 1,
            tokens,
            proposed: 4,
            rejected_text,
            round_ms: Some(_),
        } = out.last().unwrap()
        else {
            panic!("{out:?}")
        };
        assert_eq!(rejected_text.as_deref(), Some("z"));
        let tokens: Vec<_> = tokens
            .iter()
            .map(|t| (t.text.as_str(), t.source, t.channel))
            .collect();
        assert_eq!(
            tokens,
            [
                ("b", TokenSource::Dflash2, TokenChannel::Content),
                ("", TokenSource::Dflash2, TokenChannel::ToolCall),
                ("é", TokenSource::Dflash2, TokenChannel::ToolCall),
                ("c", TokenSource::Target, TokenChannel::Content),
            ]
        );
    }

    #[test]
    fn nothing_is_decoded_or_sent_without_a_watcher() {
        let watchers = Arc::new(AtomicUsize::new(0));
        let tap = Tap::new(watchers.clone());
        let tracer = Tracer::plain(&tap, |_| panic!("decoded without a watcher"));
        let mut event = |_| panic!("sent without a watcher");
        tracer.observe(&StreamEvent::Content("x".into()));
        tracer.token(1, true, &mut event);
        tracer.poll(&mut event);
        tracer.finish(&mut event);
        assert!(tracer.text.borrow().is_empty());
        watchers.store(1, Ordering::Relaxed);
        let mut sent = 0;
        tracer.token(2, false, &mut |_| {
            sent += 1;
            true
        });
        assert_eq!(sent, 1);
    }
}
