use super::*;
use ratatui::backend::TestBackend;
use ratatui::buffer::{Buffer, Cell};
use ratatui::style::Color;
use ratatui::Terminal;
use std::net::TcpListener;
use TokenSource::{Dflash2, Lookup, Mtp, Solospec, Target};

const A: &str = "http://127.0.0.1:8080";
const B: &str = "http://127.0.0.1:8082";

fn token(text: &str, source: TokenSource) -> XrayToken {
    XrayToken {
        text: text.into(),
        source,
        channel: TokenChannel::Content,
    }
}

fn thought(text: &str) -> XrayToken {
    XrayToken {
        channel: TokenChannel::Reasoning,
        ..token(text, Target)
    }
}

fn send(app: &mut App, url: &str, event: XrayEvent) -> bool {
    app.receive(Net::Event {
        url: url.into(),
        event,
    })
}

fn hello(app: &mut App, url: &str, model: &str) {
    let event = XrayEvent::Hello {
        instance_id: "i".into(),
        model: model.into(),
        gpu_power_mw: Some(40_000),
    };
    send(app, url, event);
}

fn start(app: &mut App, url: &str, request_id: u64, lane: usize) {
    let event = XrayEvent::RequestStart {
        request_id,
        lane,
        model: "m".into(),
        prompt_tokens: 4096,
        cached_tokens: 0,
        ts_ms: 0,
    };
    send(app, url, event);
}

fn draft(app: &mut App, url: &str, request_id: u64, words: &[&str]) -> bool {
    let tokens = words.iter().map(|word| word.to_string()).collect();
    send(
        app,
        url,
        XrayEvent::Draft {
            request_id,
            lane: 0,
            round: 1,
            source: Dflash2,
            tokens,
            ts_ms: 0,
        },
    )
}

fn round(
    app: &mut App,
    url: &str,
    (request_id, lane): (u64, usize),
    n: u64,
    tokens: Vec<XrayToken>,
    rejected: Option<&str>,
) {
    let event = XrayEvent::Round {
        request_id,
        lane,
        round: n,
        proposed: 7,
        tokens,
        rejected_text: rejected.map(str::to_owned),
        round_ms: Some(20.),
        gpu_power_mw: Some(50_000),
        ts_ms: 1000 + n * 100,
    };
    send(app, url, event);
}

fn end(app: &mut App, url: &str, request_id: u64) {
    let event = XrayEvent::RequestEnd {
        request_id,
        lane: 0,
        finish_reason: "stop".into(),
        completion_tokens: 5,
        decode_tok_s: Some(100.),
        accepted_per_round: None,
        accept_rate_pct: None,
        ts_ms: 9000,
    };
    send(app, url, event);
}

fn app(theme: ThemeName) -> App {
    let mut app = App::new(Ink::test(theme));
    hello(&mut app, A, "/models/Muse-Test");
    app
}

/// A finished reply: "Once upon | a time" with a rejected "midnight".
fn told(theme: ThemeName) -> App {
    let mut app = app(theme);
    start(&mut app, A, 1, 0);
    round(&mut app, A, (1, 0), 0, vec![token("Once", Target)], None);
    draft(&mut app, A, 1, &[" upon", " a", " midnight", " dreary"]);
    let tokens = vec![
        token(" upon", Dflash2),
        token(" a", Lookup),
        token(" time", Target),
    ];
    round(&mut app, A, (1, 0), 1, tokens, Some(" midnight"));
    end(&mut app, A, 1);
    app
}

fn render_at(app: &mut App, w: u16, h: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|frame| draw(frame, app)).unwrap();
    terminal.backend().buffer().clone()
}

fn render(app: &mut App) -> Buffer {
    render_at(app, 120, 20)
}

fn text(buffer: &Buffer) -> String {
    let width = usize::from(buffer.area.width);
    let rows = buffer.content.chunks(width);
    rows.map(|row| {
        row.iter()
            .map(Cell::symbol)
            .collect::<String>()
            .trim_end()
            .to_owned()
            + "\n"
    })
    .collect()
}

/// The first cell of `needle` on screen.
fn cell<'a>(buffer: &'a Buffer, needle: &str) -> &'a Cell {
    let width = usize::from(buffer.area.width);
    let needle: Vec<String> = needle.chars().map(String::from).collect();
    let at = buffer
        .content
        .windows(needle.len())
        .enumerate()
        .position(|(i, cells)| {
            i % width + needle.len() <= width
                && cells
                    .iter()
                    .zip(&needle)
                    .all(|(cell, c)| cell.symbol() == c)
        });
    &buffer.content[at.unwrap_or_else(|| panic!("{needle:?} is not in\n{}", text(buffer)))]
}

fn key(app: &mut App, keys: &str) {
    keys.chars().for_each(|c| {
        app.key(KeyCode::Char(c));
    });
}

fn after(app: &mut App, ms: u64) {
    app.tick(app.now + Duration::from_millis(ms));
}

#[test]
fn options_take_url_key_and_colour() {
    let args = |args: &[&str]| args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    let options = parse_options(&args(&["--url", B, "--api-key", "k", "--no-color"]))
        .unwrap()
        .unwrap();
    assert_eq!(
        options,
        Options {
            url: Some(B.into()),
            api_key: Some("k".into()),
            color: false
        }
    );
    assert!(parse_options(&args(&["model"]))
        .unwrap_err()
        .contains("bare xray"));
    assert!(parse_options(&args(&["--url"])).is_err());
}

#[test]
fn idle_screen_lists_servers() {
    let mut app = App::new(Ink::test(ThemeName::Dark));
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("Looking for bare servers") && screen.contains("searching"),
        "{screen}"
    );
    app.receive(Net::Found {
        url: B.into(),
        model: Some("Qwen".into()),
    });
    hello(&mut app, A, "/models/Muse-Test");
    app.receive(Net::Lost {
        url: B.into(),
        error: "connection refused".into(),
    });
    app.show(0);
    let screen = text(&render(&mut app));
    for part in [
        "BARE · Muse-Test",
        "● listening",
        "[X-RAY]",
        "[AUTO]",
        "Listening. Send a request",
        "127.0.0.1:8080",
        "ready",
        "Qwen",
        "connection refused",
        "no tokens yet",
        "q quit",
    ] {
        assert!(screen.contains(part), "{part}\n{screen}");
    }
    app.show(1);
    assert!(text(&render(&mut app)).contains("disconnected"));
}

#[test]
fn prefill_shows_a_bar() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    send(
        &mut app,
        A,
        XrayEvent::Prefill {
            request_id: 1,
            lane: 0,
            tokens: 1420,
            ts_ms: 1,
        },
    );
    let buffer = render(&mut app);
    let screen = text(&buffer);
    assert!(
        screen.contains("prefilling 1,420 / 4,096 tok") && screen.contains("◐ prefilling"),
        "{screen}"
    );
    let accent = cell(&buffer, "BARE").modifier; // keeps the helper honest
    assert!(accent.contains(Modifier::BOLD));
    let bar: Vec<_> = buffer
        .content
        .iter()
        .filter(|cell| cell.symbol() == "━")
        .map(|cell| cell.fg)
        .collect();
    let done = bar
        .iter()
        .filter(|&&fg| fg == Color::Rgb(34, 211, 238))
        .count();
    assert_eq!((done, bar.len()), (60 * 1420 / 4096, 60));
}

#[test]
fn tokens_have_the_colour_of_their_source() {
    let cases = [
        (
            ThemeName::Dark,
            [
                (244, 244, 241),
                (34, 211, 238),
                (52, 211, 153),
                (192, 132, 252),
            ],
        ),
        (
            ThemeName::Light,
            [(18, 22, 26), (8, 141, 167), (16, 138, 92), (124, 58, 237)],
        ),
    ];
    for (theme, [target, dflash, lookup, violet]) in cases {
        let mut app = app(theme);
        start(&mut app, A, 1, 0);
        let sources = [
            ("tgt", Target, target),
            ("dfl", Dflash2, dflash),
            ("dsp", TokenSource::Dspark, dflash),
            ("lkp", Lookup, lookup),
            ("mtp", Mtp, violet),
            ("slo", Solospec, violet),
        ];
        let tokens = sources
            .iter()
            .map(|&(text, source, _)| token(text, source))
            .collect();
        round(&mut app, A, (1, 0), 0, tokens, None);
        let buffer = render(&mut app);
        for (text, _, (r, g, b)) in sources {
            assert_eq!(cell(&buffer, text).fg, Color::Rgb(r, g, b), "{text}");
        }
        assert!(text(&buffer).contains("● live"));
    }
    // 256-colour terminals get the nearest index.
    let ink = Ink {
        depth: theme::Depth::Ansi256,
        ..Ink::test(ThemeName::Dark)
    };
    assert!(matches!(
        source_style(&ink, Lookup).fg,
        Some(Color::Indexed(_))
    ));
}

#[test]
fn drafts_wait_behind_the_cursor_and_bursts_glow() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    round(&mut app, A, (1, 0), 0, vec![token("Once", Target)], None);
    assert!(
        draft(&mut app, A, 1, &[" upon", " a"]),
        "a visible draft asks for a frame"
    );
    let buffer = render(&mut app);
    assert!(text(&buffer).contains("Once▌ upon a"), "{}", text(&buffer));
    let ghost = cell(&buffer, "upon");
    assert_eq!(ghost.fg, Color::Rgb(157, 165, 175));
    assert!(ghost.modifier.contains(Modifier::ITALIC | Modifier::DIM));
    assert!(cell(&buffer, "Once").modifier.contains(Modifier::BOLD) && app.animated());
    after(&mut app, 300);
    assert!(!cell(&render(&mut app), "Once")
        .modifier
        .contains(Modifier::BOLD));
    round(
        &mut app,
        A,
        (1, 0),
        1,
        vec![token(" upon", Dflash2), token(" the", Target)],
        Some(" a"),
    );
    let screen = text(&render(&mut app));
    assert!(screen.contains("Once upon the▌\n"), "{screen}");
}

#[test]
fn engine_strip_sums_up_the_reply() {
    let mut app = told(ThemeName::Dark);
    let buffer = render(&mut app);
    let screen = text(&buffer);
    for part in [
        "ROUND #1  [✓] [✓] [✗] [✦ TARGET]  +3 tokens in 1 pass · override: midnight → time",
        "100.0 tok/s │ 2.0 tok/pass │ 50 W · 2.00 tok/J",
        "● DFlash-2 25% · ● Lookup 25% · ● Target 50%",
        "r replay",
    ] {
        assert!(screen.contains(part), "{part}\n{screen}");
    }
    assert!(!screen.contains("MTP") && !screen.contains("DSpark"));
    let rejected = cell(&buffer, "midnight");
    assert_eq!(rejected.fg, Color::Rgb(245, 184, 61));
    assert!(rejected.modifier.contains(Modifier::CROSSED_OUT));

    start(&mut app, A, 2, 0);
    round(&mut app, A, (2, 0), 1, vec![token("x", Lookup); 8], None);
    assert!(text(&render(&mut app)).contains("+8+ tokens in 1 pass"));
    // No rejection is made up.
    assert!(!text(&render(&mut app)).contains("override"));
}

#[test]
fn shares_add_up() {
    assert_eq!(shares(&[1, 0, 0, 0, 1, 1], 100).iter().sum::<usize>(), 100);
    assert_eq!(shares(&[0; 6], 100), [0; 6]);
    assert_eq!(shares(&[3, 0, 0, 0, 0, 1], 100), [75, 0, 0, 0, 0, 25]);
}

#[test]
fn live_speed_covers_the_last_two_seconds() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    for n in 0..50 {
        round(
            &mut app,
            A,
            (1, 0),
            n,
            vec![token("a", Dflash2), token("b", Target)],
            None,
        );
    }
    // Two tokens every 100 ms.
    assert_eq!(app.turn().unwrap().tok_s(), Some(20.));
}

#[test]
fn lanes_switch_and_do_not_mix() {
    let mut app = app(ThemeName::Dark);
    for lane in 0..2 {
        start(&mut app, A, 1, lane);
    }
    round(
        &mut app,
        A,
        (1, 0),
        0,
        vec![token("first lane", Target)],
        None,
    );
    round(
        &mut app,
        A,
        (1, 1),
        0,
        vec![token("second lane", Target)],
        None,
    );
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("first lane") && screen.contains("[lane 1/2]"),
        "{screen}"
    );
    key(&mut app, "l");
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("second lane") && !screen.contains("first lane"),
        "{screen}"
    );
    assert!(screen.contains("[lane 2/2]"));
    end(&mut app, A, 1);
    assert!(text(&render(&mut app)).contains("second lane"));
    key(&mut app, "l");
    assert!(text(&render(&mut app)).contains("only one lane is active"));
}

#[test]
fn auto_follows_the_server_that_generates_until_pinned() {
    let mut app = app(ThemeName::Dark);
    hello(&mut app, B, "Qwen");
    assert_eq!(app.focus, 0);
    start(&mut app, B, 1, 0);
    assert_eq!(app.focus, 1);
    app.key(KeyCode::Left);
    assert!(app.focus == 0 && !app.auto);
    assert!(!text(&render(&mut app)).contains("[AUTO]"));
    start(&mut app, B, 2, 0);
    assert_eq!(app.focus, 0);
    key(&mut app, "a");
    assert!(app.focus == 1 && app.auto);
    key(&mut app, "1");
    assert_eq!(app.focus, 0);
    key(&mut app, "m");
    assert_eq!(app.focus, 1);
    key(&mut app, "9");
    assert_eq!(app.focus, 1);
    // A server found later sorts by port, and the screen stays where it was.
    hello(&mut app, "http://127.0.0.1:8081", "New");
    assert_eq!(app.server().unwrap().url, B);
}

#[test]
fn a_lost_connection_ends_the_replies() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    round(&mut app, A, (1, 0), 0, vec![token("half", Target)], None);
    app.receive(Net::Lost {
        url: A.into(),
        error: "reset".into(),
    });
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("half") && screen.contains("○ disconnected"),
        "{screen}"
    );
    hello(&mut app, A, "Muse");
    // Rounds of a request whose start was missed still show.
    round(&mut app, A, (7, 0), 40, vec![token("late", Target)], None);
    assert!(text(&render(&mut app)).contains("late"));
}

#[test]
fn thinking_can_be_hidden() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    round(
        &mut app,
        A,
        (1, 0),
        0,
        vec![thought("hmm"), token("answer", Target)],
        None,
    );
    let buffer = render(&mut app);
    assert!(cell(&buffer, "hmm").modifier.contains(Modifier::DIM));
    assert!(!cell(&buffer, "answer").modifier.contains(Modifier::DIM));
    key(&mut app, "h");
    let screen = text(&render(&mut app));
    assert!(
        !screen.contains("hmm")
            && screen.contains("(thinking hidden)")
            && screen.contains("answer")
    );
    key(&mut app, "h");
    assert!(text(&render(&mut app)).contains("hmm"));
}

#[test]
fn replay_drafts_verifies_and_commits() {
    let mut app = told(ThemeName::Dark);
    after(&mut app, 1000);
    key(&mut app, "r");
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("▶ REPLAY 0.25x") && screen.contains("DRAFT"),
        "{screen}"
    );
    key(&mut app, " ");
    // Round 0 has no draft. Its last beat commits "Once".
    for _ in 0..3 {
        app.key(KeyCode::Right);
    }
    assert!(text(&render(&mut app)).contains("BARE  Once▌\n"));

    app.key(KeyCode::Right);
    let buffer = render(&mut app);
    let screen = text(&buffer);
    assert!(screen.contains("Once▌ upon a midnight dreary"), "{screen}");
    assert!(
        screen.contains("ROUND #1  DRAFT   [ ] [ ] [ ]  7 proposed"),
        "{screen}"
    );
    assert!(cell(&buffer, "upon").modifier.contains(Modifier::ITALIC));

    app.key(KeyCode::Right);
    let buffer = render(&mut app);
    let screen = text(&buffer);
    assert!(screen.contains("Once upon a▌ midnight dreary"), "{screen}");
    assert!(screen.contains("VERIFY  [✓] [✓] [✗]"), "{screen}");
    assert_eq!(cell(&buffer, "upon").fg, Color::Rgb(34, 211, 238));
    assert!(cell(&buffer, "midnight")
        .modifier
        .contains(Modifier::CROSSED_OUT));
    assert!(cell(&buffer, "dreary").modifier.contains(Modifier::ITALIC));

    // The verdict falls one proposal at a time.
    let replay = app.replay.as_mut().unwrap();
    replay.progress = 0.3;
    assert!(text(&render(&mut app)).contains("VERIFY  [✓] [ ] [ ]"));
    let replay = app.replay.as_mut().unwrap();
    (replay.beat, replay.progress) = (Beat::Commit, 0.1);
    let buffer = render(&mut app);
    assert!(
        text(&buffer).contains("Once upon a midnight →  time"),
        "{}",
        text(&buffer)
    );

    app.replay.as_mut().unwrap().progress = 1.;
    let screen = text(&render(&mut app));
    assert!(
        screen.contains("Once upon a time▌") && screen.contains("[✦ TARGET]"),
        "{screen}"
    );
    assert!(screen.contains("■ REPLAY"));
    app.key(KeyCode::Esc);
    assert!(app.replay.is_none() && text(&render(&mut app)).contains("● listening"));
}

#[test]
fn replay_pauses_steps_and_changes_speed() {
    let mut app = told(ThemeName::Dark);
    key(&mut app, "r");
    let place = |app: &App| {
        let replay = app.replay.as_ref().unwrap();
        (replay.at, replay.beat)
    };
    // A beat takes 0.4 s at 0.25x.
    after(&mut app, 450);
    assert_eq!(place(&app), (0, Beat::Verify));
    key(&mut app, " ");
    after(&mut app, 60_000);
    assert_eq!(place(&app), (0, Beat::Verify));
    assert!(text(&render(&mut app)).contains("⏸ REPLAY"));
    app.key(KeyCode::Left);
    assert_eq!(place(&app), (0, Beat::Draft));
    for _ in 0..3 {
        app.key(KeyCode::Right);
    }
    assert_eq!(place(&app), (1, Beat::Draft));
    app.key(KeyCode::Left);
    assert_eq!(place(&app), (0, Beat::Commit));
    key(&mut app, "+++");
    assert!(text(&render(&mut app)).contains("REPLAY 1x"));
    key(&mut app, "-----");
    assert!(text(&render(&mut app)).contains("REPLAY 0.1x"));
    key(&mut app, " ");
    after(&mut app, 60_000);
    assert!(app.replay.as_ref().unwrap().finished() && !app.animated());
    // Live events go on in the background without taking the screen.
    start(&mut app, A, 2, 0);
    round(&mut app, A, (2, 0), 0, vec![token("news", Target)], None);
    assert!(!text(&render(&mut app)).contains("news"));
    key(&mut app, " ");
    assert_eq!(place(&app), (0, Beat::Draft));
    key(&mut app, "r");
    assert!(text(&render(&mut app)).contains("news"));
}

#[test]
fn replay_needs_a_finished_reply_and_records_a_bounded_number_of_rounds() {
    let mut app = app(ThemeName::Dark);
    key(&mut app, "r");
    assert!(app.replay.is_none() && text(&render(&mut app)).contains("no finished reply"));
    start(&mut app, A, 1, 0);
    for n in 0..RECORD as u64 + 5 {
        round(&mut app, A, (1, 0), n, vec![token("a ", Target)], None);
    }
    end(&mut app, A, 1);
    key(&mut app, "r");
    let rounds = &app.replay.as_ref().unwrap().rounds;
    assert_eq!((rounds.len(), rounds[0].round), (RECORD, 5));
}

#[test]
fn without_colour_nothing_is_styled_but_the_verdicts_stay_readable() {
    let mut app = told(ThemeName::Dark);
    app.ink = Ink {
        color: false,
        ..app.ink
    };
    let buffer = render(&mut app);
    assert!(
        text(&buffer).contains("override: ~~midnight~~ → time"),
        "{}",
        text(&buffer)
    );
    let plain = |cell: &Cell| {
        cell.fg == Color::Reset
            && cell.bg == Color::Reset
            && (cell.modifier - Modifier::BOLD).is_empty()
    };
    assert!(buffer.content.iter().all(plain));
}

#[test]
fn text_wraps_and_scrolls_without_jumping() {
    let mut app = app(ThemeName::Dark);
    start(&mut app, A, 1, 0);
    for n in 0..60 {
        round(
            &mut app,
            A,
            (1, 0),
            n,
            vec![token(&format!("line {n}\n"), Target)],
            None,
        );
    }
    assert!(text(&render(&mut app)).contains("line 59"));
    app.key(KeyCode::PageUp);
    let before = text(&render(&mut app));
    assert!(
        !before.contains("line 59") && before.contains("line 40"),
        "{before}"
    );
    let body = |screen: &str| {
        screen
            .lines()
            .filter(|line| line.contains("line "))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    round(
        &mut app,
        A,
        (1, 0),
        60,
        vec![token("line 60\n", Target)],
        None,
    );
    assert_eq!(body(&text(&render(&mut app))), body(&before));
    app.key(KeyCode::PageDown);
    assert!(text(&render(&mut app)).contains("line 60"));

    let lines = |text: &str, max| {
        let mut wrap = Wrap::new(max);
        wrap.push(text, Style::default());
        let join = |runs: Runs| runs.0.into_iter().map(|(text, _)| text).collect::<String>();
        wrap.runs().into_iter().map(join).collect::<Vec<_>>()
    };
    assert_eq!(
        lines("the quick brown fox", 10),
        ["the quick ", "brown fox"]
    );
    assert_eq!(lines("abcdefghij\u{1b}kl", 4), ["abcd", "efgh", "ijkl"]);
    assert_eq!(lines("漢字漢字", 5), ["漢字", "漢字"]);
}

#[test]
fn any_size_of_terminal_is_fine() {
    for (w, h) in [(1, 1), (5, 3), (20, 6), (40, 9), (80, 24), (250, 70)] {
        let mut idle = app(ThemeName::Light);
        render_at(&mut idle, w, h);
        start(&mut idle, A, 1, 0);
        render_at(&mut idle, w, h);
        let mut app = told(ThemeName::Light);
        render_at(&mut app, w, h);
        key(&mut app, "r");
        for _ in 0..8 {
            after(&mut app, 150);
            render_at(&mut app, w, h);
        }
        app.scroll_by(500);
        render_at(&mut app, w, h);
    }
}

#[test]
fn only_a_seen_draft_asks_for_a_frame() {
    let mut app = told(ThemeName::Dark);
    hello(&mut app, B, "Qwen");
    key(&mut app, "1");
    start(&mut app, B, 1, 0);
    assert!(!draft(&mut app, B, 1, &["x"]));
    start(&mut app, A, 2, 0);
    assert!(draft(&mut app, A, 2, &["x"]));
    key(&mut app, "r");
    assert!(!draft(&mut app, A, 2, &["x"]));
}

#[test]
fn the_reader_sends_the_key_and_explains_failures() {
    let serve = |reply: &'static str| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                reader.read_line(&mut request).unwrap();
            }
            stream.write_all(reply.as_bytes()).unwrap();
            request
        });
        let (out, events) = mpsc::channel();
        let error = read_stream(&url, Some("k"), &out).unwrap_err().unwrap();
        drop(out);
        (server.join().unwrap(), events.into_iter().count(), error)
    };
    let (request, events, error) = serve(concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
        "data: {\"type\":\"heartbeat\",\"ts_ms\":1,\"gpu_power_mw\":null}\n\n",
        "data: {\"type\":\"from_the_future\"}\n\n",
        "data: {\"type\":\"heartbeat\",\"ts_ms\":2,\"gpu_power_mw\":7}\n\n",
    ));
    assert!(request.starts_with("GET /xray/v1/stream HTTP/1.1\r\n"));
    assert!(request.contains("Authorization: Bearer k\r\n"));
    assert_eq!(
        (events, error.as_str()),
        (2, "the server closed the stream")
    );
    for (status, part) in [
        ("401 Unauthorized", "API key"),
        ("404 Not Found", "too old"),
        ("429 Too Many", "too many"),
    ] {
        let reply: &'static str = format!("HTTP/1.1 {status}\r\n\r\n").leak();
        let (_, events, error) = serve(reply);
        assert!(events == 0 && error.contains(part), "{error}");
    }
}
