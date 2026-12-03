//! Documentation for commands, shown on hover when a client opts in with
//! `server.hover.commandDocs`.
//!
//! A command name that is not a shell function gets bash's `help` text when
//! it is a bash builtin in a bash or POSIX sh document, and otherwise its
//! `man` page. Builtins in zsh and mksh documents get nothing: the bash text
//! and the man page of the external command of the same name (`echo`,
//! `test`, ...) would both describe a different command.
//!
//! Commands run without a shell, with the name as a separate argument, and
//! only for plain command names. Results are cached for the life of the
//! server, including missing pages.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use rustc_hash::{FxHashMap, FxHashSet};
use shuck_semantic::ShellDialect;

/// Lines of text shown; the rest is one `help` or `man` away.
const MAX_LINES: usize = 40;
/// Longest wait for `bash` or `man`.
const TIMEOUT: Duration = Duration::from_secs(3);
/// Output read from `bash` or `man`; the rest is discarded.
const MAX_OUTPUT_BYTES: usize = 256 * 1024;
/// Width `man` formats for, which hover popups show without wrapping.
const MAN_WIDTH: &str = "80";

/// Where a command's documentation came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DocsSource {
    /// `help NAME` from bash.
    Help,
    /// `man NAME`.
    Man,
}

/// Documentation text for one command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CommandDocs {
    pub(crate) source: DocsSource,
    pub(crate) text: Arc<str>,
}

/// A process run for a lookup, so tests can answer without `bash` or `man`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Query<'a> {
    /// Names of bash's builtins (`compgen -b`).
    Builtins,
    /// `help NAME` from bash.
    Help(&'a str),
    /// `man NAME`.
    Man(&'a str),
}

/// Documentation for `name` in a document of `dialect`, cached.
pub(crate) fn lookup(name: &str, dialect: ShellDialect) -> Option<CommandDocs> {
    type Cache = Mutex<FxHashMap<(bool, String), Option<CommandDocs>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    static BUILTINS: OnceLock<FxHashSet<String>> = OnceLock::new();

    if !is_documentable(name) {
        return None;
    }
    let builtins = BUILTINS.get_or_init(|| parse_builtins(run(&Query::Builtins).as_deref()));
    // The answer depends only on whether builtins get bash's help text.
    let key = (bash_builtins_apply(dialect), name.to_owned());
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(hit) = cache.lock().ok()?.get(&key) {
        return hit.clone();
    }
    let docs = lookup_in(name, dialect, builtins, &run);
    cache.lock().ok()?.insert(key, docs.clone());
    docs
}

/// [`lookup`] without the cache, with `builtins` known and processes run by
/// `run`.
pub(crate) fn lookup_in(
    name: &str,
    dialect: ShellDialect,
    builtins: &FxHashSet<String>,
    run: &dyn Fn(&Query<'_>) -> Option<String>,
) -> Option<CommandDocs> {
    if !is_documentable(name) {
        return None;
    }
    let (source, raw) = if builtins.contains(name) {
        if !bash_builtins_apply(dialect) {
            return None;
        }
        (DocsSource::Help, run(&Query::Help(name))?)
    } else {
        (DocsSource::Man, run(&Query::Man(name))?)
    };
    let text = clean(&raw, source)?;
    Some(CommandDocs {
        source,
        text: Arc::from(text),
    })
}

/// The builtin names in `compgen -b` output.
pub(crate) fn parse_builtins(output: Option<&str>) -> FxHashSet<String> {
    output
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

fn bash_builtins_apply(dialect: ShellDialect) -> bool {
    matches!(dialect, ShellDialect::Bash | ShellDialect::Posix)
}

/// Whether `name` is a plain command name worth asking `help` or `man`
/// about: no paths, nothing an option parser could take for a flag, and not
/// a bare man section number.
pub(crate) fn is_documentable(name: &str) -> bool {
    if matches!(name, "." | ":" | "[") {
        return true;
    }
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with(['-', '.', '+'])
        && !name.bytes().all(|byte| byte.is_ascii_digit())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'+'))
}

/// Text fit for a hover: formatting codes removed, the man page's title line
/// and runs of blank lines dropped, cut to [`MAX_LINES`].
pub(crate) fn clean(raw: &str, source: DocsSource) -> Option<String> {
    let mut lines: Vec<String> = Vec::new();
    for line in raw.lines() {
        let line = strip_formatting(line);
        let line = line.trim_end();
        if line.is_empty() && lines.last().is_none_or(String::is_empty) {
            continue;
        }
        lines.push(line.to_owned());
    }
    if source == DocsSource::Man && lines.first().is_some_and(|line| is_man_title(line)) {
        lines.remove(0);
        while lines.first().is_some_and(String::is_empty) {
            lines.remove(0);
        }
    }
    let truncated = lines.len() > MAX_LINES;
    lines.truncate(MAX_LINES);
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    if lines.is_empty() {
        return None;
    }
    let mut text = lines.join("\n");
    if truncated {
        text.push_str("\n…");
    }
    Some(text)
}

/// A man page's first line, such as `CP(1)   User Commands   CP(1)`.
fn is_man_title(line: &str) -> bool {
    let words: Vec<&str> = line.split_whitespace().collect();
    match (words.first(), words.last()) {
        (Some(first), Some(last)) => {
            words.len() >= 2 && first == last && first.contains('(') && first.ends_with(')')
        }
        _ => false,
    }
}

/// `line` without backspace overstrikes (bold, underline) or ANSI escape
/// sequences, which some `man` implementations emit even into a pipe.
fn strip_formatting(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{8}' => {
                out.pop();
            }
            '\u{1b}' => {
                if chars.peek() == Some(&'[') {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
            }
            c => out.push(c),
        }
    }
    out
}

fn run(query: &Query<'_>) -> Option<String> {
    let mut command = match query {
        Query::Builtins => bash(&["compgen -b"]),
        Query::Help(name) => bash(&["help -- \"$1\"", "bash", name]),
        Query::Man(name) => {
            let mut command = Command::new("man");
            command
                .args(["-P", "cat", name])
                .env("MANWIDTH", MAN_WIDTH)
                .env("GROFF_NO_SGR", "1")
                .env_remove("MANOPT")
                .env_remove("MANPAGER")
                .env_remove("PAGER")
                .env_remove("MAN_KEEP_FORMATTING");
            command
        }
    };
    capture(&mut command)
}

/// `bash -c SCRIPT ARGS...` without startup files.
fn bash(script_and_args: &[&str]) -> Command {
    let mut command = Command::new("bash");
    command
        .args(["--noprofile", "--norc", "-c"])
        .args(script_and_args)
        .env_remove("BASH_ENV")
        .env_remove("ENV");
    command
}

/// Standard output of `command` when it succeeds within [`TIMEOUT`].
fn capture(command: &mut Command) -> Option<String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut kept = Vec::new();
        let mut chunk = [0_u8; 8192];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    let room = MAX_OUTPUT_BYTES.saturating_sub(kept.len());
                    kept.extend_from_slice(&chunk[..read.min(room)]);
                }
            }
        }
        kept
    });
    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let output = reader.join().ok()?;
    status
        .success()
        .then(|| String::from_utf8_lossy(&output).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builtins() -> FxHashSet<String> {
        parse_builtins(Some("echo\ntest\n[\n.\nread\n"))
    }

    fn fake(query: &Query<'_>) -> Option<String> {
        match query {
            Query::Builtins => None,
            Query::Help("echo") => {
                Some("echo: echo [-neE] [arg ...]\n    Write arguments.\n".into())
            }
            Query::Man("cp") => Some(
                "CP(1)       User Commands       CP(1)\n\nNAME\n       cp - copy files\n".into(),
            ),
            _ => None,
        }
    }

    #[test]
    fn builtins_get_bash_help_in_bash_and_sh_documents_only() {
        let builtins = builtins();
        for dialect in [ShellDialect::Bash, ShellDialect::Posix] {
            let docs = lookup_in("echo", dialect, &builtins, &fake).expect("bash help");
            assert_eq!(docs.source, DocsSource::Help);
            assert!(docs.text.starts_with("echo: echo [-neE]"));
        }
        for dialect in [ShellDialect::Zsh, ShellDialect::Mksh] {
            assert_eq!(lookup_in("echo", dialect, &builtins, &fake), None);
        }
    }

    #[test]
    fn other_commands_get_their_man_page_without_its_title_line() {
        let docs = lookup_in("cp", ShellDialect::Zsh, &builtins(), &fake).expect("man page");
        assert_eq!(docs.source, DocsSource::Man);
        assert_eq!(&*docs.text, "NAME\n       cp - copy files");
    }

    #[test]
    fn missing_pages_and_unusual_names_have_no_docs() {
        let asked = std::cell::RefCell::new(Vec::new());
        let recording = |query: &Query<'_>| {
            asked.borrow_mut().push(format!("{query:?}"));
            None
        };
        let builtins = builtins();
        assert_eq!(
            lookup_in("nosuchcommand", ShellDialect::Bash, &builtins, &recording),
            None
        );
        for name in [
            "",
            "-k",
            "--help",
            "./run.sh",
            "/usr/bin/env",
            "../x",
            "1",
            "a b",
            "$cmd",
            "+x",
        ] {
            assert_eq!(
                lookup_in(name, ShellDialect::Bash, &builtins, &recording),
                None,
                "{name}"
            );
        }
        assert_eq!(*asked.borrow(), vec!["Man(\"nosuchcommand\")".to_owned()]);
    }

    #[test]
    fn special_builtin_names_are_documentable() {
        for name in [
            ".",
            ":",
            "[",
            "git-upload-pack",
            "python3.12",
            "c++",
            "my_tool",
        ] {
            assert!(is_documentable(name), "{name}");
        }
    }

    #[test]
    fn formatting_codes_and_extra_blank_lines_are_removed() {
        let raw = "N\u{8}NA\u{8}AM\u{8}ME\u{8}E\n\n\n       _\u{8}f_\u{8}i_\u{8}l_\u{8}e  \u{1b}[1mbold\u{1b}[0m\n\n";
        assert_eq!(
            clean(raw, DocsSource::Man).as_deref(),
            Some("NAME\n\n       file  bold")
        );
    }

    #[test]
    fn long_text_is_cut_with_a_marker() {
        let raw = (1..=100).map(|n| format!("line {n}\n")).collect::<String>();
        let text = clean(&raw, DocsSource::Help).expect("text");
        assert_eq!(text.lines().count(), MAX_LINES + 1);
        assert!(text.ends_with(&format!("line {MAX_LINES}\n…")));
    }

    #[test]
    fn empty_output_has_no_docs() {
        assert_eq!(clean("\n  \n", DocsSource::Man), None);
    }

    #[test]
    fn builtin_names_are_read_from_compgen_output() {
        let names = parse_builtins(Some("alias\nbg\n\n  cd  \n"));
        assert!(names.contains("alias") && names.contains("cd") && names.len() == 3);
        assert!(parse_builtins(None).is_empty());
    }

    #[test]
    fn real_bash_help_is_found_when_bash_is_installed() {
        let Some(output) = run(&Query::Builtins) else {
            return; // no bash on this machine
        };
        let builtins = parse_builtins(Some(&output));
        if !builtins.contains("echo") {
            return;
        }
        let docs = lookup_in("echo", ShellDialect::Bash, &builtins, &run).expect("help echo");
        assert_eq!(docs.source, DocsSource::Help);
        assert!(docs.text.starts_with("echo: "), "{}", docs.text);
    }
}
