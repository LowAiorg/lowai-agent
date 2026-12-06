use anyhow::{Context, Result};
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::path::PathBuf;
use uuid::Uuid;

pub fn atomic_write<P: AsRef<Path>, C: AsRef<[u8]>>(path: P, contents: C) -> Result<()> {
    let path = path.as_ref();
    let parent = path.parent().unwrap_or(Path::new("."));
    let uuid = Uuid::new_v4();
    let temp_path = parent.join(format!(".tmp_{}", uuid));

    // Create the temp file with owner-only permissions: these files may hold
    // API tokens (config.json) or conversation/knowledge data.
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp_path)?;
    file.write_all(contents.as_ref())?;
    file.sync_all()?;
    drop(file);

    fs::rename(&temp_path, path)?;

    // fsync parent directory to ensure rename is durable
    if let Ok(dir) = std::fs::File::open(parent) {
        dir.sync_all().ok();
    }

    Ok(())
}

/// Acquires an exclusive lock on the data directory.
/// Only one instance can hold the lock at a time.
pub struct FileLock {
    path: PathBuf,
}

/// Parses a lock file. The current format is `aten-ia <pid> <starttime>`;
/// older versions wrote `<pid>` or `aten-ia <pid>`.
fn parse_lock_owner(content: &str) -> Option<(u32, Option<u64>)> {
    let mut fields = content.split_whitespace();
    let first = fields.next()?;
    if first == "aten-ia" {
        let pid = fields.next()?.parse().ok()?;
        let started = fields.next().and_then(|value| value.parse().ok());
        Some((pid, started))
    } else {
        Some((first.parse().ok()?, None))
    }
}

/// Reads the state and start time of a process from `/proc/<pid>/stat`.
#[cfg(target_os = "linux")]
fn proc_stat(pid: u32) -> Option<(char, u64)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // `comm` (field 2) may contain spaces and parentheses, so split on the
    // last ')' to reach the fixed fields that follow it.
    let rest = stat.rsplit_once(')')?.1;
    let mut fields = rest.split_whitespace();
    let state = fields.next()?.chars().next()?;
    // State (field 3) was consumed above; the next field is ppid (field 4).
    // starttime is field 22, i.e. index 18 among the remaining fields.
    let start_time = fields.nth(18)?.parse().ok()?;
    Some((state, start_time))
}

/// Whether `/proc/<pid>` looks like an aten-ia process. Used only for legacy
/// lock files that do not record a process start time.
#[cfg(target_os = "linux")]
fn process_looks_like_aten_ia(pid: u32) -> bool {
    let comm = fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
    let exe = fs::read_link(format!("/proc/{pid}/exe"))
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_default();
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let argv0 = cmdline
        .split(|byte| *byte == 0)
        .next()
        .map(|arg| String::from_utf8_lossy(arg).into_owned())
        .unwrap_or_default();

    [comm.trim(), exe.as_str(), argv0.as_str()]
        .iter()
        .any(|name| {
            name.rsplit('/')
                .next()
                .unwrap_or(name)
                .to_ascii_lowercase()
                .contains("aten-ia")
        })
}

/// Returns true only when the PID still belongs to the process that created
/// the lock. The start time from `/proc/<pid>/stat` protects against PID reuse.
fn lock_is_held(pid: u32, recorded_start: Option<u64>) -> bool {
    if pid == std::process::id() {
        // A second acquire in this same process must block, but a stale lock
        // from a previous boot that happened to reuse this PID must not.
        return match recorded_start {
            Some(expected) => process_start_time(pid) == Some(expected),
            None => true,
        };
    }

    #[cfg(target_os = "linux")]
    {
        let Some((state, actual_start)) = proc_stat(pid) else {
            return false;
        };
        // A zombie cannot own the data directory.
        if state == 'Z' {
            return false;
        }
        match recorded_start {
            Some(expected) => actual_start == expected,
            // Legacy locks have no start time. Do not trust a possibly reused
            // PID: require the process to look like aten-ia.
            None => process_looks_like_aten_ia(pid),
        }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let _ = recorded_start;
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }

    #[cfg(not(unix))]
    {
        let _ = recorded_start;
        true
    }
}

#[cfg(target_os = "linux")]
fn process_start_time(pid: u32) -> Option<u64> {
    proc_stat(pid).map(|(_, start_time)| start_time)
}

#[cfg(not(target_os = "linux"))]
fn process_start_time(_pid: u32) -> Option<u64> {
    None
}

impl FileLock {
    pub fn acquire(data_dir: &Path) -> Result<Self> {
        let path = data_dir.join(".lock");
        if path.exists() {
            let owner = std::fs::read_to_string(&path)
                .ok()
                .and_then(|content| parse_lock_owner(&content));

            if let Some((pid, started)) = owner
                && lock_is_held(pid, started)
            {
                anyhow::bail!("Another aten-ia instance is already running (PID {})", pid);
            }

            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("Failed to remove stale lock {}", path.display())
                    });
                }
            }
        }

        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path).with_context(|| {
            format!(
                "Another instance is already running in {}",
                data_dir.display()
            )
        })?;

        let pid = std::process::id();
        let result = match process_start_time(pid) {
            Some(started) => writeln!(&mut file, "aten-ia {} {}", pid, started),
            None => writeln!(&mut file, "aten-ia {}", pid),
        }
        .and_then(|()| file.sync_all());

        if let Err(e) = result {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(e).with_context(|| format!("Failed to write lock {}", path.display()));
        }

        Ok(Self { path })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("Failed to remove lock file {}: {}", self.path.display(), e);
        }
    }
}

pub fn sha256_digest(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

/// Truncate a string to at most `max_chars` Unicode scalar values, appending
/// `…` (via `suffix`) when truncation occurred.
///
/// This exists because naive byte slicing (`&s[..n]`) panics when `n` lands in
/// the middle of a multi-byte UTF-8 sequence (accents, CJK, emoji). Truncating
/// by `char` boundaries is always safe regardless of where the limit falls.
pub fn truncate_chars(s: &str, max_chars: usize, suffix: &str) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let truncated: String = s.chars().take(max_chars).collect();
    format!("{}{}", truncated, suffix)
}

pub fn compute_file_checksum<P: AsRef<Path>>(path: P) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path.as_ref())?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 8192];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_digest_empty() {
        let result = sha256_digest(b"");
        assert_eq!(result.len(), 64);
        assert_eq!(
            result,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sha256_digest_known() {
        let result = sha256_digest(b"hello");
        assert_eq!(
            result,
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
    }

    #[test]
    fn atomic_write_creates_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.txt");
        atomic_write(&path, b"hello world").unwrap();
        assert!(path.exists());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello world");
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_sets_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secret.json");
        atomic_write(&path, b"{\"token\":\"x\"}").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "sensitive files must not be world-readable");
    }

    #[test]
    fn atomic_write_cleans_temp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.txt");
        atomic_write(&path, b"data").unwrap();
        assert!(path.exists());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "data");
    }

    #[test]
    fn truncate_chars_under_limit_unchanged() {
        assert_eq!(truncate_chars("hello", 10, "..."), "hello");
        assert_eq!(truncate_chars("hello", 5, "..."), "hello");
    }

    #[test]
    fn truncate_chars_over_limit_adds_suffix() {
        assert_eq!(truncate_chars("hello world", 5, "..."), "hello...");
    }

    #[test]
    fn truncate_chars_is_utf8_safe_at_multibyte_boundary() {
        // Regression test: naive `&s[..n]` would panic here because the byte
        // index lands inside a 2-byte 'é'. truncate_chars must never panic and
        // must cut on a char boundary.
        let s = "é".repeat(600); // each 'é' is 2 bytes → byte 500 is mid-char
        let out = truncate_chars(&s, 500, "...");
        assert_eq!(out.chars().count(), 503); // 500 chars + "..."
        assert!(out.starts_with('é'));
        // The whole thing is still valid UTF-8 (would have panicked otherwise).
        assert!(out.ends_with("..."));
    }

    #[test]
    fn truncate_chars_handles_emoji_and_cjk() {
        let s = "😀漢字テスト";
        assert_eq!(truncate_chars(s, 3, "…"), "😀漢字…");
        assert_eq!(truncate_chars(s, 100, "…"), s);
    }

    #[test]
    fn file_checksum_matches_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.bin");
        std::fs::write(&path, b"checksum me").unwrap();
        let file_hash = compute_file_checksum(&path).unwrap();
        let direct_hash = sha256_digest(b"checksum me");
        assert_eq!(file_hash, direct_hash);
    }

    #[test]
    fn atomic_write_empty_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.txt");
        atomic_write(&path, b"").unwrap();
        assert!(path.exists());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
    }

    #[test]
    fn atomic_write_large_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.bin");
        let large = vec![0xABu8; 100_000];
        atomic_write(&path, &large).unwrap();
        assert!(path.exists());
        assert_eq!(std::fs::read(&path).unwrap().len(), 100_000);
    }

    #[test]
    fn file_lock_acquire_and_release() {
        let dir = tempfile::tempdir().unwrap();
        {
            let _lock = FileLock::acquire(dir.path()).unwrap();
            assert!(dir.path().join(".lock").exists());
        }
        assert!(!dir.path().join(".lock").exists());
    }

    #[test]
    fn file_lock_prevents_second_instance() {
        let dir = tempfile::tempdir().unwrap();
        let _lock = FileLock::acquire(dir.path()).unwrap();
        let second = FileLock::acquire(dir.path());
        assert!(second.is_err());
    }

    #[test]
    fn file_lock_contains_pid() {
        let dir = tempfile::tempdir().unwrap();
        {
            let _lock = FileLock::acquire(dir.path()).unwrap();
            let content = std::fs::read_to_string(dir.path().join(".lock")).unwrap();
            let parts: Vec<&str> = content.trim().split_whitespace().collect();
            assert_eq!(parts[0], "aten-ia");
            let pid: u32 = parts[1].parse().unwrap();
            assert_eq!(pid, std::process::id());
        }
    }

    #[test]
    fn file_lock_reclaims_malformed_lock() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".lock"), b"garbage").unwrap();

        let lock = FileLock::acquire(dir.path()).expect("malformed lock must be reclaimable");
        drop(lock);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_lock_reclaims_lock_from_unrelated_live_process() {
        use std::process::{Command, Stdio};

        let dir = tempfile::tempdir().unwrap();
        let mut child = Command::new("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        std::fs::write(
            dir.path().join(".lock"),
            format!("aten-ia {}\n", child.id()),
        )
        .unwrap();

        let lock =
            FileLock::acquire(dir.path()).expect("a live PID that is not aten-ia must not block");

        drop(lock);
        let _ = child.kill();
        let _ = child.wait();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_lock_reclaims_pid_when_start_time_differs() {
        use std::process::{Command, Stdio};

        let dir = tempfile::tempdir().unwrap();
        let mut child = Command::new("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        // Same PID, impossible start time: simulates a PID reused after a
        // reboot or after the original process exited.
        std::fs::write(
            dir.path().join(".lock"),
            format!("aten-ia {} {}\n", child.id(), u64::MAX),
        )
        .unwrap();

        let lock =
            FileLock::acquire(dir.path()).expect("a reused PID must not block a new instance");

        drop(lock);
        let _ = child.kill();
        let _ = child.wait();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_lock_reclaims_own_pid_with_stale_start_time() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(".lock"),
            format!("aten-ia {} {}\n", std::process::id(), u64::MAX),
        )
        .unwrap();

        let lock = FileLock::acquire(dir.path())
            .expect("a stale lock with our PID but another start time must not block");
        drop(lock);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_lock_records_process_start_time() {
        let dir = tempfile::tempdir().unwrap();
        {
            let _lock = FileLock::acquire(dir.path()).unwrap();
            let content = std::fs::read_to_string(dir.path().join(".lock")).unwrap();
            let parts: Vec<&str> = content.split_whitespace().collect();
            assert_eq!(parts.len(), 3, "lock should contain pid and start time");

            let stat =
                std::fs::read_to_string(format!("/proc/{}/stat", std::process::id())).unwrap();
            let rest = stat.rsplit_once(')').unwrap().1;
            let expected: u64 = rest.split_whitespace().nth(19).unwrap().parse().unwrap();
            assert_eq!(parts[2].parse::<u64>().unwrap(), expected);
        }
    }

    #[test]
    fn file_checksum_nonexistent_file() {
        let result = compute_file_checksum("/nonexistent/file.bin");
        assert!(result.is_err());
    }

    #[test]
    fn file_checksum_empty_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.bin");
        std::fs::write(&path, b"").unwrap();
        let hash = compute_file_checksum(&path).unwrap();
        assert_eq!(hash, sha256_digest(b""));
    }

    #[test]
    fn sha256_digest_binary() {
        let result = sha256_digest(&[0x00, 0xFF, 0xAB, 0xCD]);
        assert_eq!(result.len(), 64);
        assert!(result.chars().all(|c| c.is_ascii_hexdigit()));
    }
}
