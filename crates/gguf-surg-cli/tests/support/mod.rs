#![allow(dead_code)]

use std::process::{Command, Stdio};

#[cfg(unix)]
pub fn run_cli_and_measure_peak_rss(args: &[&str]) -> Option<u64> {
    use std::mem::MaybeUninit;

    let child = Command::new(env!("CARGO_BIN_EXE_gguf-surg"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn gguf-surg");
    let pid = child.id() as libc::pid_t;

    let mut status: libc::c_int = 0;
    let mut rusage = MaybeUninit::<libc::rusage>::zeroed();
    let waited = loop {
        // SAFETY: Valid pid of our own unwaited child, valid output pointers.
        let rc = unsafe { libc::wait4(pid, &mut status, 0, rusage.as_mut_ptr()) };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        break rc;
    };
    assert_eq!(
        waited,
        pid,
        "wait4 failed: {}",
        std::io::Error::last_os_error()
    );
    drop(child);

    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "gguf-surg {args:?} failed with wait status {status:#x}"
    );
    // SAFETY: wait4 succeeded and initialized rusage.
    let ru = unsafe { rusage.assume_init() };
    let raw = ru.ru_maxrss as u64;
    #[cfg(target_os = "macos")]
    {
        Some(raw)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Some(raw * 1024)
    }
}

#[cfg(not(unix))]
pub fn run_cli_and_measure_peak_rss(args: &[&str]) -> Option<u64> {
    let status = Command::new(env!("CARGO_BIN_EXE_gguf-surg"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .expect("run gguf-surg");
    assert!(status.success(), "gguf-surg {args:?} failed: {status}");
    None
}

pub fn assert_rss_within_limit(measured: u64, limit: u64, label: &str) -> Result<(), String> {
    if measured <= limit {
        Ok(())
    } else {
        let to_mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
        Err(format!(
            "{label} peak RSS {:.2} MiB ({measured} B) exceeded {:.2} MiB ({limit} B) ceiling",
            to_mib(measured),
            to_mib(limit)
        ))
    }
}
