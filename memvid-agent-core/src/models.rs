use anyhow::{Context, Result};
use colored::Colorize;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_MODEL_URL: &str = "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf";

/// Long transfers are allowed, but a stalled connection must not hang forever.
fn download_agent() -> ureq::Agent {
    let config = ureq::config::Config::builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build();
    ureq::Agent::new_with_config(config)
}

fn verify_checksum(path: &Path, expected: &str) -> Result<()> {
    let actual = crate::utils::compute_file_checksum(path)?;
    anyhow::ensure!(
        actual.eq_ignore_ascii_case(expected),
        "SHA-256 no coincide para {}: esperado {}, obtenido {}",
        path.display(),
        expected,
        actual
    );
    Ok(())
}

/// This is only a signature check, not a complete GGUF parser.
fn is_gguf_file(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .map(|()| &magic == b"GGUF")
        .unwrap_or(false)
}

fn verify_model(path: &Path, expected: Option<&str>) -> Result<()> {
    if let Some(expected) = expected {
        verify_checksum(path, expected)?;
    }
    anyhow::ensure!(
        is_gguf_file(path),
        "El modelo {} no parece un GGUF válido; revisa el archivo antes de volver a intentarlo",
        path.display()
    );
    Ok(())
}

/// Every attempt owns a unique sibling. Drop only removes that attempt's file.
/// SIGKILL may leave an orphan, but never a partial file at the final path.
struct PendingDownload(PathBuf);

impl PendingDownload {
    fn create(parent: &Path) -> Result<(Self, std::fs::File)> {
        let path = parent.join(format!(".aten-model-{}.part", uuid::Uuid::new_v4()));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .context("No se pudo crear el archivo temporal del modelo")?;
        Ok((Self(path), file))
    }

    fn publish(&self, destination: &Path, expected: Option<&str>) -> Result<()> {
        // Unlike rename on Unix, a hard link never overwrites a concurrent
        // winner. Both names are on the same filesystem; the file is synced.
        match std::fs::hard_link(&self.0, destination) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                verify_model(destination, expected)
                    .context("Otro proceso creó el destino durante la descarga")
            }
            Err(e) => Err(e).context("No se pudo publicar atómicamente el modelo descargado"),
        }
    }
}

impl Drop for PendingDownload {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn transfer<R, W, F, C>(
    reader: &mut R,
    writer: &mut W,
    total: u64,
    mut progress: F,
    mut cancelled: C,
) -> Result<u64>
where
    R: Read,
    W: Write,
    F: FnMut(u64, u64),
    C: FnMut() -> bool,
{
    let mut downloaded = 0u64;
    let mut reported = 0u64;
    let mut buf = [0u8; 65536];
    progress(0, total);
    loop {
        anyhow::ensure!(!cancelled(), "Descarga cancelada por el usuario");
        let n = reader
            .read(&mut buf)
            .context("No se pudo leer el flujo de descarga")?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .context("No se pudo escribir el archivo del modelo")?;
        downloaded += n as u64;
        if downloaded - reported >= 1_048_576 {
            progress(downloaded, total);
            reported = downloaded;
        }
    }
    anyhow::ensure!(
        total == 0 || downloaded == total,
        "Descarga incompleta: {} de {} bytes",
        downloaded,
        total
    );
    progress(downloaded, total);
    Ok(downloaded)
}

pub fn ensure_model(model_config: &crate::config::ModelConfig) -> Result<()> {
    ensure_model_with_progress(model_config, |_, _| {})
}

/// Both startup and catalog downloads use this implementation.
/// `total` is 0 when the server does not advertise a content length.
pub fn ensure_model_with_progress<F>(
    model_config: &crate::config::ModelConfig,
    progress: F,
) -> Result<()>
where
    F: FnMut(u64, u64),
{
    ensure_model_download(
        model_config,
        progress,
        crate::shutdown::is_shutdown_requested,
    )
}

fn ensure_model_download<F, C>(
    model_config: &crate::config::ModelConfig,
    mut progress: F,
    mut cancelled: C,
) -> Result<()>
where
    F: FnMut(u64, u64),
    C: FnMut() -> bool,
{
    let path = Path::new(&model_config.path);
    let expected = model_config.sha256.as_deref();
    if path.exists() {
        // Never delete an existing model implicitly, even on a checksum error.
        return verify_model(path, expected);
    }
    anyhow::ensure!(!cancelled(), "Descarga cancelada por el usuario");
    let url = model_config
        .download_url
        .as_deref()
        .unwrap_or(DEFAULT_MODEL_URL);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).context("No se pudo crear el directorio de modelos")?;
    let pb = indicatif::ProgressBar::new_spinner();
    pb.set_message(format!("Descargando {}…", model_config.name));
    pb.enable_steady_tick(Duration::from_millis(80));
    let result = (|| -> Result<()> {
        let resp = download_agent()
            .get(url)
            .call()
            .context("No se pudo iniciar la descarga del modelo")?;
        let total = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if total > 0 {
            pb.set_length(total);
            pb.set_style(
                indicatif::ProgressStyle::default_bar()
                    .template("{msg}\n[{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")?
                    .progress_chars("##-"),
            );
        }
        let (pending, mut out) = PendingDownload::create(parent)?;
        transfer(
            &mut resp.into_body().into_reader(),
            &mut out,
            total,
            |d, t| {
                pb.set_position(d);
                progress(d, t);
            },
            &mut cancelled,
        )?;
        out.sync_all()
            .context("No se pudo sincronizar el archivo del modelo")?;
        drop(out);
        verify_model(&pending.0, expected)?;
        anyhow::ensure!(!cancelled(), "Descarga cancelada por el usuario");
        pending.publish(path, expected)?;
        drop(pending);
        #[cfg(unix)]
        std::fs::File::open(parent)
            .and_then(|dir| dir.sync_all())
            .context("El modelo se publicó, pero no se pudo sincronizar el directorio")?;
        Ok(())
    })();
    if result.is_ok() {
        pb.finish_with_message(format!("{} Modelo verificado y disponible", "✓".green()));
    } else {
        pb.finish_with_message(format!("{} Descarga fallida o cancelada", "✗".red()));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    fn model_config(path: &Path, sha256: Option<&str>) -> ModelConfig {
        ModelConfig {
            path: path.to_string_lossy().to_string(),
            name: "test".to_string(),
            n_ctx: 2048,
            n_gpu_layers: 0,
            chat_template: "chatml".to_string(),
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            download_url: None,
            sha256: sha256.map(|s| s.to_string()),
        }
    }

    #[test]
    fn ensure_model_accepts_existing_file_with_matching_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let bytes = b"GGUFfake gguf bytes";
        std::fs::write(&path, bytes).unwrap();
        let sha = crate::utils::sha256_digest(bytes);

        let cfg = model_config(&path, Some(&sha));
        assert!(ensure_model(&cfg).is_ok());
    }

    #[test]
    fn ensure_model_rejects_existing_file_with_wrong_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"GGUFfake gguf bytes").unwrap();

        let cfg = model_config(&path, Some("deadbeef"));
        let err = ensure_model(&cfg).unwrap_err().to_string();
        assert!(err.contains("SHA-256 no coincide"), "{err}");
    }

    #[test]
    fn ensure_model_rejects_existing_non_gguf_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"<html>not a model</html>").unwrap();

        let cfg = model_config(&path, None);
        let err = ensure_model(&cfg).unwrap_err().to_string();
        assert!(err.contains("GGUF válido"), "{err}");
    }

    #[test]
    fn is_gguf_file_checks_magic() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.gguf");
        let bad = dir.path().join("bad.gguf");
        let empty = dir.path().join("empty.gguf");
        std::fs::write(&good, b"GGUF").unwrap();
        std::fs::write(&bad, b"NOPE").unwrap();
        std::fs::write(&empty, b"").unwrap();

        assert!(is_gguf_file(&good));
        assert!(!is_gguf_file(&bad));
        assert!(!is_gguf_file(&empty));
    }

    fn serve_once_with_length(
        body: &'static [u8],
        declared_length: usize,
    ) -> (String, std::thread::JoinHandle<()>) {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                declared_length
            )
            .unwrap();
            stream.write_all(body).unwrap();
        });
        (format!("http://{addr}/model.gguf"), handle)
    }

    fn serve_once(body: &'static [u8]) -> (String, std::thread::JoinHandle<()>) {
        serve_once_with_length(body, body.len())
    }

    #[test]
    fn ensure_model_downloads_atomically() {
        let (url, server) = serve_once(b"GGUFdownloaded model");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);

        ensure_model(&cfg).unwrap();
        server.join().unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"GGUFdownloaded model");
        assert_no_pending(dir.path());
    }

    #[test]
    fn ensure_model_reports_download_progress() {
        let body = b"GGUFdownloaded model";
        let (url, server) = serve_once(body);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);

        let mut seen = Vec::new();
        ensure_model_with_progress(&cfg, |downloaded, total| seen.push((downloaded, total)))
            .unwrap();
        server.join().unwrap();

        assert!(seen.iter().any(|(d, t)| *d == 0 && *t == body.len() as u64));
        assert!(
            seen.iter()
                .any(|(d, t)| *d == body.len() as u64 && *t == body.len() as u64)
        );
    }

    #[test]
    fn ensure_model_discards_download_on_checksum_mismatch() {
        let (url, server) = serve_once(b"GGUFdownloaded model");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, Some("deadbeef"));
        cfg.download_url = Some(url);

        let err = ensure_model(&cfg).unwrap_err().to_string();
        server.join().unwrap();

        assert!(err.contains("SHA-256 no coincide"), "{err}");
        assert!(!path.exists(), "partial model must not be promoted");
        assert_no_pending(dir.path());
    }

    #[test]
    fn ensure_model_rejects_truncated_download() {
        let (url, server) = serve_once_with_length(b"GGUFshort", 100);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);

        let err = ensure_model(&cfg).unwrap_err().to_string();
        server.join().unwrap();

        assert!(err.to_lowercase().contains("descarga"), "{err}");
        assert!(!path.exists(), "truncated model must not be promoted");
        assert_no_pending(dir.path());
    }

    fn assert_no_pending(dir: &Path) {
        assert!(
            std::fs::read_dir(dir).unwrap().all(|e| {
                !e.unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".aten-model-")
            }),
            "temporary downloads must be cleaned up"
        );
    }

    #[test]
    fn matching_checksum_does_not_bypass_gguf_signature() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let body = b"<html>not a model</html>";
        std::fs::write(&path, body).unwrap();
        let cfg = model_config(&path, Some(&crate::utils::sha256_digest(body)));
        assert!(
            ensure_model(&cfg)
                .unwrap_err()
                .to_string()
                .contains("GGUF válido")
        );
        assert_eq!(std::fs::read(path).unwrap(), body);
    }

    #[test]
    fn invalid_download_cleans_unique_temporary_file() {
        let (url, server) = serve_once(b"<html>not a model</html>");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);
        assert!(
            ensure_model(&cfg)
                .unwrap_err()
                .to_string()
                .contains("GGUF válido")
        );
        server.join().unwrap();
        assert!(!path.exists());
        assert_no_pending(dir.path());
    }

    #[test]
    fn cancelled_download_cleans_temporary_and_preserves_other_attempts() {
        let (url, server) = serve_once(b"GGUFdownloaded model");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let old_partial = dir.path().join("model.part");
        std::fs::write(&old_partial, b"another download").unwrap();
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);
        let cancel = std::cell::Cell::new(false);
        let err =
            ensure_model_download(&cfg, |_, _| cancel.set(true), || cancel.get()).unwrap_err();
        server.join().unwrap();
        assert!(err.to_string().contains("cancelada"));
        assert!(!path.exists());
        assert_eq!(std::fs::read(old_partial).unwrap(), b"another download");
        assert_no_pending(dir.path());
    }

    #[test]
    fn cancellation_after_transfer_prevents_publication() {
        let (url, server) = serve_once(b"GGUFdownloaded model");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, None);
        cfg.download_url = Some(url);
        let cancel = std::cell::Cell::new(false);
        let result = ensure_model_download(
            &cfg,
            |d, _| {
                assert!(!path.exists(), "unverified file must not be visible");
                if d > 0 {
                    cancel.set(true);
                }
            },
            || cancel.get(),
        );
        server.join().unwrap();
        assert!(result.unwrap_err().to_string().contains("cancelada"));
        assert!(!path.exists());
        assert_no_pending(dir.path());
    }

    #[test]
    fn download_without_content_length_is_verified_and_reports_final_progress() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 1024]);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nGGUFdata")
                .unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, Some(&crate::utils::sha256_digest(b"GGUFdata")));
        cfg.download_url = Some(url);
        let mut seen = Vec::new();
        ensure_model_with_progress(&cfg, |d, t| seen.push((d, t))).unwrap();
        server.join().unwrap();
        assert_eq!(seen, vec![(0, 0), (8, 0)]);
        assert_eq!(std::fs::read(path).unwrap(), b"GGUFdata");
        assert_no_pending(dir.path());
    }

    #[test]
    fn concurrent_downloads_do_not_overwrite_or_delete_each_other() {
        let body = b"GGUFconcurrent model";
        let (url1, server1) = serve_once(body);
        let (url2, server2) = serve_once(body);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = [url1, url2]
            .into_iter()
            .map(|url| {
                let mut cfg = model_config(&path, Some(&crate::utils::sha256_digest(body)));
                cfg.download_url = Some(url);
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    ensure_model_with_progress(&cfg, |d, _| {
                        if d == 0 {
                            barrier.wait();
                        }
                    })
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        server1.join().unwrap();
        server2.join().unwrap();
        assert_eq!(std::fs::read(path).unwrap(), body);
        assert_no_pending(dir.path());
    }

    #[test]
    fn concurrent_different_model_is_preserved_and_reported() {
        let body = b"GGUFdesired model";
        let (url, server) = serve_once(body);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut cfg = model_config(&path, Some(&crate::utils::sha256_digest(body)));
        cfg.download_url = Some(url);
        let err = ensure_model_with_progress(&cfg, |d, _| {
            if d == 0 {
                std::fs::write(&path, b"GGUFother winner").unwrap();
            }
        })
        .unwrap_err();
        server.join().unwrap();
        assert!(format!("{err:#}").contains("Otro proceso"));
        assert_eq!(std::fs::read(path).unwrap(), b"GGUFother winner");
        assert_no_pending(dir.path());
    }

    #[test]
    fn transfer_propagates_disk_full_and_cleans_owned_temporary() {
        struct DiskFull;
        impl Write for DiskFull {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::from_raw_os_error(libc::ENOSPC))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let result = (|| -> Result<()> {
            let (_pending, _file) = PendingDownload::create(dir.path())?;
            transfer(&mut &b"GGUFdata"[..], &mut DiskFull, 8, |_, _| {}, || false)?;
            Ok(())
        })();
        let err = result.unwrap_err();
        assert_eq!(
            err.root_cause()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(libc::ENOSPC)
        );
        assert_no_pending(dir.path());
    }

    #[test]
    fn publication_failure_cleans_temporary_and_preserves_destination() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let (pending, mut file) = PendingDownload::create(dir.path()).unwrap();
        file.write_all(b"GGUFdata").unwrap();
        drop(file);
        std::fs::create_dir(&destination).unwrap();
        assert!(pending.publish(&destination, None).is_err());
        drop(pending);
        assert!(destination.is_dir());
        assert_no_pending(dir.path());
    }
}
