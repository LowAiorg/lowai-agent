use anyhow::{Context, Result};
use colored::Colorize;
use std::io::{Read, Write};
use std::path::Path;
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

/// A valid model must start with the GGUF magic. This catches empty files,
/// HTML error pages and other partial downloads that are not actual models.
fn is_gguf_file(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .map(|()| &magic == b"GGUF")
        .unwrap_or(false)
}

pub fn ensure_model(model_config: &crate::config::ModelConfig) -> Result<()> {
    ensure_model_with_progress(model_config, |_, _| {})
}

/// Like `ensure_model`, but reports progress as `(downloaded, total)` bytes.
/// `total` is 0 when the server does not advertise a content length.
pub fn ensure_model_with_progress<F>(
    model_config: &crate::config::ModelConfig,
    mut progress: F,
) -> Result<()>
where
    F: FnMut(u64, u64),
{
    let path = Path::new(&model_config.path);
    if path.exists() {
        if let Some(expected) = model_config.sha256.as_deref() {
            verify_checksum(path, expected)?;
        } else {
            anyhow::ensure!(
                is_gguf_file(path),
                "El modelo {} no parece un GGUF válido; bórralo y vuelve a intentarlo",
                path.display()
            );
        }
        return Ok(());
    }

    let url = model_config
        .download_url
        .as_deref()
        .unwrap_or(DEFAULT_MODEL_URL);
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).context("No se pudo crear el directorio de modelos")?;

    // Download to a temporary sibling and rename only after a complete,
    // verified transfer. A killed process therefore never leaves a partial
    // file at the final model path.
    let temp_path = path.with_extension("part");
    let _ = std::fs::remove_file(&temp_path);

    let spinner = indicatif::ProgressBar::new_spinner();
    spinner.set_style(
        indicatif::ProgressStyle::default_spinner()
            .template("{spinner:.cyan} {msg}")
            .expect("Invalid spinner template"),
    );
    spinner.set_message("Conectando para descargar el modelo…");
    spinner.enable_steady_tick(std::time::Duration::from_millis(80));

    let resp = match download_agent().get(url).call() {
        Ok(r) => r,
        Err(e) => {
            spinner.finish_with_message(format!("{} Descarga fallida", "✗".red()));
            return Err(e).context("No se pudo iniciar la descarga del modelo");
        }
    };

    let total: u64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    if total > 0 {
        spinner.finish_and_clear();
        let pb = indicatif::ProgressBar::new(total);
        pb.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg}\n[{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
                .expect("Invalid progress bar template")
                .progress_chars("##-"),
        );
        pb.set_message(format!(
            "Descargando {} ({:.1} MB)",
            model_config.name,
            total as f64 / 1_048_576.0
        ));

        let mut out =
            std::fs::File::create(&temp_path).context("No se pudo crear el archivo del modelo")?;
        let mut downloaded: u64 = 0;
        let mut reported: u64 = 0;
        let mut buf = [0u8; 65536];
        let mut reader = resp.into_body().into_reader();
        progress(0, total);

        loop {
            if crate::shutdown::is_shutdown_requested() {
                drop(out);
                let _ = std::fs::remove_file(&temp_path);
                pb.finish_with_message(format!("{} Descarga cancelada", "✗".red()));
                anyhow::bail!("Descarga cancelada por el usuario");
            }
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) => {
                    drop(out);
                    let _ = std::fs::remove_file(&temp_path);
                    pb.finish_with_message(format!("{} Descarga fallida", "✗".red()));
                    return Err(e).context("No se pudo leer el flujo de descarga");
                }
            };
            if let Err(e) = out.write_all(&buf[..n]) {
                drop(out);
                let _ = std::fs::remove_file(&temp_path);
                pb.finish_with_message(format!("{} Descarga fallida", "✗".red()));
                return Err(e).context("No se pudo escribir el archivo del modelo");
            }
            downloaded += n as u64;
            pb.set_position(downloaded);
            if downloaded - reported >= 1_048_576 || downloaded == total {
                reported = downloaded;
                progress(downloaded, total);
            }
        }

        if downloaded != total {
            drop(out);
            let _ = std::fs::remove_file(&temp_path);
            pb.finish_with_message(format!("{} Descarga incompleta", "✗".red()));
            anyhow::bail!(
                "Descarga incompleta de {}: {} de {} bytes",
                model_config.name,
                downloaded,
                total
            );
        }

        out.sync_all()
            .context("No se pudo sincronizar el archivo del modelo")?;
        drop(out);
        pb.finish_with_message(format!("{} Modelo descargado", "✓".green()));
        eprintln!();
    } else {
        spinner.set_message(format!("Descargando {}…", model_config.name));
        let mut out =
            std::fs::File::create(&temp_path).context("No se pudo crear el archivo del modelo")?;
        let mut downloaded: u64 = 0;
        let mut reported: u64 = 0;
        let mut buf = [0u8; 65536];
        let mut reader = resp.into_body().into_reader();
        progress(0, 0);

        loop {
            if crate::shutdown::is_shutdown_requested() {
                drop(out);
                let _ = std::fs::remove_file(&temp_path);
                spinner.finish_with_message(format!("{} Descarga cancelada", "✗".red()));
                anyhow::bail!("Descarga cancelada por el usuario");
            }
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) => {
                    drop(out);
                    let _ = std::fs::remove_file(&temp_path);
                    spinner.finish_with_message(format!("{} Descarga fallida", "✗".red()));
                    return Err(e).context("No se pudo leer el flujo de descarga");
                }
            };
            if let Err(e) = out.write_all(&buf[..n]) {
                drop(out);
                let _ = std::fs::remove_file(&temp_path);
                spinner.finish_with_message(format!("{} Descarga fallida", "✗".red()));
                return Err(e).context("No se pudo escribir el archivo del modelo");
            }
            downloaded += n as u64;
            if downloaded - reported >= 1_048_576 {
                reported = downloaded;
                progress(downloaded, 0);
            }
        }
        progress(downloaded, 0);

        out.sync_all()
            .context("No se pudo sincronizar el archivo del modelo")?;
        drop(out);
        spinner.finish_with_message(format!("{} Modelo descargado", "✓".green()));
        eprintln!();
    }

    if let Some(expected) = model_config.sha256.as_deref() {
        if let Err(e) = verify_checksum(&temp_path, expected) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(e);
        }
        eprintln!("  {} Checksum verificado", "✓".green());
    }

    if !is_gguf_file(&temp_path) {
        let _ = std::fs::remove_file(&temp_path);
        anyhow::bail!(
            "La descarga de {} no produjo un GGUF válido",
            model_config.name
        );
    }

    if let Err(e) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(e).with_context(|| {
            format!("No se pudo mover el modelo descargado a {}", path.display())
        });
    }
    // Make the rename durable before returning.
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }

    Ok(())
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
        assert!(!dir.path().join("model.part").exists());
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
        assert!(!dir.path().join("model.part").exists());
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
        assert!(!dir.path().join("model.part").exists());
    }
}
