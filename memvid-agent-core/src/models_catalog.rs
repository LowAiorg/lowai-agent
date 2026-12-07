use crate::config;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub url: String,
    pub description: String,
    pub size_mb: u64,
    pub n_ctx_recommended: u32,
    pub sha256: Option<String>,
    pub chat_template: String,
}

static BUNDLED_CATALOG: &str = include_str!("models_catalog.json");

pub struct ModelsCatalog {
    entries: Vec<ModelEntry>,
}

impl ModelsCatalog {
    pub fn load() -> Self {
        let entries: Vec<ModelEntry> =
            serde_json::from_str(BUNDLED_CATALOG).expect("Invalid bundled models_catalog.json");
        Self { entries }
    }

    pub fn list(&self) -> &[ModelEntry] {
        &self.entries
    }

    pub fn find(&self, id: &str) -> Option<&ModelEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    pub fn download(entry: &ModelEntry, target_dir: &Path) -> Result<PathBuf> {
        let target_path = model_path(target_dir, &entry.id);
        let model_config = config::ModelConfig {
            path: target_path.to_string_lossy().into_owned(),
            name: entry.name.clone(),
            n_ctx: entry.n_ctx_recommended,
            n_gpu_layers: 0,
            chat_template: entry.chat_template.clone(),
            kv_type_k: "f16".to_string(),
            kv_type_v: "f16".to_string(),
            download_url: Some(entry.url.clone()),
            sha256: entry.sha256.clone(),
        };
        crate::models::ensure_model(&model_config)?;

        Ok(target_path)
    }
}

/// Canonical on-disk path for a catalog model.
///
/// Do not use `Path::with_extension` here: ids such as `qwen2.5-1.5b` contain
/// a dot and `with_extension("gguf")` would produce `qwen2.5-1.gguf`, causing a
/// second download under a different name.
pub fn model_path(target_dir: &Path, id: &str) -> PathBuf {
    target_dir.join(format!("{}.gguf", id))
}

pub fn download_model(entry: &ModelEntry, target_dir: &Path) -> Result<PathBuf> {
    ModelsCatalog::download(entry, target_dir)
}

pub fn apply_model_to_config(
    model_path: &Path,
    entry: &ModelEntry,
    config: &mut config::Config,
) -> Result<()> {
    apply_model_to_config_with_path(
        model_path,
        entry,
        config,
        std::path::Path::new("config.json"),
    )
}

pub fn apply_model_to_config_with_path(
    model_path: &Path,
    entry: &ModelEntry,
    config: &mut config::Config,
    config_path: &Path,
) -> Result<()> {
    config.model.path = model_path.to_string_lossy().to_string();
    config.model.name = entry.name.clone();
    config.model.n_ctx = entry.n_ctx_recommended;
    config.model.chat_template = entry.chat_template.clone();
    config.model.download_url = Some(entry.url.clone());
    config.model.sha256 = entry.sha256.clone();
    config.save_to_path(config_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_path_preserves_dots_in_id() {
        let path = model_path(std::path::Path::new("models"), "qwen2.5-1.5b");
        assert_eq!(path, std::path::Path::new("models/qwen2.5-1.5b.gguf"));
    }

    #[test]
    fn catalog_loads() {
        let catalog = ModelsCatalog::load();
        assert!(!catalog.list().is_empty());
    }

    #[test]
    fn catalog_contains_smollm2() {
        let catalog = ModelsCatalog::load();
        let entry = catalog.find("smollm2-360m");
        assert!(entry.is_some());
        assert_eq!(entry.unwrap().chat_template, "auto");
    }

    #[test]
    fn catalog_find_unknown() {
        let catalog = ModelsCatalog::load();
        assert!(catalog.find("nonexistent").is_none());
    }

    #[test]
    fn all_entries_have_required_fields() {
        let catalog = ModelsCatalog::load();
        for entry in catalog.list() {
            assert!(!entry.id.is_empty());
            assert!(!entry.name.is_empty());
            assert!(!entry.url.is_empty());
            assert!(!entry.description.is_empty());
            assert!(entry.size_mb > 0);
            assert!(entry.n_ctx_recommended > 0);
            assert!(entry.chat_template == "auto" || entry.chat_template.starts_with("manual:"));
            let checksum = entry
                .sha256
                .as_deref()
                .expect("catalog model needs SHA-256");
            assert!(checksum.len() == 64 && checksum.bytes().all(|b| b.is_ascii_hexdigit()));
            let revision = entry
                .url
                .split("/resolve/")
                .nth(1)
                .and_then(|rest| rest.split('/').next())
                .expect("fixed revision in URL");
            assert!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn apply_model_to_config_updates_fields() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        let catalog = ModelsCatalog::load();
        let entry = catalog.find("qwen2.5-0.5b").unwrap();
        let path = Path::new("models/qwen2.5-0.5b.gguf");
        let config_path = dir.path().join("config.json");

        apply_model_to_config_with_path(path, entry, &mut cfg, &config_path).unwrap();

        assert_eq!(cfg.model.path, "models/qwen2.5-0.5b.gguf");
        assert_eq!(cfg.model.name, entry.name);
        assert_eq!(cfg.model.n_ctx, entry.n_ctx_recommended);
        assert_eq!(cfg.model.chat_template, "auto");
        assert!(config_path.exists());
    }

    #[test]
    fn catalog_download_rejects_existing_invalid_file_without_removing_it() {
        let dir = tempfile::tempdir().unwrap();
        let mut entry = ModelsCatalog::load().list()[0].clone();
        entry.sha256 = None;
        let path = model_path(dir.path(), &entry.id);
        std::fs::write(&path, b"not a model").unwrap();
        assert!(ModelsCatalog::download(&entry, dir.path()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"not a model");
    }

    #[test]
    fn catalog_download_uses_verified_atomic_transfer() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut entry = ModelsCatalog::load().list()[0].clone();
        entry.url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
        entry.sha256 = Some(crate::utils::sha256_digest(b"GGUFdata"));
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 1024]);
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nGGUFdata",
                )
                .unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let path = ModelsCatalog::download(&entry, dir.path()).unwrap();
        server.join().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"GGUFdata");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        // A cache hit needs no server, but must still check the hash.
        assert_eq!(ModelsCatalog::download(&entry, dir.path()).unwrap(), path);
        std::fs::write(&path, b"GGUFmodified").unwrap();
        assert!(ModelsCatalog::download(&entry, dir.path()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"GGUFmodified");
    }
}
