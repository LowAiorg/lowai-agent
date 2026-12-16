use crate::languages_catalog::{LanguagesCatalog, download_language_resources};
use crate::memvid::writer::MemvidWriter;
use crate::retrieval::KnowledgeIndex;
use crate::types::WriterConfig;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct LanguageBookIngestion {
    pub language_key: String,
    pub language_name: String,
    pub resources_requested: usize,
    pub resources_ingested: usize,
    pub chunks_indexed: usize,
    pub chunks_skipped: usize,
}

/// Download real book/document resources for a language into a memvid
/// directory: update `knowledge_index.jsonl` and flush `knowledge/*.mv2`.
/// This entry point does not need a language model, so it can be used by
/// the Qt sidecar binary.
pub fn ingest_language_books(
    data_dir: &Path,
    language: &str,
    limit: usize,
) -> Result<LanguageBookIngestion> {
    anyhow::ensure!(limit > 0, "El límite de recursos debe ser positivo");
    let catalog = LanguagesCatalog::load_or_fetch(data_dir)?;
    let entry = catalog
        .find(language)
        .with_context(|| format!("Language '{}' not found in catalog", language))?;
    let resources_requested = limit.min(entry.resources.len());
    let downloaded = download_language_resources(entry, resources_requested)?;

    let mut writer = MemvidWriter::init(WriterConfig {
        data_dir: data_dir.to_path_buf(),
        ..Default::default()
    })?;
    let mut index = KnowledgeIndex::load(data_dir)?;
    let mut chunks_indexed = 0usize;
    let mut chunks_skipped = 0usize;
    let mut ingested_sources = HashSet::new();
    for item in &downloaded {
        if index.add_entry_dedup(item.clone())? {
            writer.append_knowledge(item.clone())?;
            chunks_indexed += 1;
            ingested_sources.insert(item.source.clone());
        } else {
            chunks_skipped += 1;
        }
    }
    if chunks_indexed > 0 {
        writer.flush_knowledge()?;
    }
    Ok(LanguageBookIngestion {
        language_key: entry.key.clone(),
        language_name: entry.name.clone(),
        resources_requested,
        resources_ingested: ingested_sources.len(),
        chunks_indexed,
        chunks_skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn ingest_downloads_books_into_mv2_and_deduplicates() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = [0u8; 1024];
                let _ = stream.read(&mut request);
                let body = "<html><body><h1>Python</h1><p>Python dictionaries map keys to values and support iteration.</p></body></html>";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(response.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let url = format!("http://{address}/python.html");
        let catalog = serde_json::json!([{
            "key": "python",
            "name": "Python",
            "resources": [{"title": "Mini Python", "url": url}]
        }]);
        std::fs::write(
            dir.path().join("languages_catalog.json"),
            serde_json::to_string(&catalog).unwrap(),
        )
        .unwrap();

        let first = ingest_language_books(dir.path(), "py", 1).unwrap();
        assert_eq!(first.language_key, "python");
        assert_eq!(first.resources_ingested, 1);
        assert!(first.chunks_indexed >= 1);
        assert_eq!(first.chunks_skipped, 0);
        let index = KnowledgeIndex::load(dir.path()).unwrap();
        assert!(index.len() >= 1);
        assert!(!index.search("dictionaries", 5).is_empty());
        assert!(
            std::fs::read_dir(dir.path().join("knowledge"))
                .unwrap()
                .filter_map(|entry| entry.ok())
                .any(|entry| entry.path().extension().and_then(|s| s.to_str()) == Some("mv2"))
        );
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert!(
            !manifest["knowledge_segments"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        let second = ingest_language_books(dir.path(), "Python", 1).unwrap();
        assert_eq!(second.chunks_indexed, 0);
        assert!(second.chunks_skipped >= 1);
        server.join().unwrap();
    }
}
