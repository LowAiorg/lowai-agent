use anyhow::{Context, Result, bail};
use memvid_agent_core::books_memory::ingest_language_books;
use memvid_agent_core::languages_catalog::LanguagesCatalog;
use memvid_agent_core::retrieval::KnowledgeIndex;
use serde_json::json;
use std::path::PathBuf;

fn usage() -> &'static str {
    "Uso:\n  genesys-da-memvid download-books --language LANG --limit N --memory-dir DIR\n  genesys-da-memvid search --query TEXT --limit N --memory-dir DIR\n  genesys-da-memvid rebuild --memory-dir DIR\n  genesys-da-memvid languages --memory-dir DIR\n  genesys-da-memvid status --memory-dir DIR"
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
}

fn required_flag(args: &[String], name: &str) -> Result<String> {
    flag(args, name).with_context(|| format!("Falta {name}"))
}

fn limit(args: &[String], default: usize) -> Result<usize> {
    match flag(args, "--limit") {
        Some(value) => value.parse().context("--limit no válido"),
        None => Ok(default),
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("");
    match command {
        "download-books" => {
            let language = required_flag(&args, "--language")?;
            let memory_dir = PathBuf::from(required_flag(&args, "--memory-dir")?);
            let limit = limit(&args, 5)?;
            let summary = ingest_language_books(&memory_dir, &language, limit)?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "ok": true,
                    "language_key": summary.language_key,
                    "language_name": summary.language_name,
                    "resources_requested": summary.resources_requested,
                    "resources_ingested": summary.resources_ingested,
                    "chunks_indexed": summary.chunks_indexed,
                    "chunks_skipped": summary.chunks_skipped,
                }))?
            );
        }
        "search" => {
            let query = required_flag(&args, "--query")?;
            let memory_dir = PathBuf::from(required_flag(&args, "--memory-dir")?);
            let limit = limit(&args, 5)?;
            let index = KnowledgeIndex::load(&memory_dir)?;
            let results: Vec<_> = index
                .search_with_scores(&query, limit)
                .into_iter()
                .map(|item| {
                    json!({
                        "source": item.entry.source,
                        "content": item.entry.content.chars().take(600).collect::<String>(),
                        "score": item.score,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string(&json!(results))?);
        }
        "rebuild" => {
            let memory_dir = PathBuf::from(required_flag(&args, "--memory-dir")?);
            let index = KnowledgeIndex::rebuild_from_mv2(&memory_dir)?;
            println!(
                "{}",
                serde_json::to_string(&json!({"ok": true, "entries": index.len()}))?
            );
        }
        "languages" => {
            let memory_dir = PathBuf::from(required_flag(&args, "--memory-dir")?);
            std::fs::create_dir_all(&memory_dir)?;
            let catalog = LanguagesCatalog::load_or_fetch(&memory_dir)?;
            let languages: Vec<_> = catalog
                .list()
                .iter()
                .map(|entry| {
                    json!({
                        "key": entry.key,
                        "name": entry.name,
                        "resources": entry.resources.len(),
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string(&json!({"ok": true, "languages": languages}))?
            );
        }
        "status" => {
            let memory_dir = PathBuf::from(required_flag(&args, "--memory-dir")?);
            let index = KnowledgeIndex::load(&memory_dir)?;
            let manifest_path = memory_dir.join("manifest.json");
            let knowledge_segments = std::fs::read_to_string(&manifest_path)
                .ok()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
                .and_then(|manifest| {
                    manifest
                        .get("knowledge_segments")
                        .and_then(|value| value.as_array())
                        .map(|segments| segments.len())
                })
                .unwrap_or(0);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "ok": true,
                    "entries": index.len(),
                    "knowledge_segments": knowledge_segments,
                    "memory_dir": memory_dir.display().to_string(),
                }))?
            );
        }
        _ => bail!(usage()),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}
