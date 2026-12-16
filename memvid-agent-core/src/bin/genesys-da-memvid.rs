use anyhow::{Context, Result, bail};
use memvid_agent_core::books_memory::ingest_language_books;
use memvid_agent_core::retrieval::KnowledgeIndex;
use serde_json::json;
use std::path::PathBuf;

fn usage() -> &'static str {
    "Uso:\n  genesys-da-memvid download-books --language LANG --limit N --memory-dir DIR\n  genesys-da-memvid search --query TEXT --limit N --memory-dir DIR\n  genesys-da-memvid rebuild --memory-dir DIR"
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
