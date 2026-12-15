use anyhow::{Context, Result, bail};
use memvid_agent_core::{
    agent::Agent,
    config::Config,
    languages_catalog::{LanguagesCatalog, download_language_resources},
    models, shutdown,
    utils::FileLock,
};
use regex::Regex;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
};

fn event(value: Value) {
    println!("{value}");
    let _ = io::stdout().flush();
}

const CODE_PROMPT: &str = "Eres un asistente de programación de Genesys Desktop Agent. Escribe código completo, ejecutable y correcto en un bloque con el lenguaje indicado. Incluye todos los imports necesarios. No necesitas acceso físico ni interactuar con hardware para escribir código. Si el usuario pide un programa interactivo o dice «que pregunte»/«por consola», usa input() para pedir los datos y muestra un ejemplo de entrada y salida. Para calcular edades usa esta fórmula: edad = hoy.year - nacimiento.year - ((hoy.month, hoy.day) < (nacimiento.month, nacimiento.day)). Si pide ejecutarlo, indícale que active el modo agente (🛠) o que lo pida en el sandbox. Responde en español, con una explicación breve.";

const TITLE_PROMPT: &str = "Resume la conversación en un título de 2 a 5 palabras. No uses preguntas, cifras, comillas, markdown ni explicaciones. Ejemplo: pregunta por la temperatura del PC -> Temperatura del ordenador. Ejemplo: función Python para calcular la edad -> Función Python para edad. Responde solo con el título.";

fn usage(value: &memvid_agent_core::generation::GenerationResult) -> Value {
    json!({
        "prompt_tokens": value.prompt_tokens,
        "completion_tokens": value.completion_tokens,
        "elapsed_ms": value.elapsed_ms,
        "tokens_per_second": value.tokens_per_second,
        "n_ctx": value.n_ctx,
    })
}

fn languages(text: &str, filename: Option<&str>) -> Vec<&'static str> {
    let mut found = Vec::new();
    let rules = [
        (
            "python",
            r"(?i)\bpython\b|```py(?:thon)?\b|(?m)^\s*def\s+[a-z_]\w*\s*\(",
            &["py"][..],
        ),
        (
            "rust",
            r"(?i)\brust\b|```rust\b|(?m)^\s*(?:pub\s+)?fn\s+[a-z_]\w*\s*\(",
            &["rs"][..],
        ),
        (
            "javascript",
            r"(?i)\b(?:javascript|node\.js)\b|```(?:javascript|js)\b",
            &["js", "mjs", "cjs"][..],
        ),
        (
            "typescript",
            r"(?i)\btypescript\b|```(?:typescript|ts)\b",
            &["ts", "tsx"][..],
        ),
        (
            "c++",
            r"(?i)c\+\+|```cpp\b",
            &["cpp", "cc", "cxx", "hpp"][..],
        ),
        (
            "c",
            r"(?i)```c(?:\s|$)|\b(?:lenguaje|en|de|con|usar|usando)\s+(?:el\s+lenguaje\s+)?c\b",
            &["c", "h"][..],
        ),
        ("java", r"(?i)\bjava\b|```java\b", &["java"][..]),
        ("go", r"(?i)\b(?:golang|lenguaje go)\b|```go\b", &["go"][..]),
        ("php", r"(?i)\bphp\b|```php\b", &["php"][..]),
        ("c#", r"(?i)c#|```csharp\b", &["cs"][..]),
        (
            "lisp",
            r"(?i)\b(?:lisp|common lisp|scheme|racket|clojure)\b|```(?:lisp|scheme|racket|clojure)\b",
            &[
                "lisp", "lsp", "cl", "el", "scm", "ss", "rkt", "clj", "cljs", "cljc",
            ][..],
        ),
        (
            "haskell",
            r"(?i)\bhaskell\b|```haskell\b",
            &["hs", "lhs"][..],
        ),
        ("ruby", r"(?i)\bruby\b|```ruby\b", &["rb"][..]),
        ("kotlin", r"(?i)\bkotlin\b|```kotlin\b", &["kt", "kts"][..]),
        ("swift", r"(?i)\bswift\b|```swift\b", &["swift"][..]),
        ("scala", r"(?i)\bscala\b|```scala\b", &["scala", "sc"][..]),
        ("lua", r"(?i)\blua\b|```lua\b", &["lua"][..]),
        ("perl", r"(?i)\bperl\b|```perl\b", &["pl", "pm"][..]),
        ("elixir", r"(?i)\belixir\b|```elixir\b", &["ex", "exs"][..]),
        ("dart", r"(?i)\bdart\b|```dart\b", &["dart"][..]),
        (
            "bash",
            r"(?i)\b(?:bash|shell script)\b|```(?:bash|sh)\b",
            &["sh", "bash"][..],
        ),
        ("sql", r"(?i)\bsql\b|```sql\b", &["sql"][..]),
        (
            "fortran",
            r"(?i)\bfortran\b|```fortran\b",
            &["f", "f90", "f95", "f03"][..],
        ),
    ];
    let ext = filename
        .and_then(|s| std::path::Path::new(s).extension())
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    for (name, pattern, extensions) in rules {
        if Regex::new(pattern).unwrap().is_match(text) || extensions.contains(&ext.as_str()) {
            found.push(name);
        }
    }
    if found.contains(&"c++") && ext != "c" && ext != "h" {
        found.retain(|name| *name != "c");
    }
    found
}

fn explicit_language(text: &str) -> Option<String> {
    let normalize = |raw: &str| -> String {
        match raw {
            "cpp" | "cplusplus" => "c++",
            "js" => "javascript",
            "ts" => "typescript",
            "cs" | "csharp" => "c#",
            "common-lisp" | "commonlisp" => "lisp",
            "shell" => "bash",
            _ => raw,
        }
        .to_string()
    };
    // "aprende a programar en python" names the language after "en".
    if let Ok(pattern) =
        Regex::new(r"(?i)\b(?:aprende|aprender|learn)\b[^\n]*?\ben\s+([a-záéíóúñ+#.]+)")
        && let Some(found) = pattern
            .captures(text)
            .and_then(|caps| caps.get(1))
            .map(|m| normalize(&m.as_str().to_lowercase()))
        && !is_learning_stopword(&found)
    {
        return Some(found);
    }
    let pattern = Regex::new(
        r"(?i)\b(?:aprende|aprender|learn)\s+(?:a\s+|de\s+|el\s+|la\s+|sobre\s+)?([a-záéíóúñ+#.]+)",
    )
    .ok()?;
    let raw = pattern
        .captures(text)?
        .get(1)?
        .as_str()
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '¿' | '¡'))
        .to_lowercase();
    let normalized = normalize(&raw);
    if normalized.len() < 2 || is_learning_stopword(&normalized) {
        return None;
    }
    Some(normalized)
}

fn is_learning_stopword(value: &str) -> bool {
    matches!(
        value,
        "a" | "de"
            | "el"
            | "la"
            | "los"
            | "las"
            | "que"
            | "sobre"
            | "un"
            | "una"
            | "programar"
            | "programacion"
            | "programación"
            | "codigo"
            | "código"
            | "lenguaje"
            | "usar"
            | "hacer"
            | "crear"
            | "aprender"
            | "aprende"
    )
}

fn only_learn_request(text: &str) -> bool {
    Regex::new(
        r"(?i)^\s*/?(?:aprende|aprender|learn)\s+(?:a\s+|de\s+|el\s+|la\s+|sobre\s+)?[a-záéíóúñ+#.]+\s*$",
    )
    .map(|pattern| pattern.is_match(text))
    .unwrap_or(false)
}

fn learn(
    agent: &mut Agent,
    config: &mut Config,
    config_path: &std::path::Path,
    langs: Vec<String>,
    force: bool,
) -> Vec<(String, Result<usize>)> {
    let mut results = Vec::new();
    for name in langs {
        if !force && config.languages.installed.iter().any(|s| s == &name) {
            continue;
        }
        event(json!({"type":"status", "text":format!("Buscando documentación de {name}…")}));
        let result = (|| -> Result<usize> {
            let catalog = LanguagesCatalog::load_or_fetch(&config.data_dir)?;
            let lookup = if name == "c#" { "c\\#" } else { name.as_str() };
            let lang = catalog
                .find(lookup)
                .context("lenguaje no disponible en el catálogo")?;
            let entries = download_language_resources(lang, 3)?;
            if entries.is_empty() {
                bail!("no se descargó documentación compatible");
            }
            let mut count = 0;
            for entry in &entries {
                if agent.store_knowledge_dedup(&entry.source, &entry.content)? {
                    count += 1;
                }
            }
            agent.flush_knowledge()?;
            config.languages.mark_installed(&name);
            config.save_to_path(config_path)?;
            Ok(count)
        })();
        match &result {
            Ok(count) => event(
                json!({"type":"status", "text":format!("{name}: {count} fragmentos incorporados a memoria")}),
            ),
            Err(e) => event(
                json!({"type":"warning", "text":format!("No se pudo aprender {name}: {e:#}")}),
            ),
        }
        results.push((name, result));
    }
    results
}

/// Bound project ingestion, and never follow symlinks or index hidden/build trees.
fn project_files(root: &std::path::Path) -> Result<Vec<PathBuf>> {
    const EXTS: &[&str] = &[
        "py", "rs", "js", "mjs", "cjs", "ts", "tsx", "c", "h", "cpp", "cc", "cxx", "hpp", "java",
        "go", "php", "cs", "md", "txt", "toml", "json", "yaml", "yml", "html", "css", "sh",
    ];
    const SENSITIVE_NAMES: &[&str] = &[
        ".env",
        ".netrc",
        ".pgpass",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "config.json",
    ];
    const SENSITIVE_SUFFIXES: &[&str] = &[".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"];
    if !root.is_dir() {
        bail!("Selecciona una carpeta de proyecto");
    }
    let mut pending = vec![root.to_path_buf()];
    let mut files = Vec::new();
    let mut total = 0u64;
    let mut visited = 0usize;
    while let Some(dir) = pending.pop() {
        visited += 1;
        if visited > 5000 {
            break;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        let mut entries = match entries.collect::<std::io::Result<Vec<_>>>() {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().to_string();
            let lower = name.to_lowercase();
            if name.starts_with('.')
                || SENSITIVE_NAMES.contains(&lower.as_str())
                || SENSITIVE_SUFFIXES
                    .iter()
                    .any(|suffix| lower.ends_with(suffix))
                || matches!(
                    name.as_str(),
                    "target"
                        | "node_modules"
                        | "vendor"
                        | "dist"
                        | "build"
                        | "__pycache__"
                        | "venv"
                )
            {
                continue;
            }
            let ty = match entry.file_type() {
                Ok(ty) => ty,
                Err(_) => continue,
            };
            if ty.is_dir() {
                pending.push(entry.path());
                continue;
            }
            if !ty.is_file() {
                continue;
            }
            let path = entry.path();
            let extension = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !EXTS.contains(&extension.as_str()) {
                continue;
            }
            let size = match entry.metadata() {
                Ok(metadata) => metadata.len(),
                Err(_) => continue,
            };
            if size > 512 * 1024 || total + size > 8 * 1024 * 1024 {
                continue;
            }
            total += size;
            files.push(path);
            if files.len() == 200 {
                return Ok(files);
            }
        }
    }
    Ok(files)
}

/// Recover prior aten-ia conversations once, without changing their .mv2 files.
fn legacy_history(data_dir: &std::path::Path) -> Result<Vec<Value>> {
    use memvid_agent_core::memvid::reader::Reader;
    let manifest: Value = serde_json::from_slice(&std::fs::read(data_dir.join("manifest.json"))?)?;
    let mut result = Vec::new();
    let mut seen = std::collections::HashSet::new();
    if let Some(segments) = manifest["conversation_segments"].as_array() {
        for segment in segments {
            let filename = segment["filename"]
                .as_str()
                .context("Segmento sin nombre")?;
            if !seen.insert(filename.to_string()) {
                continue;
            }
            let name = std::path::Path::new(filename);
            anyhow::ensure!(
                name.components().count() == 1,
                "Nombre de segmento inválido"
            );
            let mut reader = Reader::open(data_dir.join("conversations").join(name))?;
            for frame in reader.enumerate()? {
                let raw = reader.read_text(frame.id)?;
                let batch: Value = serde_json::from_str(&raw)?;
                if let Some(messages) = batch["messages"].as_array() {
                    for message in messages {
                        let role = message["role"].as_str().unwrap_or("").to_lowercase();
                        if matches!(role.as_str(), "user" | "assistant") {
                            result.push(json!({"role":role, "text":message["content"].as_str().unwrap_or(""),
                                               "timestamp":message["timestamp"].as_str().unwrap_or("")}));
                        }
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Old versions stored generic template names for catalog models. Use the
/// embedded GGUF template at runtime without rewriting the user's config.
/// A `manual:` prefix keeps an explicit user override intact.
fn migrate_catalog_template(config: &mut Config) {
    let catalog = memvid_agent_core::models_catalog::ModelsCatalog::load();
    if let Some(entry) = catalog
        .list()
        .iter()
        .find(|entry| entry.name == config.model.name)
    {
        let previous = match entry.id.as_str() {
            "llama-3.2-1b" | "llama-3.2-3b" | "codellama-7b" => "llama3",
            "mistral-7b" => "mistral",
            _ => "chatml",
        };
        if config.model.chat_template == previous {
            config.model.chat_template = "auto".into();
        }
    }
}

fn run() -> Result<()> {
    shutdown::install_handlers();
    let base = std::env::var_os("GENESYS_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".local/share/genesys-da")
        });
    std::fs::create_dir_all(&base)?;
    let config_path = base.join("config.json");
    let mut config = if config_path.exists() {
        Config::load_or_create_with_path(&config_path)?
    } else {
        let mut c = Config {
            data_dir: base.join("memory"),
            ..Config::default()
        };
        c.model.path = base
            .join("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
            .to_string_lossy()
            .into_owned();
        c.model.name = "Qwen2.5-1.5B-Instruct".into();
        c.model.download_url = Some("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf".into());
        c.model.sha256 =
            Some("6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e".into());
        c.model.n_ctx = 4096;
        c.generation.max_tokens = 1024;
        c.generation.temp = 0.6;
        c.developer_prompt = Some("Eres Genesys Desktop Agent, una asistente local. Responde en español, de forma clara y concisa. Si no sabes algo, dilo.".into());
        c.save_to_path(&config_path)?;
        Config::load_or_create_with_path(&config_path)?
    };
    if let Ok(value) = std::env::var("GENESYS_N_GPU_LAYERS")
        && let Ok(layers) = value.parse::<u32>()
    {
        config.model.n_gpu_layers = layers;
    }
    migrate_catalog_template(&mut config);
    config.validate()?;
    let _lock = FileLock::acquire(&config.data_dir)?;
    event(
        json!({"type":"status", "text":"Preparando el modelo; la primera descarga puede tardar…"}),
    );
    models::ensure_model_with_progress(&config.model, |downloaded, total| {
        event(json!({"type":"download", "downloaded":downloaded, "total":total}));
    })?;
    anyhow::ensure!(
        !shutdown::is_shutdown_requested(),
        "Descarga cancelada por el usuario"
    );
    event(json!({"type":"status", "text":"Cargando el modelo…"}));
    let mut agent = Agent::init(&config)?;
    match legacy_history(&config.data_dir) {
        Ok(messages) => event(json!({"type":"legacy_history", "messages":messages})),
        Err(e) => event(
            json!({"type":"warning", "text":format!("No se pudo importar el historial anterior: {e:#}")}),
        ),
    }
    event(
        json!({"type":"ready", "text":format!("Lista · {}", config.model.name),
                 "n_ctx":config.model.n_ctx,
                 "gpu_layers_requested":config.model.n_gpu_layers,
                 "gpu_offload_supported":memvid_agent_core::llama::context::LlamaContext::supports_gpu_offload(),
                 "n_batch":agent.n_batch(),
                 "chat_template":config.model.chat_template}),
    );
    for line in io::stdin().lock().lines() {
        let line = line?;
        let outcome = (|| -> Result<()> {
            let request: Value = serde_json::from_str(&line)?;
            match request["action"].as_str().unwrap_or("") {
                "chat" => {
                    let text = request["text"].as_str().context("Falta el mensaje")?.trim();
                    if text.is_empty() {
                        bail!("El mensaje está vacío");
                    }
                    let mut langs: Vec<String> = languages(text, None)
                        .into_iter()
                        .map(str::to_string)
                        .collect();
                    let explicit = explicit_language(text);
                    if let Some(ref name) = explicit
                        && !langs.iter().any(|existing| existing == name)
                    {
                        langs.push(name.clone());
                    }
                    let learn_results = learn(
                        &mut agent,
                        &mut config,
                        &config_path,
                        langs,
                        explicit.is_some(),
                    );
                    if explicit.is_some() && only_learn_request(text) {
                        let mut parts = Vec::new();
                        for (name, result) in &learn_results {
                            match result {
                                Ok(0) => parts.push(format!(
                                    "La documentación de {name} ya estaba en memoria; no hay fragmentos nuevos."
                                )),
                                Ok(count) => parts.push(format!(
                                    "He incorporado {count} fragmentos de {name} a la memoria."
                                )),
                                Err(e) => parts.push(format!("No pude aprender {name}: {e:#}")),
                            }
                        }
                        if parts.is_empty() {
                            parts.push("No encontré documentación para ese lenguaje.".to_string());
                        }
                        parts.push(
                            "Pregúntame lo que quieras sobre ese lenguaje y usaré la documentación aprendida."
                                .to_string(),
                        );
                        let answer = parts.join("\n");
                        event(json!({"type":"answer", "text":answer}));
                        agent.record_exchange(text, &answer)?;
                        return Ok(());
                    }
                    event(json!({"type":"status", "text":"Pensando…"}));
                    let history = request["history"].as_array().cloned().unwrap_or_default();
                    use memvid_agent_core::types::{Message, MessageRole};
                    let messages: Vec<Message> = history
                        .iter()
                        .rev()
                        .take(40)
                        .rev()
                        .filter_map(|m| {
                            let role = match m["role"].as_str()? {
                                "user" => MessageRole::User,
                                "assistant" | "tool" => MessageRole::Assistant,
                                _ => return None,
                            };
                            Some(Message {
                                role,
                                content: m["text"].as_str()?.chars().take(8000).collect(),
                                timestamp: chrono::Utc::now(),
                                tokens: None,
                            })
                        })
                        .collect();
                    let result = agent.chat_with_history(&messages, text)?;
                    let stats = usage(&result);
                    event(json!({"type":"answer", "text":result.response, "usage":stats}));
                }
                "code" => {
                    let text = request["text"].as_str().context("Falta el mensaje")?.trim();
                    if text.is_empty() {
                        bail!("El mensaje está vacío");
                    }
                    let max_tokens = request["max_tokens"].as_u64().unwrap_or(512) as u32;
                    let temperature = request["temperature"].as_f64().unwrap_or(0.2) as f32;
                    event(json!({"type":"status", "text":"Escribiendo código…"}));
                    let result =
                        agent.complete_with_system(CODE_PROMPT, text, max_tokens, temperature)?;
                    let stats = usage(&result);
                    event(json!({"type":"answer", "text":result.response, "usage":stats}));
                }
                "title" => {
                    let text = request["text"].as_str().context("Falta el texto")?;
                    // Reasoning models may spend a few hundred tokens on the
                    // chain of thought before emitting the title. The previous
                    // 24-token budget produced empty titles for LFM2.5.
                    let result = agent.complete_with_system(TITLE_PROMPT, text, 512, 0.3)?;
                    let stats = usage(&result);
                    event(json!({
                        "type":"title",
                        "id":request["id"].as_str().unwrap_or(""),
                        "text":result.response.trim(),
                        "usage":stats
                    }));
                }
                "plan" => {
                    let system = request["system"].as_str().context("Falta el sistema")?;
                    let text = request["text"].as_str().context("Falta el texto")?;
                    let max_tokens = request["max_tokens"].as_u64().unwrap_or(320) as u32;
                    let temperature = request["temperature"].as_f64().unwrap_or(0.1) as f32;
                    let result =
                        agent.complete_with_system(system, text, max_tokens, temperature)?;
                    let stats = usage(&result);
                    event(json!({
                        "type":"plan",
                        "id":request["id"].as_str().unwrap_or(""),
                        "text":result.response,
                        "usage":stats
                    }));
                }
                "file" => {
                    let path = request["path"].as_str().context("Falta el archivo")?;
                    let file = std::path::Path::new(path);
                    let extracted = agent.ingest_file(file)?;
                    event(
                        json!({"type":"status", "text":format!("Archivo indexado: {}", file.display())}),
                    );
                    let file_langs: Vec<String> = languages(&extracted.content, Some(path))
                        .into_iter()
                        .map(str::to_string)
                        .collect();
                    learn(&mut agent, &mut config, &config_path, file_langs, false);
                    agent.flush_knowledge()?;
                    event(json!({"type":"done", "text":"Archivo incorporado a memoria"}));
                }
                "project" => {
                    let path = request["path"].as_str().context("Falta la carpeta")?;
                    let root = std::path::Path::new(path);
                    let files = project_files(root)?;
                    if files.is_empty() {
                        bail!("No se encontraron archivos de código o texto compatibles");
                    }
                    event(
                        json!({"type":"status", "text":format!("Analizando {} archivos del proyecto…", files.len())}),
                    );
                    let mut detected: Vec<String> = Vec::new();
                    for file in &files {
                        if let Ok(content) = std::fs::read_to_string(file) {
                            for language in languages(&content, file.to_str()) {
                                let language = language.to_string();
                                if !detected.contains(&language) {
                                    detected.push(language);
                                }
                            }
                        }
                    }
                    learn(&mut agent, &mut config, &config_path, detected, false);
                    let opts = memvid_agent_core::types::ChunkOptions {
                        max_size: 4000,
                        overlap: 600,
                        strategy: memvid_agent_core::types::ChunkStrategy::Heading,
                    };
                    let mut count = 0;
                    for file in &files {
                        if let Ok(content) = std::fs::read_to_string(file) {
                            let relative = file.strip_prefix(root).unwrap_or(file);
                            agent.store_knowledge_chunked(
                                &format!(
                                    "proyecto/{}/{}",
                                    root.file_name().unwrap_or_default().to_string_lossy(),
                                    relative.display()
                                ),
                                &content,
                                &opts,
                            )?;
                            count += 1;
                        }
                    }
                    agent.flush_knowledge()?;
                    event(
                        json!({"type":"done", "text":format!("Proyecto indexado: {count} archivos. Ya puedes preguntarme por él.")}),
                    );
                }
                "quit" => return Ok(()),
                _ => bail!("Acción desconocida"),
            }
            Ok(())
        })();
        if let Err(e) = outcome {
            event(json!({"type":"error", "text":format!("{e:#}")}));
        }
        if serde_json::from_str::<Value>(&line)
            .ok()
            .and_then(|v| v["action"].as_str().map(str::to_owned))
            .as_deref()
            == Some("quit")
        {
            break;
        }
    }
    Ok(())
}
#[cfg(target_os = "linux")]
fn exit_with_parent() {
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
        // The parent may have died before prctl was called.
        if libc::getppid() == 1 {
            std::process::exit(1);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn exit_with_parent() {}

fn main() {
    exit_with_parent();
    if let Err(e) = run() {
        event(json!({"type":"error", "text":format!("{e:#}")}));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        explicit_language, languages, migrate_catalog_template, only_learn_request, project_files,
    };
    use memvid_agent_core::config::Config;

    #[test]
    fn migrates_old_catalog_defaults_but_respects_manual_and_custom_models() {
        let mut config = Config::default();
        config.model.name = "Gemma-3-4B-Instruct".into();
        config.model.chat_template = "chatml".into();
        migrate_catalog_template(&mut config);
        assert_eq!(config.model.chat_template, "auto");
        config.model.chat_template = "manual:chatml".into();
        migrate_catalog_template(&mut config);
        assert_eq!(config.model.chat_template, "manual:chatml");
        config.model.name = "Modelo personalizado".into();
        config.model.chat_template = "chatml".into();
        migrate_catalog_template(&mut config);
        assert_eq!(config.model.chat_template, "chatml");
    }
    #[test]
    fn detects_text_and_files_without_matching_common_c() {
        assert_eq!(
            languages("Explícame Python y Rust", None),
            vec!["python", "rust"]
        );
        assert_eq!(languages("hola", Some("ejemplo.cpp")), vec!["c++"]);
        assert!(languages("casa y coche", None).is_empty());
        assert_eq!(languages("hazme algo en c", None), vec!["c"]);
        assert_eq!(languages("hazme algo en python", None), vec!["python"]);
        assert!(languages("c++", None).contains(&"c++"));
        assert_eq!(languages("haz un programa en c++", None), vec!["c++"]);
        assert_eq!(languages("aprende lisp", None), vec!["lisp"]);
        assert_eq!(languages("common lisp", None), vec!["lisp"]);
        assert_eq!(languages("haskell y ruby", None), vec!["haskell", "ruby"]);
    }

    #[test]
    fn detects_explicit_learning_requests() {
        assert_eq!(explicit_language("aprende de c++"), Some("c++".to_string()));
        assert_eq!(explicit_language("aprende lisp"), Some("lisp".to_string()));
        assert_eq!(
            explicit_language("aprende python"),
            Some("python".to_string())
        );
        assert_eq!(
            explicit_language("aprende a programar en python"),
            Some("python".to_string())
        );
        assert_eq!(
            explicit_language("aprende de lisp"),
            Some("lisp".to_string())
        );
        assert_eq!(
            explicit_language("aprende python."),
            Some("python".to_string())
        );
        assert_eq!(explicit_language("aprende a programar"), None);
        assert!(only_learn_request("aprende de c++"));
        assert!(only_learn_request("aprende lisp"));
        assert!(!only_learn_request(
            "aprende python y explícame los decoradores"
        ));
    }

    #[test]
    fn project_skips_hidden_build_trees_and_symlinks() {
        let root = std::env::temp_dir().join(format!("genesys-da-project-{}", std::process::id()));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join("src/main.py"), "print('hola')").unwrap();
        std::fs::write(root.join("credentials.json"), "secret").unwrap();
        std::fs::write(root.join("secrets.yaml"), "secret").unwrap();
        std::fs::write(root.join("config.json"), "secret").unwrap();
        std::fs::write(root.join("target/ignored.py"), "ignore").unwrap();
        std::fs::write(root.join(".git/secret.py"), "ignore").unwrap();
        std::fs::write(root.join("large.py"), vec![b'x'; 512 * 1024 + 1]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc/passwd", root.join("link.py")).unwrap();
        let files = project_files(&root).unwrap();
        assert_eq!(files, vec![root.join("src/main.py")]);
        std::fs::remove_dir_all(root).unwrap();
    }
}
