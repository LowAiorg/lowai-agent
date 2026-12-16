use crate::chunker;
use crate::languages_catalog::fold_accents;
use crate::types::{ChunkOptions, ChunkStrategy, KnowledgeEntry};
use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

const JSONL_FILENAME: &str = "knowledge_index.jsonl";
const TOMBSTONES_FILENAME: &str = "knowledge_tombstones.jsonl";

fn normalize_text(text: &str) -> String {
    fold_accents(&text.to_lowercase())
}

fn is_stopword(token: &str) -> bool {
    matches!(
        token,
        "a" | "al"
            | "algo"
            | "algun"
            | "alguna"
            | "algunas"
            | "alguno"
            | "algunos"
            | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "by"
            | "como"
            | "con"
            | "cual"
            | "cuales"
            | "cuando"
            | "de"
            | "del"
            | "desde"
            | "donde"
            | "durante"
            | "e"
            | "el"
            | "ella"
            | "ellas"
            | "ellos"
            | "en"
            | "entre"
            | "era"
            | "eran"
            | "es"
            | "esa"
            | "esas"
            | "ese"
            | "eso"
            | "esos"
            | "esta"
            | "estaba"
            | "estado"
            | "estamos"
            | "estan"
            | "estar"
            | "estas"
            | "este"
            | "esto"
            | "estos"
            | "for"
            | "from"
            | "fue"
            | "fueron"
            | "ha"
            | "habia"
            | "han"
            | "has"
            | "hasta"
            | "hay"
            | "have"
            | "her"
            | "his"
            | "in"
            | "is"
            | "it"
            | "its"
            | "la"
            | "las"
            | "le"
            | "les"
            | "lo"
            | "los"
            | "mas"
            | "me"
            | "mi"
            | "mis"
            | "mucho"
            | "muy"
            | "nada"
            | "ni"
            | "no"
            | "nos"
            | "not"
            | "o"
            | "of"
            | "on"
            | "or"
            | "otra"
            | "otro"
            | "our"
            | "para"
            | "pero"
            | "poco"
            | "por"
            | "porque"
            | "que"
            | "quien"
            | "se"
            | "ser"
            | "si"
            | "sin"
            | "sobre"
            | "son"
            | "su"
            | "sus"
            | "te"
            | "that"
            | "the"
            | "this"
            | "ti"
            | "tiene"
            | "tienen"
            | "to"
            | "todo"
            | "todos"
            | "tu"
            | "tus"
            | "un"
            | "una"
            | "unas"
            | "uno"
            | "unos"
            | "was"
            | "were"
            | "with"
            | "y"
            | "ya"
            | "yo"
            | "you"
            | "your"
    )
}

fn tokenize(text: &str) -> Vec<String> {
    normalize_text(text)
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '+' || c == '#'))
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect()
}

fn query_expansions(term: &str) -> &'static [&'static str] {
    match term {
        "diccionario" => &["dictionary", "dict"],
        "diccionarios" => &["dictionary", "dictionaries", "dict"],
        "lista" | "listas" => &["list", "lists"],
        "funcion" | "funciones" => &["function", "functions", "def"],
        "variable" | "variables" => &["variable", "variables"],
        "puntero" | "punteros" => &["pointer", "pointers"],
        "arreglo" | "arreglos" => &["array", "arrays"],
        "matriz" | "matrices" => &["array", "matrix", "arrays"],
        "cadena" | "cadenas" => &["string", "strings"],
        "texto" => &["text", "string"],
        "bucle" | "bucles" | "ciclo" => &["loop", "loops"],
        "clase" | "clases" => &["class", "classes"],
        "objeto" => &["object", "objects"],
        "metodo" | "metodos" => &["method", "methods"],
        "modulo" | "modulos" => &["module", "modules"],
        "paquete" => &["package", "packages"],
        "archivo" | "archivos" | "fichero" => &["file", "files"],
        "leer" => &["read", "reads", "reading"],
        "escribir" => &["write", "writes", "writing", "written"],
        "compilar" => &["compile", "compiler", "compilation"],
        "compilador" => &["compiler", "compile"],
        "depurar" => &["debug", "debugger"],
        "depuracion" => &["debug", "debugging"],
        "depurador" => &["debugger", "debug"],
        "error" | "errores" => &["error", "errors"],
        "excepcion" | "excepciones" => &["exception", "exceptions"],
        "memoria" => &["memory"],
        "asignar" => &["allocate", "allocation", "assign"],
        "asignacion" => &["allocation", "assignment"],
        "reservar" => &["allocate", "allocation", "malloc"],
        "liberar" => &["free", "release"],
        "recursion" => &["recursion", "recursive"],
        "recursivo" | "recursiva" => &["recursive", "recursion"],
        "ordenar" => &["sort", "sorting"],
        "ordenacion" => &["sorting", "sort"],
        "buscar" => &["search", "searching", "find"],
        "busqueda" => &["search", "searching", "lookup"],
        "entero" | "enteros" => &["integer", "int"],
        "flotante" => &["float", "floating"],
        "caracter" => &["char", "character"],
        "caracteres" => &["char", "characters"],
        "estructura" | "estructuras" => &["struct", "structure", "structures"],
        "referencia" | "referencias" => &["reference", "references"],
        "hilo" => &["thread", "threading"],
        "hilos" => &["thread", "threads"],
        "proceso" | "procesos" => &["process", "processes"],
        "fecha" | "fechas" => &["date", "dates", "datetime"],
        "tiempo" => &["time", "datetime"],
        "prueba" => &["test", "testing"],
        "pruebas" => &["test", "tests", "testing"],
        "biblioteca" | "bibliotecas" => &["library", "libraries"],
        "decorador" | "decoradores" => &["decorator", "decorators"],
        "generador" | "generadores" => &["generator", "generators"],
        "iterador" | "iteradores" => &["iterator", "iterators"],
        "contexto" => &["context"],
        "concurrencia" => &["concurrency", "concurrent"],
        "servidor" | "servidores" => &["server", "servers"],
        "cliente" => &["client", "clients"],
        "interfaz" => &["interface", "interfaces"],
        "herencia" => &["inheritance", "inherit"],
        "heredar" => &["inherit", "inheritance"],
        "argumento" | "argumentos" => &["argument", "arguments"],
        "parametro" | "parametros" => &["parameter", "parameters"],
        "retorno" | "devolver" => &["return"],
        "salida" => &["output"],
        "entrada" => &["input"],
        "encadenar" | "encadenamiento" => &["chain", "chains", "chaining"],
        "llamada" | "llamadas" => &["call", "calls", "called", "calling"],
        "atributo" | "atributos" => &["attribute", "attributes"],
        "definir" | "define" => &["define", "defines", "defined", "definition"],
        "nombre" | "nombres" => &["name", "names"],
        "programa" | "programas" => &["program", "programs"],
        "nivel" | "niveles" => &["level", "levels"],
        "anidado" | "anidada" | "anidados" | "anidadas" => &["nested"],
        "division" | "divisiones" => &["division", "divisions"],
        "parrafo" | "parrafos" => &["paragraph", "paragraphs"],
        "condicion" | "condiciones" => &["condition", "conditions"],
        "contener" => &["contain", "contains"],
        "regresion" | "regresiones" => &["regression", "regressions"],
        "etiqueta" | "etiquetas" => &["label", "labels"],
        "descargar" => &["download", "downloads"],
        "guia" => &["guide", "guides"],
        "estilo" => &["style", "styles"],
        "asume" | "asumir" => &["assume", "assumes"],
        "estandar" | "estandares" => &["standard", "standards"],
        "recomienda" | "recomendar" | "recomendado" | "recomendada" => {
            &["recommend", "recommended", "recommendation"]
        }
        "compilacion" => &["compilation", "compile", "compiler"],
        "ejecutar" | "ejecuta" => &["execute", "executes", "run", "runs"],
        "autor" => &["author", "authors"],
        "marca" | "marcar" => &["mark", "marks", "marked"],
        "resuelto" | "resueltos" => &["resolved", "resolve"],
        "contiene" | "contener" => &["contain", "contains"],
        "informacion" => &["information"],
        "introduccion" => &["introduction"],
        "numero" | "numeros" => &["number", "numbers"],
        "termina" | "terminar" => &["end", "ends", "terminate", "terminates", "terminated"],
        "oracion" | "oraciones" => &["sentence", "sentences"],
        "comando" | "comandos" => &["command", "commands"],
        "utilidad" | "utilidades" => &["utility", "utilities", "tool", "tools"],
        "cambia" => &["change", "changes", "changed", "changing"],
        "valor" | "valores" => &["value", "values"],
        "detiene" | "detener" => &["stop", "stops", "break", "breaks"],
        "monitorear" | "monitorizar" => &["monitor", "monitors", "monitoring"],
        "grafico" => &["graph", "plot", "chart"],
        "graficos" => &["graph", "plots", "charts"],
        "imagen" | "imagenes" => &["image", "images"],
        "datos" => &["data"],
        "base" => &["database"],
        "versionar" | "versionado" | "versionada" => &["version", "versions", "versioning"],
        "version" => &["version", "versions"],
        "lectura" | "lecturas" => &["read", "reads", "reading"],
        "escritura" | "escrituras" => &["write", "writes", "writing", "written"],
        "detectar" | "detecta" | "detectan" => &["detect", "detects", "detecting", "detection"],
        "alternativa" | "alternativo" | "alternativas" => &["alternative", "alternatives"],
        "crecer" => &["grow", "grows", "growing", "growth"],
        "tamano" => &["size", "sizes"],
        "fijo" | "fija" => &["fixed"],
        _ => &[],
    }
}

fn query_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let tokens: Vec<String> = tokenize(query);
    for token in &tokens {
        if is_stopword(token) || terms.contains(token) {
            continue;
        }
        terms.push(token.clone());
        if terms.len() >= 32 {
            break;
        }
    }
    let base = terms.clone();
    for token in &base {
        for extra in query_expansions(token) {
            let extra = extra.to_string();
            if !terms.contains(&extra) {
                terms.push(extra);
                if terms.len() >= 40 {
                    return terms;
                }
            }
        }
    }
    terms
}

fn folded_source_matches(source: &str, filter: &str) -> bool {
    normalize_text(source).contains(&normalize_text(filter))
}

struct EntryCounts<'a> {
    position: usize,
    entry: &'a KnowledgeEntry,
    content: Vec<usize>,
    source: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct ScoredEntry<'a> {
    pub entry: &'a KnowledgeEntry,
    pub score: f32,
}

pub struct KnowledgeIndex {
    entries: Vec<KnowledgeEntry>,
    /// Fast lookup of `(source, checksum)` for O(1) deduplication.
    keys: HashSet<(String, String)>,
    jsonl_path: PathBuf,
    tombstones_path: PathBuf,
}

impl KnowledgeIndex {
    pub fn load(data_dir: &Path) -> Result<Self> {
        let jsonl_path = data_dir.join(JSONL_FILENAME);
        let tombstones_path = data_dir.join(TOMBSTONES_FILENAME);
        let mut entries = if jsonl_path.exists() {
            Self::load_jsonl(&jsonl_path)?
        } else {
            Vec::new()
        };
        let tombstones = Self::load_tombstones(&tombstones_path);
        entries.retain(|e| !tombstones.iter().any(|p| e.source.starts_with(p)));
        let keys = entries
            .iter()
            .map(|e| (e.source.clone(), e.checksum.clone()))
            .collect();

        Ok(Self {
            entries,
            keys,
            jsonl_path,
            tombstones_path,
        })
    }

    pub fn rebuild_from_jsonl(data_dir: &Path) -> Result<Self> {
        Self::load(data_dir)
    }

    pub fn add_entry(&mut self, entry: KnowledgeEntry) -> Result<()> {
        self.keys
            .insert((entry.source.clone(), entry.checksum.clone()));
        self.entries.push(entry.clone());
        self.append_entry_to_jsonl(&entry)
    }

    pub fn add_entries(&mut self, entries: &[KnowledgeEntry]) -> Result<()> {
        for entry in entries {
            self.keys
                .insert((entry.source.clone(), entry.checksum.clone()));
            self.entries.push(entry.clone());
        }
        // Append the new lines (one write + one fsync) instead of rewriting the
        // whole JSONL. The on-disk file already holds the previously-loaded
        // entries, so appending keeps it consistent with the in-memory vec.
        self.append_entries_to_jsonl(entries)
    }

    /// Add an entry only if no existing entry shares the same `(source, checksum)`.
    /// Returns `true` if it was added, `false` if it was a duplicate and skipped.
    ///
    /// Opt-in dedup for re-ingestion (re-fetching a URL, re-ingesting a file):
    /// the plain `add_entry` keeps appending so callers that intentionally store
    /// repeated content (e.g. chunk tests) are unaffected. Linear scan — fine for
    /// the per-document ingestion path; not for bulk inserts of millions.
    pub fn add_entry_dedup(&mut self, entry: KnowledgeEntry) -> Result<bool> {
        if self.contains_entry(&entry) {
            return Ok(false);
        }
        self.add_entry(entry)?;
        Ok(true)
    }

    /// Whether an entry with the same `(source, checksum)` is already indexed.
    pub fn contains_entry(&self, entry: &KnowledgeEntry) -> bool {
        self.keys
            .contains(&(entry.source.clone(), entry.checksum.clone()))
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<&KnowledgeEntry> {
        self.search_with_filter(query, limit, None)
    }

    fn search_scored_with_filter(
        &self,
        query: &str,
        limit: usize,
        source_filter: Option<&str>,
    ) -> Vec<ScoredEntry<'_>> {
        if limit == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let terms = query_terms(query);
        if terms.is_empty() {
            return Vec::new();
        }
        let term_index: HashMap<&str, usize> = terms
            .iter()
            .enumerate()
            .map(|(index, term)| (term.as_str(), index))
            .collect();
        let mut document_frequency = vec![0usize; terms.len()];
        let mut candidates: Vec<EntryCounts<'_>> = Vec::new();

        for (position, entry) in self.entries.iter().enumerate() {
            if let Some(filter) = source_filter
                && !folded_source_matches(&entry.source, filter)
            {
                continue;
            }
            let mut content = vec![0usize; terms.len()];
            let mut source = vec![0usize; terms.len()];
            let mut matched = false;
            for token in tokenize(&entry.content) {
                if let Some(index) = term_index.get(token.as_str()) {
                    content[*index] += 1;
                    matched = true;
                }
            }
            for token in tokenize(&entry.source) {
                if let Some(index) = term_index.get(token.as_str()) {
                    source[*index] += 1;
                    matched = true;
                }
            }
            if !matched {
                continue;
            }
            for index in 0..terms.len() {
                if content[index] > 0 || source[index] > 0 {
                    document_frequency[index] += 1;
                }
            }
            candidates.push(EntryCounts {
                position,
                entry,
                content,
                source,
            });
        }

        let corpus = candidates.len() as f32;
        let mut scored: Vec<(f32, usize, &KnowledgeEntry)> = candidates
            .into_iter()
            .map(|candidate| {
                let mut distinct = 0usize;
                let mut score = 0.0f32;
                for (index, _term) in terms.iter().enumerate() {
                    let content_tf = candidate.content[index] as f32;
                    let source_tf = candidate.source[index] as f32;
                    if content_tf == 0.0 && source_tf == 0.0 {
                        continue;
                    }
                    distinct += 1;
                    let idf =
                        ((corpus + 1.0) / (document_frequency[index] as f32 + 1.0)).ln() + 1.0;
                    let tf = content_tf + source_tf * 2.5;
                    score += idf * (1.0 + tf.ln_1p());
                }
                if distinct > 0 {
                    // Prefer entries covering more distinct query terms over a
                    // single repeated token.
                    score += distinct as f32;
                    if terms.len() > 1 && distinct == terms.len() {
                        score *= 1.25;
                    }
                }
                (score, candidate.position, candidate.entry)
            })
            .filter(|(score, _, _)| *score > 0.0)
            .collect();
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
        });
        scored.truncate(limit);
        scored
            .into_iter()
            .map(|(score, _, entry)| ScoredEntry { entry, score })
            .collect()
    }

    pub fn search_with_scores(&self, query: &str, limit: usize) -> Vec<ScoredEntry<'_>> {
        self.search_scored_with_filter(query, limit, None)
    }

    pub fn search_with_filter(
        &self,
        query: &str,
        limit: usize,
        source_filter: Option<&str>,
    ) -> Vec<&KnowledgeEntry> {
        self.search_scored_with_filter(query, limit, source_filter)
            .into_iter()
            .map(|scored| scored.entry)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[KnowledgeEntry] {
        &self.entries
    }

    /// Add an entry only if no existing entry has the same source URL.
    /// Returns `true` if added, `false` if the URL already exists.
    pub fn add_entry_dedup_url(&mut self, entry: KnowledgeEntry) -> Result<bool> {
        let exists = self.entries.iter().any(|e| e.source == entry.source);
        if exists {
            return Ok(false);
        }
        self.add_entry(entry)?;
        Ok(true)
    }

    /// Remove all entries whose source starts with the given prefix.
    /// Rewrites the full JSONL and records a tombstone so `/reindex` cannot
    /// resurrect entries that are still present in `.mv2` segments.
    pub fn remove_by_source_prefix(&mut self, prefix: &str) -> Result<usize> {
        if !prefix.is_empty() {
            self.record_tombstone(prefix)?;
        }
        let before = self.entries.len();
        self.entries.retain(|e| !e.source.starts_with(prefix));
        let removed = before - self.entries.len();
        if removed > 0 {
            self.keys = self
                .entries
                .iter()
                .map(|e| (e.source.clone(), e.checksum.clone()))
                .collect();
            self.flush_jsonl()?;
        }
        Ok(removed)
    }

    pub fn chunk_text(text: &str) -> Vec<String> {
        let opts = ChunkOptions {
            max_size: 4000,
            overlap: 600,
            strategy: ChunkStrategy::Fixed,
        };
        chunker::chunk_text(text, &opts, "internal")
            .into_iter()
            .map(|c| c.content)
            .collect()
    }

    fn flush_jsonl(&self) -> Result<()> {
        let parent = self.jsonl_path.parent().unwrap_or(Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent)
                .context("Failed to create parent directory for knowledge_index.jsonl")?;
        }
        let uuid = uuid::Uuid::new_v4();
        let temp_path = parent.join(format!(".tmp_{}", uuid));

        let mut out = std::fs::File::create(&temp_path)
            .context("Failed to create temp file for knowledge_index.jsonl")?;
        for entry in &self.entries {
            let line =
                serde_json::to_string(entry).context("Failed to serialize knowledge entry")?;
            writeln!(out, "{}", line).context("Failed to write to knowledge_index.jsonl")?;
        }
        out.sync_all()
            .context("Failed to fsync knowledge_index.jsonl")?;
        drop(out);

        std::fs::rename(&temp_path, &self.jsonl_path)
            .context("Failed to rename knowledge_index.jsonl")?;

        if let Ok(dir) = std::fs::File::open(parent) {
            dir.sync_all().ok();
        }

        Ok(())
    }

    fn append_entry_to_jsonl(&self, entry: &KnowledgeEntry) -> Result<()> {
        let parent = self.jsonl_path.parent().unwrap_or(Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent)
                .context("Failed to create parent directory for knowledge_index.jsonl")?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.jsonl_path)
            .context("Failed to open knowledge_index.jsonl for append")?;
        let line = serde_json::to_string(entry).context("Failed to serialize knowledge entry")?;
        use std::io::Write;
        writeln!(file, "{}", line).context("Failed to write to knowledge_index.jsonl")?;
        file.sync_all()
            .context("Failed to fsync knowledge_index.jsonl")?;
        Ok(())
    }

    /// Append several entries with a single open/write/fsync.
    fn append_entries_to_jsonl(&self, entries: &[KnowledgeEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let parent = self.jsonl_path.parent().unwrap_or(Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent)
                .context("Failed to create parent directory for knowledge_index.jsonl")?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.jsonl_path)
            .context("Failed to open knowledge_index.jsonl for append")?;
        let mut batch = String::new();
        for entry in entries {
            let line =
                serde_json::to_string(entry).context("Failed to serialize knowledge entry")?;
            batch.push_str(&line);
            batch.push('\n');
        }
        file.write_all(batch.as_bytes())
            .context("Failed to write to knowledge_index.jsonl")?;
        file.sync_all()
            .context("Failed to fsync knowledge_index.jsonl")?;
        Ok(())
    }

    fn load_jsonl(path: &Path) -> Result<Vec<KnowledgeEntry>> {
        let file = std::fs::File::open(path).context("Failed to open knowledge_index.jsonl")?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();

        for line in reader.lines() {
            let line = line.context("Failed to read line from knowledge_index.jsonl")?;
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            match serde_json::from_str::<KnowledgeEntry>(&line) {
                Ok(entry) => entries.push(entry),
                Err(e) => {
                    eprintln!("[warn] Skipping malformed knowledge entry: {}", e);
                }
            }
        }

        Ok(entries)
    }

    fn load_tombstones(path: &Path) -> Vec<String> {
        let Ok(content) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        content
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .filter_map(|line| {
                serde_json::from_str::<String>(line)
                    .ok()
                    .or_else(|| Some(line.to_string()))
            })
            .collect()
    }

    fn record_tombstone(&self, prefix: &str) -> Result<()> {
        let existing = Self::load_tombstones(&self.tombstones_path);
        if existing.iter().any(|p| p == prefix) {
            return Ok(());
        }
        let parent = self.tombstones_path.parent().unwrap_or(Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent)
                .context("Failed to create parent directory for tombstones")?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.tombstones_path)
            .context("Failed to open knowledge_tombstones.jsonl")?;
        let line = serde_json::to_string(prefix).context("Failed to serialize tombstone")?;
        writeln!(file, "{}", line).context("Failed to write tombstone")?;
        file.sync_all().context("Failed to fsync tombstones")?;
        Ok(())
    }

    /// Rebuild knowledge_index.jsonl by reading all knowledge .mv2 segments.
    /// Returns a fresh KnowledgeIndex with all entries loaded from the .mv2 files.
    pub fn rebuild_from_mv2(data_dir: &Path) -> Result<Self> {
        use crate::memvid::reader::Reader;
        use crate::types::Manifest;

        let manifest_path = data_dir.join("manifest.json");
        let jsonl_path = data_dir.join(JSONL_FILENAME);
        let tombstones_path = data_dir.join(TOMBSTONES_FILENAME);

        let manifest: Manifest = if manifest_path.exists() {
            let content =
                std::fs::read_to_string(&manifest_path).context("Failed to read manifest.json")?;
            serde_json::from_str(&content).context("Failed to parse manifest.json")?
        } else {
            return Self::load(data_dir);
        };

        let knowledge_dir = data_dir.join("knowledge");
        let mut entries: Vec<KnowledgeEntry> = Vec::new();

        for seg in &manifest.knowledge_segments {
            let seg_path = knowledge_dir.join(&seg.filename);
            if !seg_path.exists() {
                eprintln!("[warn] Knowledge segment not found: {}", seg_path.display());
                continue;
            }

            let mut reader = match Reader::open(&seg_path) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[warn] Failed to open {}: {}", seg_path.display(), e);
                    continue;
                }
            };

            let frames = match reader.enumerate() {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("[warn] Failed to enumerate {}: {}", seg_path.display(), e);
                    continue;
                }
            };

            for frame in &frames {
                let text = match reader.read_text(frame.id) {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                if let Ok(entry) = serde_json::from_str::<KnowledgeEntry>(&text) {
                    entries.push(entry);
                }
            }
        }

        let tombstones = Self::load_tombstones(&tombstones_path);
        entries.retain(|e| !tombstones.iter().any(|p| e.source.starts_with(p)));

        let keys = entries
            .iter()
            .map(|e| (e.source.clone(), e.checksum.clone()))
            .collect();
        let index = Self {
            entries,
            keys,
            jsonl_path,
            tombstones_path,
        };
        index.flush_jsonl()?;
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use uuid::Uuid;

    fn make_entry(source: &str, content: &str) -> KnowledgeEntry {
        KnowledgeEntry {
            id: Uuid::new_v4().to_string(),
            source: source.to_string(),
            content: content.to_string(),
            timestamp: Utc::now(),
            checksum: crate::utils::sha256_digest(content.as_bytes()),
        }
    }

    #[test]
    fn empty_index() {
        let dir = tempfile::tempdir().unwrap();
        let index = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(index.len(), 0);
        assert!(index.is_empty());
    }

    #[test]
    fn add_entry_dedup_skips_same_source_and_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        let e1 = make_entry("doc.txt", "same content");
        assert!(index.add_entry_dedup(e1).unwrap()); // first → stored
        assert_eq!(index.len(), 1);

        let e2 = make_entry("doc.txt", "same content"); // same source+content
        assert!(!index.add_entry_dedup(e2).unwrap()); // duplicate → skipped
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn add_entry_dedup_keeps_distinct_content_and_sources() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        assert!(index.add_entry_dedup(make_entry("a.txt", "alpha")).unwrap());
        // Same source, different content → not a duplicate.
        assert!(index.add_entry_dedup(make_entry("a.txt", "beta")).unwrap());
        // Same content, different source → not a duplicate.
        assert!(index.add_entry_dedup(make_entry("b.txt", "alpha")).unwrap());
        assert_eq!(index.len(), 3);
    }

    #[test]
    fn search_ranks_by_match_count_not_corrupted_by_index_overflow() {
        // Regression for the `matches * 10000 + i` bucket-overflow bug.
        // With >10000 entries, a 1-match late entry used to tie a 2-match
        // early entry. Build exactly that adversarial layout and assert the
        // higher-match entry still wins.
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        // Entry 0: two matches of "needle".
        let mut batch = vec![make_entry("rich", "needle needle in a haystack")];
        // Entries 1..=12000: a single match of "needle" each (later indices).
        for i in 0..12_000 {
            batch.push(make_entry("poor", &format!("needle number {i}")));
        }
        index.add_entries(&batch).unwrap();

        let results = index.search("needle", 5);
        assert!(!results.is_empty());
        // The 2-match entry must rank first despite its low insertion index.
        assert_eq!(
            results[0].source, "rich",
            "two-match entry should outrank every one-match entry"
        );
    }

    #[test]
    fn add_and_search() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        index
            .add_entry(make_entry(
                "python",
                "Python is a programming language for general purpose",
            ))
            .unwrap();
        index
            .add_entry(make_entry("rust", "Rust is a systems programming language"))
            .unwrap();

        assert_eq!(index.len(), 2);

        let results = index.search("python", 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].source, "python");
    }

    #[test]
    fn search_returns_multiple() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        index
            .add_entry(make_entry("python", "Python is great for data science"))
            .unwrap();
        index
            .add_entry(make_entry(
                "python_async",
                "Python async programming with asyncio",
            ))
            .unwrap();
        index
            .add_entry(make_entry("rust", "Rust is great for systems"))
            .unwrap();

        let results = index.search("python", 5);
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|e| e.source.contains("python")));
    }

    #[test]
    fn search_with_limit() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();

        for i in 0..10 {
            index
                .add_entry(make_entry(
                    &format!("src_{}", i),
                    &format!("content about item {}", i),
                ))
                .unwrap();
        }

        let results = index.search("content", 3);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn search_empty_query() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entry(make_entry("test", "some content")).unwrap();
        let results = index.search("", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn no_match_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry("python", "Python is fun"))
            .unwrap();
        let results = index.search("rust", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn persist_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        {
            let mut index = KnowledgeIndex::load(dir.path()).unwrap();
            index
                .add_entry(make_entry("persist", "test persistence"))
                .unwrap();
        }
        {
            let index = KnowledgeIndex::load(dir.path()).unwrap();
            assert_eq!(index.len(), 1);
            assert_eq!(index.entries()[0].source, "persist");
        }
    }

    #[test]
    fn chunk_text_small() {
        let chunks = KnowledgeIndex::chunk_text("hello world");
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].contains("hello world"));
    }

    #[test]
    fn chunk_text_large() {
        let text = "word ".repeat(2000);
        let chunks = KnowledgeIndex::chunk_text(&text);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.len() <= 4000);
        }
    }

    #[test]
    fn chunk_text_overlap() {
        let text = "word ".repeat(5000);
        let chunks = KnowledgeIndex::chunk_text(&text);
        assert!(chunks.len() >= 2);
    }

    #[test]
    fn rebuild_from_jsonl_recovers_data() {
        let dir = tempfile::tempdir().unwrap();
        let entries_count;
        {
            let mut index = KnowledgeIndex::load(dir.path()).unwrap();
            index.add_entry(make_entry("src1", "content1")).unwrap();
            index.add_entry(make_entry("src2", "content2")).unwrap();
            entries_count = index.len();
            drop(index);
        }
        let rebuilt = KnowledgeIndex::rebuild_from_jsonl(dir.path()).unwrap();
        assert_eq!(rebuilt.len(), entries_count);
    }

    #[test]
    fn add_entries_empty_list() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entries(&[]).unwrap();
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn add_entries_single() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entries(&[make_entry("src", "content")]).unwrap();
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn add_entries_persists_incrementally_to_jsonl() {
        // R1: add_entries appends to the JSONL instead of rewriting it. Verify
        // the entries survive a reload from disk (i.e. they were persisted).
        let dir = tempfile::tempdir().unwrap();
        {
            let mut index = KnowledgeIndex::load(dir.path()).unwrap();
            index
                .add_entries(&[make_entry("a", "alpha"), make_entry("b", "beta")])
                .unwrap();
            // A second batch must append, not clobber the first.
            index.add_entries(&[make_entry("c", "gamma")]).unwrap();
        }
        let reloaded = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert_eq!(reloaded.search("beta", 5).len(), 1);
        assert_eq!(reloaded.search("gamma", 5).len(), 1);
    }

    #[test]
    fn add_entries_multiple() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entries(&[
                make_entry("a", "alpha"),
                make_entry("b", "beta"),
                make_entry("c", "gamma"),
            ])
            .unwrap();
        assert_eq!(index.len(), 3);
    }

    #[test]
    fn search_special_chars() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry("test", "hello (world) [test] {foo} &bar$"))
            .unwrap();
        let results = index.search("world", 5);
        assert_eq!(results.len(), 1);
        let results = index.search("(world)", 5);
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn search_whitespace_query() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entry(make_entry("test", "hello world")).unwrap();
        let results = index.search("   ", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn search_unicode() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entry(make_entry("es", "ñoño y café")).unwrap();
        let results = index.search("ñoño", 5);
        assert_eq!(results.len(), 1);
        let results = index.search("café", 5);
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn search_scoring_by_match_count() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry("a", "python python python"))
            .unwrap();
        index.add_entry(make_entry("b", "python is fun")).unwrap();
        let results = index.search("python", 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].source, "a");
    }

    #[test]
    fn search_normalizes_accents_delimiters_and_stopwords() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry(
                "docs/python",
                "Programación en C++ con café, listas y color_azul. Un osito.",
            ))
            .unwrap();
        index
            .add_entry(make_entry("docs/animal", "El oso vive en el bosque."))
            .unwrap();

        assert_eq!(index.search("programacion c++", 5).len(), 1);
        assert_eq!(index.search("cafe", 5).len(), 1);
        assert_eq!(index.search("(café)", 5).len(), 1);
        assert_eq!(index.search("c++", 5).len(), 1);
        assert_eq!(index.search("color", 5).len(), 0);
        assert_eq!(index.search("oso", 5).len(), 1);
        assert_eq!(index.search("oso", 5)[0].source, "docs/animal");
        assert!(index.search("de la", 5).is_empty());
    }

    #[test]
    fn search_expands_spanish_terms_to_english_books() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry(
                "python/book",
                "A dictionary maps keys to values. A function is defined with def.",
            ))
            .unwrap();
        index
            .add_entry(make_entry(
                "c/pointers",
                "Pointers store memory addresses and use malloc.",
            ))
            .unwrap();

        let dictionary = index.search("¿Qué es un diccionario en Python?", 5);
        assert_eq!(dictionary.len(), 1);
        assert_eq!(dictionary[0].source, "python/book");
        let function = index.search("¿Cómo se define una función?", 5);
        assert_eq!(function.len(), 1);
        assert_eq!(function[0].source, "python/book");
        let pointer = index.search("¿Qué es un puntero?", 5);
        assert_eq!(pointer.len(), 1);
        assert_eq!(pointer[0].source, "c/pointers");
    }

    #[test]
    fn search_prefers_distinct_terms_and_scores_are_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index
            .add_entry(make_entry("repeat", "python python python"))
            .unwrap();
        index
            .add_entry(make_entry("distinct", "python list comprehension"))
            .unwrap();
        let results = index.search("python list", 5);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].source, "distinct");
        let scored = index.search_with_scores("python list", 5);
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].entry.source, "distinct");
        assert!(scored[0].score > scored[1].score);
        assert!(scored.iter().all(|item| item.score > 0.0));
    }

    #[test]
    fn chunk_text_empty() {
        let chunks = KnowledgeIndex::chunk_text("");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "");
    }

    #[test]
    fn chunk_text_single_char() {
        let chunks = KnowledgeIndex::chunk_text("a");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "a");
    }

    #[test]
    fn load_jsonl_with_empty_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("knowledge_index.jsonl");
        std::fs::write(&path, "").unwrap();
        let index = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn load_jsonl_with_malformed_lines_skips_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("knowledge_index.jsonl");
        std::fs::write(&path, "{valid}\nnot json\n{\"also\": \"invalid\"\n").unwrap();
        let index = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn entries_iterator() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entry(make_entry("a", "alpha")).unwrap();
        index.add_entry(make_entry("b", "beta")).unwrap();
        let entries: Vec<_> = index.entries().iter().map(|e| e.source.as_str()).collect();
        assert_eq!(entries, vec!["a", "b"]);
    }

    #[test]
    fn rebuild_from_jsonl_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let index = KnowledgeIndex::rebuild_from_jsonl(dir.path()).unwrap();
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn tombstone_filters_entries_on_reload() {
        let dir = tempfile::tempdir().unwrap();
        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        index.add_entry(make_entry("rust/a", "alpha")).unwrap();
        index.add_entry(make_entry("python/b", "beta")).unwrap();
        assert_eq!(index.remove_by_source_prefix("rust/").unwrap(), 1);

        // Simulate a stale/restored JSONL entry that is still in the tombstoned
        // source: loading must filter it out.
        {
            use std::io::Write;
            let line = serde_json::to_string(&make_entry("rust/a", "alpha")).unwrap();
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(dir.path().join("knowledge_index.jsonl"))
                .unwrap();
            writeln!(f, "{line}").unwrap();
        }

        let reloaded = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded.entries()[0].source, "python/b");
    }

    #[test]
    fn tombstone_prevents_reindex_resurrection() {
        use crate::memvid::writer::MemvidWriter;
        use crate::types::WriterConfig;

        let dir = tempfile::tempdir().unwrap();
        let mut writer = MemvidWriter::init(WriterConfig {
            data_dir: dir.path().to_path_buf(),
            ..Default::default()
        })
        .unwrap();
        writer
            .append_knowledge(make_entry("rust/a", "alpha"))
            .unwrap();
        writer
            .append_knowledge(make_entry("python/b", "beta"))
            .unwrap();
        writer.flush_knowledge().unwrap();
        drop(writer);

        let mut index = KnowledgeIndex::load(dir.path()).unwrap();
        assert_eq!(index.remove_by_source_prefix("rust/").unwrap(), 0);
        assert_eq!(index.len(), 0);

        let rebuilt = KnowledgeIndex::rebuild_from_mv2(dir.path()).unwrap();
        assert_eq!(rebuilt.len(), 1);
        assert_eq!(rebuilt.entries()[0].source, "python/b");
    }
}
