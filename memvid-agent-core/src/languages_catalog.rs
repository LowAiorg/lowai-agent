use crate::chunker;
use crate::types::{ChunkOptions, ChunkStrategy, KnowledgeEntry};
use crate::utils;
use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Duration;
use uuid::Uuid;

const CATALOG_URL: &str = "https://raw.githubusercontent.com/EbookFoundation/free-programming-books/main/books/free-programming-books-langs.md";
const CATALOG_CACHE_FILENAME: &str = "languages_catalog.json";
const MAX_RESOURCE_BYTES: u64 = 5 * 1024 * 1024;

fn download_agent() -> ureq::Agent {
    let config = ureq::config::Config::builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build();
    ureq::Agent::new_with_config(config)
}

pub(crate) fn fold_accents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        out.push(match c {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'ā' | 'ă' | 'ą' | 'ǎ' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'ī' | 'ĭ' | 'į' | 'ǐ' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ō' | 'ŏ' | 'ő' | 'ǒ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ǔ' | 'ų' => 'u',
            'ñ' | 'ń' | 'ň' | 'ņ' => 'n',
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
            'ß' => 's',
            _ => c,
        });
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceEntry {
    pub title: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageEntry {
    pub key: String,
    pub name: String,
    pub resources: Vec<ResourceEntry>,
}

pub struct LanguagesCatalog {
    entries: Vec<LanguageEntry>,
}

impl LanguagesCatalog {
    pub fn load_or_fetch(data_dir: &Path) -> Result<Self> {
        let cache_path = data_dir.join(CATALOG_CACHE_FILENAME);

        if cache_path.exists() {
            if let Ok(catalog) = Self::load_cache(&cache_path) {
                if !catalog.is_empty() {
                    return Ok(catalog);
                }
                eprintln!("[warn] Cache vacía, re-fetching catalog…");
            } else {
                eprintln!("[warn] Cache corrupted, re-fetching catalog…");
            }
        }

        let catalog = Self::fetch()?;
        if let Err(e) = catalog.save_cache(&cache_path) {
            eprintln!("[warn] Failed to cache catalog: {}", e);
        }
        Ok(catalog)
    }

    fn load_cache(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path).context("Failed to read catalog cache")?;
        let entries: Vec<LanguageEntry> =
            serde_json::from_str(&content).context("Failed to parse catalog cache")?;
        Ok(Self { entries })
    }

    fn save_cache(&self, path: &Path) -> Result<()> {
        let content =
            serde_json::to_string_pretty(&self.entries).context("Failed to serialize catalog")?;
        utils::atomic_write(path, content)?;
        Ok(())
    }

    fn fetch() -> Result<Self> {
        let resp = download_agent()
            .get(CATALOG_URL)
            .call()
            .context("Failed to fetch free-programming-books catalog")?;

        let body = resp
            .into_body()
            .read_to_string()
            .context("Failed to read catalog response body")?;

        Self::parse(&body)
    }

    fn parse(markdown: &str) -> Result<Self> {
        let lang_re = Regex::new(r"^###\s+(.+)$")
            .map_err(|e| anyhow::anyhow!("Invalid lang regex: {}", e))?;
        let link_re = Regex::new(r"^\s*\*\s+\[([^\]]+)\]\(([^)]+)\)")
            .map_err(|e| anyhow::anyhow!("Invalid link regex: {}", e))?;

        let mut entries = Vec::new();
        let mut current_name: Option<String> = None;
        let mut current_resources: Vec<ResourceEntry> = Vec::new();

        for line in markdown.lines() {
            if let Some(caps) = lang_re.captures(line) {
                if let Some(name) = current_name.take()
                    && !current_resources.is_empty()
                {
                    entries.push(LanguageEntry {
                        key: name.to_lowercase().replace(' ', "-"),
                        name,
                        resources: std::mem::take(&mut current_resources),
                    });
                }
                current_name = Some(strip_html(&caps[1]));
            } else if let Some(caps) = link_re.captures(line) {
                let title = caps[1].to_string();
                let url = caps[2].to_string();
                if !url.is_empty() && !title.is_empty() {
                    current_resources.push(ResourceEntry { title, url });
                }
            }
        }

        if let Some(name) = current_name
            && !current_resources.is_empty()
        {
            entries.push(LanguageEntry {
                key: name.to_lowercase().replace(' ', "-"),
                name,
                resources: current_resources,
            });
        }

        Ok(Self { entries })
    }

    pub fn list(&self) -> &[LanguageEntry] {
        &self.entries
    }

    pub fn find(&self, key_or_name: &str) -> Option<&LanguageEntry> {
        let lower = key_or_name.to_lowercase();
        let folded = fold_accents(&lower);
        let alias = match folded.as_str() {
            "cpp" | "cplusplus" | "c-plus-plus" => "c++",
            "py" => "python",
            "golang" => "go",
            "js" => "javascript",
            "ts" => "typescript",
            "csharp" => "c#",
            _ => folded.as_str(),
        };
        self.entries.iter().find(|e| {
            let name_folded = fold_accents(&e.name.to_lowercase());
            let key_folded = fold_accents(&e.key);
            e.key == lower
                || e.name.to_lowercase() == lower
                || key_folded == folded
                || name_folded == folded
                || key_folded == alias
                || name_folded == alias
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub fn download_language_resources(
    lang: &LanguageEntry,
    max_resources: usize,
) -> Result<Vec<KnowledgeEntry>> {
    let mut entries: Vec<KnowledgeEntry> = Vec::new();
    // Prefer text/HTML resources: large PDFs are slow to extract and some
    // third-party PDFs have malformed Unicode maps. PDFs are still used when
    // the language has no text resources.
    let mut resources: Vec<_> = lang.resources.iter().collect();
    resources.sort_by_key(|resource| {
        let url = resource.url.to_lowercase();
        let title = resource.title.to_lowercase();
        (url.ends_with(".pdf") || url.ends_with(".epub") || title.contains("pdf")) as u8
    });
    let selected: Vec<_> = resources.into_iter().take(max_resources).collect();
    let total = selected.len() as u64;

    let pb = if total > 0 {
        let bar = indicatif::ProgressBar::new(total);
        bar.set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{msg:.green} [{bar:20.cyan/blue}] {pos}/{len}")
                .expect("Invalid progress bar template")
                .progress_chars("##-"),
        );
        bar.set_message(format!("learn {}", lang.name));
        Some(bar)
    } else {
        None
    };

    for resource in selected {
        if let Some(ref bar) = pb {
            bar.set_message(format!("learn {} — {}", lang.name, resource.title));
        }

        let resp = match download_agent().get(&resource.url).call() {
            Ok(r) => r,
            Err(e) => {
                if let Some(ref bar) = pb {
                    bar.println(format!(
                        "  [warn] Failed to fetch {}: {}",
                        resource.title, e
                    ));
                }
                if let Some(ref bar) = pb {
                    bar.inc(1);
                }
                continue;
            }
        };

        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();

        let is_text = content_type.starts_with("text/");
        let is_pdf = content_type.contains("application/pdf");
        let is_epub =
            content_type.contains("application/epub+zip") || content_type == "application/epub";

        if !is_text && !is_pdf && !is_epub {
            if let Some(ref bar) = pb {
                bar.println(format!("  [skip] {} — unsupported", resource.title));
            }
            if let Some(ref bar) = pb {
                bar.inc(1);
            }
            continue;
        }

        let size: u64 = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        if size > MAX_RESOURCE_BYTES {
            if let Some(ref bar) = pb {
                bar.println(format!("  [skip] {} — too large", resource.title));
            }
            if let Some(ref bar) = pb {
                bar.inc(1);
            }
            continue;
        }

        let text = if is_text {
            let body = match resp
                .into_body()
                .with_config()
                .limit(MAX_RESOURCE_BYTES)
                .read_to_string()
            {
                Ok(b) => b,
                Err(e) => {
                    if let Some(ref bar) = pb {
                        bar.println(format!("  [warn] Failed to read {}: {}", resource.title, e));
                    }
                    if let Some(ref bar) = pb {
                        bar.inc(1);
                    }
                    continue;
                }
            };
            if content_type.contains("html") {
                strip_html(&body)
            } else {
                body
            }
        } else {
            let bytes = match resp
                .into_body()
                .with_config()
                .limit(MAX_RESOURCE_BYTES)
                .read_to_vec()
            {
                Ok(b) => b,
                Err(e) => {
                    if let Some(ref bar) = pb {
                        bar.println(format!("  [warn] Failed to read {}: {}", resource.title, e));
                    }
                    if let Some(ref bar) = pb {
                        bar.inc(1);
                    }
                    continue;
                }
            };
            let ext = if is_pdf { "pdf" } else { "epub" };
            let temp_path = std::env::temp_dir().join(format!("memvid_{}.{}", Uuid::new_v4(), ext));
            let result = (|| -> Result<String> {
                std::fs::write(&temp_path, &bytes)?;
                let extracted = crate::extractor::extract_file(&temp_path)
                    .with_context(|| format!("Failed to extract {}", resource.title))?;
                std::fs::remove_file(&temp_path)?;
                Ok(extracted.content)
            })();
            match result {
                Ok(content) => content,
                Err(e) => {
                    let _ = std::fs::remove_file(&temp_path);
                    if let Some(ref bar) = pb {
                        bar.println(format!("  [warn] {} — {}", resource.title, e));
                    }
                    if let Some(ref bar) = pb {
                        bar.inc(1);
                    }
                    continue;
                }
            }
        };

        if text.trim().is_empty() {
            if let Some(ref bar) = pb {
                bar.println(format!("  [skip] {} — empty content", resource.title));
            }
            if let Some(ref bar) = pb {
                bar.inc(1);
            }
            continue;
        }

        let chunk_opts = ChunkOptions {
            max_size: 4000,
            overlap: 600,
            strategy: ChunkStrategy::Heading,
        };
        let chunks = chunker::chunk_text(
            &text,
            &chunk_opts,
            &format!("{}/{}", lang.key, resource.title),
        );
        for chunk in &chunks {
            let content = if let Some(ref h) = chunk.heading {
                format!("{}\n\n{}", h, chunk.content)
            } else {
                chunk.content.clone()
            };
            let checksum = utils::sha256_digest(content.as_bytes());
            entries.push(KnowledgeEntry {
                id: Uuid::new_v4().to_string(),
                source: chunk.source.clone(),
                content,
                timestamp: chrono::Utc::now(),
                checksum,
            });
        }

        if let Some(ref bar) = pb {
            bar.inc(1);
        }
    }

    if let Some(bar) = pb {
        bar.finish_and_clear();
    }

    Ok(entries)
}

fn strip_html(html: &str) -> String {
    fn decode_numeric_entity(entity: &str) -> Option<char> {
        let num_str = if let Some(hex) = entity
            .strip_prefix("#x")
            .or_else(|| entity.strip_prefix("#X"))
        {
            u32::from_str_radix(hex, 16).ok()?
        } else if let Some(dec) = entity.strip_prefix('#') {
            dec.parse::<u32>().ok()?
        } else {
            return None;
        };
        char::from_u32(num_str)
    }

    fn decode_entity(name: &str) -> Option<char> {
        Some(match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            "nbsp" => ' ',
            "mdash" => '—',
            "ndash" => '–',
            "hellip" => '…',
            "copy" => '©',
            "reg" => '®',
            "trade" => '™',
            "laquo" => '«',
            "raquo" => '»',
            "lsquo" => '‘',
            "rsquo" => '’',
            "ldquo" => '“',
            "rdquo" => '”',
            "middot" => '·',
            "bull" => '•',
            "deg" => '°',
            "times" => '×',
            "divide" => '÷',
            "plusmn" => '±',
            "euro" => '€',
            "pound" => '£',
            "yen" => '¥',
            "cent" => '¢',
            "aacute" => 'á',
            "eacute" => 'é',
            "iacute" => 'í',
            "oacute" => 'ó',
            "uacute" => 'ú',
            "Aacute" => 'Á',
            "Eacute" => 'É',
            "Iacute" => 'Í',
            "Oacute" => 'Ó',
            "Uacute" => 'Ú',
            "ntilde" => 'ñ',
            "Ntilde" => 'Ñ',
            "uuml" => 'ü',
            "Uuml" => 'Ü',
            "iexcl" => '¡',
            "iquest" => '¿',
            _ => return None,
        })
    }

    const SKIPPED_TAGS: &[&str] = &[
        "script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside",
        "form", "button", "select", "iframe", "canvas",
    ];
    const BLOCK_TAGS: &[&str] = &[
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    ];

    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut result = String::with_capacity(html.len());
    let mut i = 0;
    let mut skipping: Option<&'static str> = None;

    while i < len {
        if let Some(tag) = skipping {
            if bytes[i] == b'<' && i + 1 < len && bytes[i + 1] == b'/' {
                let mut j = i + 2;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let name_start = j;
                while j < len && bytes[j].is_ascii_alphanumeric() {
                    j += 1;
                }
                if j > name_start && html[name_start..j].eq_ignore_ascii_case(tag) {
                    let mut end = j;
                    while end < len && bytes[end] != b'>' {
                        end += 1;
                    }
                    i = if end < len { end + 1 } else { len };
                    skipping = None;
                    continue;
                }
            }
            // The skipped content is inert markup; advancing one byte skips
            // ASCII and UTF-8 continuation bytes alike until the closing tag.
            i += 1;
            continue;
        }
        if bytes[i] == b'<' {
            if bytes[i..].starts_with(b"<!--") {
                if let Some(pos) = html[i + 4..].find("-->") {
                    i = i + 4 + pos + 3;
                } else {
                    i = len;
                }
                continue;
            }
            if i + 1 < len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                if let Some(pos) = html[i + 2..].find('>') {
                    i = i + 2 + pos + 1;
                } else {
                    i = len;
                }
                continue;
            }
            let mut j = i + 1;
            let closing = j < len && bytes[j] == b'/';
            if closing {
                j += 1;
            }
            let name_start = j;
            while j < len
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-' || bytes[j] == b':')
            {
                j += 1;
            }
            if j > name_start {
                let name = html[name_start..j].to_ascii_lowercase();
                // Find the closing '>' outside quoted attributes.
                let mut end = j;
                let mut quote: Option<u8> = None;
                while end < len {
                    let b = bytes[end];
                    if let Some(q) = quote {
                        if b == q {
                            quote = None;
                        }
                    } else if b == b'"' || b == b'\'' {
                        quote = Some(b);
                    } else if b == b'>' {
                        break;
                    }
                    end += 1;
                }
                if end >= len {
                    i = len;
                    continue;
                }
                if !closing && SKIPPED_TAGS.contains(&name.as_str()) {
                    skipping = Some(match name.as_str() {
                        "script" => "script",
                        "style" => "style",
                        "noscript" => "noscript",
                        "template" => "template",
                        "svg" => "svg",
                        "nav" => "nav",
                        "header" => "header",
                        "footer" => "footer",
                        "aside" => "aside",
                        "form" => "form",
                        "button" => "button",
                        "select" => "select",
                        "iframe" => "iframe",
                        _ => "canvas",
                    });
                    i = end + 1;
                    continue;
                }
                if BLOCK_TAGS.contains(&name.as_str()) {
                    result.push(' ');
                }
                i = end + 1;
                continue;
            }
            result.push('<');
            i += 1;
            continue;
        }
        if bytes[i] == b'&' {
            let start = i + 1;
            let mut j = start;
            while j < len
                && j - start <= 16
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'#')
            {
                j += 1;
            }
            if j < len && bytes[j] == b';' && j > start {
                let entity = &html[start..j];
                let decoded = if entity.starts_with('#') {
                    decode_numeric_entity(entity)
                } else {
                    decode_entity(entity)
                };
                if let Some(ch) = decoded {
                    result.push(ch);
                } else if entity.starts_with('#') {
                    // Invalid numeric entities are discarded, matching the
                    // historical HTML cleanup behavior.
                } else {
                    result.push('&');
                    result.push_str(entity);
                    result.push(';');
                }
                i = j + 1;
                continue;
            }
            result.push('&');
            i += 1;
            continue;
        }
        let ch = html[i..].chars().next().unwrap();
        result.push(ch);
        i += ch.len_utf8();
    }

    let mut cleaned = String::with_capacity(result.len());
    let mut prev_space = false;
    for c in result.chars() {
        if c.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(c);
            prev_space = false;
        }
    }
    cleaned.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_accepts_language_aliases_and_accents() {
        let md = r#"# Books
### C
* [C Book](https://example.com/c)
### <a id="cpp"></a>C++
* [C++ Book](https://example.com/cpp)
### Python
* [Python Book](https://example.com/python)
"#;
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert_eq!(catalog.find("c").unwrap().name, "C");
        assert_eq!(catalog.find("CPP").unwrap().key, "c++");
        assert_eq!(catalog.find("cplusplus").unwrap().key, "c++");
        assert_eq!(catalog.find("py").unwrap().key, "python");
        assert_eq!(catalog.find("PYTHON").unwrap().name, "Python");
    }

    #[test]
    fn parse_basic_markdown() {
        let md = r#"# Books
### Python
* [Learn Python](https://python.org)
* [Python for Beginners](https://example.com)
### Rust
* [The Book](https://doc.rust-lang.org/book)
"#;
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert_eq!(catalog.len(), 2);
        let python = catalog.find("python").unwrap();
        assert_eq!(python.resources.len(), 2);
        assert_eq!(python.resources[0].title, "Learn Python");
    }

    #[test]
    fn find_by_key() {
        let md = "### Python\n* [A Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert!(catalog.find("python").is_some());
        assert!(catalog.find("Python").is_some());
    }

    #[test]
    fn find_by_name() {
        let md = "### C++\n* [A Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert!(catalog.find("c++").is_some());
        assert!(catalog.find("C++").is_some());
    }

    #[test]
    fn find_unknown() {
        let md = "### Python\n* [A Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert!(catalog.find("unknown").is_none());
    }

    #[test]
    fn skip_empty_sections() {
        let md = "### EmptySection\n### Python\n* [Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog.find("python").unwrap().resources.len(), 1);
    }

    #[test]
    fn catalog_is_empty_reflects_len() {
        let empty = LanguagesCatalog::parse("").unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);

        let one = LanguagesCatalog::parse("### Rust\n* [Book](https://example.com)\n").unwrap();
        assert!(!one.is_empty());
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn strip_html_simple() {
        let html = "<p>Hello <b>world</b></p>";
        let text = strip_html(html);
        assert_eq!(text, "Hello world");
    }

    #[test]
    fn strip_html_entities() {
        let html = "<p>AT&amp;T &lt;foo&gt;</p>";
        let text = strip_html(html);
        assert_eq!(text, "AT&T <foo>");
    }

    #[test]
    fn strip_html_no_tags() {
        let html = "plain text";
        let text = strip_html(html);
        assert_eq!(text, "plain text");
    }

    #[test]
    fn strip_html_collapses_whitespace() {
        let html = "<div>\n  <p>hello</p>\n  <p>world</p>\n</div>";
        let text = strip_html(html);
        assert_eq!(text, "hello world");
    }

    #[test]
    fn key_format() {
        let md = "### C Sharp\n* [Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        let csharp = catalog.find("c-sharp").unwrap();
        assert_eq!(csharp.key, "c-sharp");
    }

    #[test]
    fn handles_empty_input() {
        let catalog = LanguagesCatalog::parse("").unwrap();
        assert_eq!(catalog.len(), 0);
    }

    #[test]
    fn strip_html_script_style() {
        let html = "<p>text</p><script>alert('x')</script><style>.cls{}</style>";
        let text = strip_html(html);
        assert_eq!(text, "text");
    }

    #[test]
    fn strip_html_removes_comments_blocks_and_common_entities() {
        let html = concat!(
            "<!-- oculto --><nav>menú</nav><div>Hola&nbsp;mundo&mdash;fin &amp; <b>más</b></div>",
            "<noscript>no</noscript><p>Línea&nbsp;dos</p><footer>pie</footer>"
        );
        let text = strip_html(html);
        assert!(!text.contains("oculto"));
        assert!(!text.contains("menú"));
        assert!(!text.contains("pie"));
        assert!(!text.contains("no"));
        assert!(text.contains("Hola mundo—fin & más"));
        assert!(text.contains("Línea dos"));
    }

    #[test]
    fn strip_html_skips_attributes_with_gt() {
        let html = r#"<a title="1 > 0" href="x">enlace</a> visible"#;
        let text = strip_html(html);
        assert_eq!(text, "enlace visible");
    }

    #[test]
    fn strip_html_lone_ampersand() {
        let html = "<p>AT&T</p>";
        let text = strip_html(html);
        eprintln!("DEBUG strip_html('{}') = '{}'", html, text);
        for (i, c) in text.chars().enumerate() {
            eprintln!("  text[{}] = U+{:04X} '{}'", i, c as u32, c);
        }
        assert_eq!(text, "AT&T");
    }

    #[test]
    fn strip_html_lone_ampersand_at_eof() {
        // No closing tag: the lone '&' must survive to end-of-input.
        assert_eq!(strip_html("AT&T"), "AT&T");
    }

    #[test]
    fn strip_html_ampersand_followed_by_space() {
        // '&' followed by a non-entity char (space) is literal.
        assert_eq!(strip_html("Tom & Jerry"), "Tom & Jerry");
    }

    #[test]
    fn strip_html_two_lone_ampersands() {
        // A second '&' flushes the first as literal.
        assert_eq!(strip_html("A&B&C"), "A&B&C");
    }

    #[test]
    fn strip_html_lone_then_valid_entity() {
        // Lone '&' immediately before a real entity.
        assert_eq!(strip_html("R&amp;D"), "R&D");
    }

    #[test]
    fn strip_html_unclosed_tag() {
        let html = "<p>hello";
        let text = strip_html(html);
        assert_eq!(text, "hello");
    }

    #[test]
    fn strip_html_malformed_entity() {
        let html = "<p>&abcdefghijklmnopqrstuvwxyz;</p>";
        let text = strip_html(html);
        // Entity buffer exceeded 16 chars, falls back to literal
        assert!(text.contains("&abcdefghijklmnopqrstuvwxyz;") || text.is_empty());
    }

    #[test]
    fn strip_html_numeric_entity_invalid() {
        let html = "&#99999999;"; // too large for valid Unicode
        let text = strip_html(html);
        assert_eq!(text, "");
    }

    #[test]
    fn find_case_sensitivity() {
        let md = "### Rust\n* [Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert!(catalog.find("rust").is_some());
        assert!(catalog.find("RUST").is_some());
        assert!(catalog.find("Rust").is_some());
    }

    #[test]
    fn find_partial_no_match() {
        let md = "### Python\n* [Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        assert!(catalog.find("pyt").is_none());
        assert!(catalog.find("thon").is_none());
    }

    #[test]
    fn parse_with_html_anchor_headers() {
        let md = "### <a id=\"rust\"></a>Rust\n* [Book](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        let rust = catalog.find("rust");
        assert!(rust.is_some());
        assert_eq!(rust.unwrap().resources.len(), 1);
    }

    #[test]
    fn list_returns_entries() {
        let md = "### A\n* [a](https://a)\n### B\n* [b](https://b)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        let entries = catalog.list();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "A");
        assert_eq!(entries[1].name, "B");
    }

    #[test]
    fn languages_with_diacritics() {
        let md = "### Español\n* [Libro](https://example.com)\n";
        let catalog = LanguagesCatalog::parse(md).unwrap();
        let found = catalog.find("espanol");
        assert!(found.is_some());
        assert_eq!(found.unwrap().name, "Español");
    }
}
