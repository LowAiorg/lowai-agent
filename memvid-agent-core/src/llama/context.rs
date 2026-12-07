use anyhow::{Context, Result};
use std::ffi::{CStr, CString};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

use super::ffi::*;

// bindgen prefixes C enum constants with the enum type name. Alias them back to
// their plain spelling so they read naturally and work as `match` patterns.
use super::ffi::{
    ggml_type_GGML_TYPE_BF16 as GGML_TYPE_BF16, ggml_type_GGML_TYPE_F16 as GGML_TYPE_F16,
    ggml_type_GGML_TYPE_F32 as GGML_TYPE_F32, ggml_type_GGML_TYPE_Q4_0 as GGML_TYPE_Q4_0,
    ggml_type_GGML_TYPE_Q8_0 as GGML_TYPE_Q8_0, ggml_type_GGML_TYPE_TURBO2_0 as GGML_TYPE_TURBO2_0,
    ggml_type_GGML_TYPE_TURBO3_0 as GGML_TYPE_TURBO3_0,
    ggml_type_GGML_TYPE_TURBO4_0 as GGML_TYPE_TURBO4_0,
    llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED as LLAMA_FLASH_ATTN_TYPE_ENABLED,
};

static BACKEND_REFCOUNT: AtomicI32 = AtomicI32::new(0);
static LLAMA_ERRORS: Mutex<String> = Mutex::new(String::new());

fn resolve_batch_size(n_ctx: u32, override_value: Option<&str>) -> u32 {
    let requested = override_value
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(2048);
    requested.min(2048).min(n_ctx)
}

/// Owns one backend reference, including on an unsuccessful initialization.
struct BackendGuard;

struct Sampler(*mut llama_sampler);

impl Sampler {
    fn new(top_k: i32, top_p: f32, temp: f32) -> Self {
        unsafe {
            let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if temp <= 0.0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
            } else {
                if top_k > 0 {
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
                }
                llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
                llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp));
                llama_sampler_chain_add(sampler, llama_sampler_init_dist(0));
            }
            Self(sampler)
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { llama_sampler_free(self.0) }
    }
}

impl BackendGuard {
    fn new() -> Self {
        if BACKEND_REFCOUNT.fetch_add(1, Ordering::SeqCst) == 0 {
            unsafe { llama_backend_init() };
        }
        Self
    }
}

impl Drop for BackendGuard {
    fn drop(&mut self) {
        if BACKEND_REFCOUNT.fetch_sub(1, Ordering::SeqCst) == 1 {
            unsafe { llama_backend_free() };
        }
    }
}

pub struct LlamaContext {
    _backend: Option<BackendGuard>,
    model: *mut llama_model,
    ctx: *mut llama_context,
    vocab: *const llama_vocab,
    n_ctx: u32,
    n_batch: u32,
    // Retained for introspection; GPU offload is currently disabled at build
    // time (no CUDA/Metal/Vulkan flags), so nothing reads it yet.
    #[allow(dead_code)]
    n_gpu_layers: u32,
    top_k: i32,
    top_p: f32,
    temp: f32,
}

unsafe impl Send for LlamaContext {}

/// Resolve a KV-cache type name (from config) to a `ggml_type`.
///
/// Supports full-precision floats (`f32`, `f16`, `bf16`), legacy quantized
/// caches (`q8_0`, `q4_0`) and the bundled TurboQuant KV codecs
/// (`turbo2`/`turbo3`/`turbo4` = WHT-rotated polar quantization). Unknown
/// names fall back to `f16`.
pub fn kv_cache_ggml_type(name: &str) -> ggml_type {
    match name.trim().to_ascii_lowercase().as_str() {
        "f32" => GGML_TYPE_F32,
        "f16" => GGML_TYPE_F16,
        "bf16" => GGML_TYPE_BF16,
        "q8_0" => GGML_TYPE_Q8_0,
        "q4_0" => GGML_TYPE_Q4_0,
        "turbo2" | "turbo2_0" => GGML_TYPE_TURBO2_0,
        "turbo3" | "turbo3_0" => GGML_TYPE_TURBO3_0,
        "turbo4" | "turbo4_0" => GGML_TYPE_TURBO4_0,
        other => {
            tracing::warn!("Unknown kv cache type '{}', falling back to f16", other);
            GGML_TYPE_F16
        }
    }
}

/// Whether `name` is a KV-cache type the resolver maps to a real codec (as
/// opposed to falling back to f16). Used to validate the `/kv` REPL command so
/// typos are rejected instead of silently downgraded.
pub fn is_valid_kv_cache_type(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "f32"
            | "f16"
            | "bf16"
            | "q8_0"
            | "q4_0"
            | "turbo2"
            | "turbo2_0"
            | "turbo3"
            | "turbo3_0"
            | "turbo4"
            | "turbo4_0"
    )
}

/// Interpret `llama_token_to_piece`'s return value `n`: a non-negative value is
/// the number of bytes written; a negative value means the buffer was too small
/// and `-n` bytes are required. Pure, so it's unit-testable without a model.
fn piece_len_or_needed(n: i32) -> std::result::Result<usize, usize> {
    if n < 0 {
        Err((-n) as usize)
    } else {
        Ok(n as usize)
    }
}

/// Decode the complete byte stream of a response. Token pieces are joined
/// before this call so a UTF-8 character split across tokens stays valid.
fn decode_piece_bytes(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

/// Remove visible reasoning blocks (`<think ...>...</think>`) from the final
/// answer. Some reasoning GGUFs emit these markers as plain text even though
/// the assistant should only return the answer. An unclosed block is dropped
/// from its opening marker to the end to avoid leaking partial reasoning.
fn strip_reasoning_markers(text: &str) -> String {
    let mut result = String::new();
    let mut rest = text;
    loop {
        match rest.find("<think") {
            Some(start) => {
                result.push_str(&rest[..start]);
                let after = &rest[start..];
                let open_end = after.find('>').map_or(after.len(), |index| index + 1);
                let search = &after[open_end..];
                match search.find("</think") {
                    Some(close) => {
                        let close_end = search[close..]
                            .find('>')
                            .map_or(search.len(), |index| close + index + 1);
                        rest = &search[close_end..];
                    }
                    None => break,
                }
            }
            None => {
                result.push_str(rest);
                break;
            }
        }
    }
    result.trim().to_string()
}

/// True for KV-cache types that are not full-precision floats. llama.cpp
/// requires flash attention to be enabled for a quantized V cache, and the
/// TurboQuant fork additionally auto-enables it for the `turbo*` codecs.
fn kv_is_quantized(t: ggml_type) -> bool {
    !matches!(t, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16)
}

/// Coarse fidelity rank (higher = more precise). Only used to warn when a
/// config compresses K more aggressively than V, which the TurboQuant
/// "asymmetric K/V" guidance advises against ("V is free, K is everything").
fn kv_fidelity_rank(t: ggml_type) -> u8 {
    match t {
        GGML_TYPE_F32 => 32,
        GGML_TYPE_F16 | GGML_TYPE_BF16 => 16,
        GGML_TYPE_Q8_0 => 8,
        GGML_TYPE_TURBO4_0 => 5,
        GGML_TYPE_Q4_0 => 4,
        GGML_TYPE_TURBO3_0 => 3,
        GGML_TYPE_TURBO2_0 => 2,
        _ => 16,
    }
}

impl LlamaContext {
    /// Capability of the linked llama.cpp backend, not a measurement of how
    /// many layers were actually offloaded for a particular model.
    pub fn supports_gpu_offload() -> bool {
        unsafe { llama_supports_gpu_offload() }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn capture_error_log(
        level: ggml_log_level,
        text: *const std::os::raw::c_char,
        _user_data: *mut std::os::raw::c_void,
    ) {
        if level == ggml_log_level_GGML_LOG_LEVEL_ERROR
            && !text.is_null()
            && let Ok(mut errors) = LLAMA_ERRORS.lock()
            && errors.len() < 4096
        {
            // llama.cpp owns this NUL-terminated string for the callback.
            let message = unsafe { CStr::from_ptr(text) }.to_string_lossy();
            errors.push_str(&message);
            // Some CUDA failures abort the process before an error can be
            // returned to Rust. Preserve their diagnostics on stderr as well.
            let _ = std::io::stderr().write_all(message.as_bytes());
        }
    }

    fn suppress_logs() {
        unsafe {
            llama_log_set(Some(Self::capture_error_log), std::ptr::null_mut());
        }
    }

    fn clear_errors() {
        if let Ok(mut errors) = LLAMA_ERRORS.lock() {
            errors.clear();
        }
    }

    fn error_detail() -> String {
        LLAMA_ERRORS
            .lock()
            .map(|errors| errors.trim().to_owned())
            .unwrap_or_default()
    }

    pub fn init(
        model_path: &str,
        n_ctx: u32,
        n_gpu_layers: u32,
        kv_type_k: &str,
        kv_type_v: &str,
        top_k: i32,
        top_p: f32,
        temp: f32,
    ) -> Result<Self> {
        Self::suppress_logs();
        let model_path_c = CString::new(model_path).context("Invalid model path")?;
        let backend = BackendGuard::new();
        Self::clear_errors();

        unsafe {
            let mut model_params = llama_model_default_params();
            model_params.n_gpu_layers = n_gpu_layers as i32;

            let model = llama_model_load_from_file(model_path_c.as_ptr(), model_params);
            if model.is_null() {
                anyhow::bail!(
                    "No se pudo cargar el modelo {}. {}",
                    model_path,
                    Self::error_detail()
                );
            }

            let vocab = llama_model_get_vocab(model);
            if vocab.is_null() {
                llama_model_free(model);
                anyhow::bail!("Failed to get vocab");
            }

            let n_vocab = llama_vocab_n_tokens(vocab);
            let vocab_type = llama_vocab_type(vocab);
            if n_vocab <= 0 {
                llama_model_free(model);
                anyhow::bail!(
                    "Model has empty vocab (n_tokens={}, type={})",
                    n_vocab,
                    vocab_type
                );
            }

            let n_batch = resolve_batch_size(n_ctx, std::env::var("ATEN_N_BATCH").ok().as_deref());
            let mut ctx_params = llama_context_default_params();
            ctx_params.n_ctx = n_ctx;
            ctx_params.n_batch = n_batch;
            ctx_params.n_ubatch = n_batch;

            // llama.cpp defaults to 4 threads; use all available cores unless
            // the user pins a value with ATEN_THREADS.
            let n_threads = std::env::var("ATEN_THREADS")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .filter(|n| *n > 0)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get() as i32)
                        .unwrap_or(4)
                });
            ctx_params.n_threads = n_threads;
            ctx_params.n_threads_batch = n_threads;

            let kv_k = kv_cache_ggml_type(kv_type_k);
            let kv_v = kv_cache_ggml_type(kv_type_v);
            ctx_params.type_k = kv_k;
            ctx_params.type_v = kv_v;

            if kv_fidelity_rank(kv_k) < kv_fidelity_rank(kv_v) {
                tracing::warn!(
                    "KV cache: K ('{}') is more compressed than V ('{}'); TurboQuant \
                     guidance recommends keeping K at >= V precision",
                    kv_type_k,
                    kv_type_v
                );
            }

            // A quantized / TurboQuant KV cache requires flash attention in
            // llama.cpp (a plain-float cache does not). Enable it explicitly so
            // non-default configs don't error out at context init.
            if kv_is_quantized(kv_k) || kv_is_quantized(kv_v) {
                ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                tracing::info!(
                    "KV cache types active: K={}, V={} (flash attention enabled)",
                    kv_type_k,
                    kv_type_v
                );
            }

            Self::clear_errors();
            let ctx = llama_init_from_model(model, ctx_params);
            if ctx.is_null() {
                llama_model_free(model);
                anyhow::bail!(
                    "No se pudo crear el contexto (n_ctx={}, capas GPU={}). {} Si falta memoria, reduce el contexto o las capas GPU, o selecciona CPU.",
                    n_ctx,
                    n_gpu_layers,
                    Self::error_detail()
                );
            }

            Ok(Self {
                _backend: Some(backend),
                model,
                ctx,
                vocab,
                n_ctx,
                n_batch,
                n_gpu_layers,
                top_k,
                top_p,
                temp,
            })
        }
    }

    /// Render the GGUF's embedded chat template using the bundled llama.cpp.
    /// llama.cpp supports a finite set of templates; unknown templates fail
    /// explicitly instead of silently sending the wrong special tokens.
    pub fn format_model_chat(&self, messages: &[(String, String)]) -> Result<String> {
        anyhow::ensure!(!self.model.is_null(), "No hay un modelo cargado");
        let template = unsafe { llama_model_chat_template(self.model, std::ptr::null()) };
        anyhow::ensure!(
            !template.is_null(),
            "El GGUF no contiene una plantilla de chat. Configura una plantilla explícita compatible."
        );
        Self::apply_chat_template(unsafe { CStr::from_ptr(template) }, messages)
    }

    fn apply_chat_template(template: &CStr, messages: &[(String, String)]) -> Result<String> {
        let roles: Vec<CString> = messages
            .iter()
            .map(|(r, _)| CString::new(r.as_str()))
            .collect::<std::result::Result<_, _>>()?;
        let contents: Vec<CString> = messages
            .iter()
            .map(|(_, c)| CString::new(c.as_str()))
            .collect::<std::result::Result<_, _>>()?;
        let chat: Vec<llama_chat_message> = roles
            .iter()
            .zip(&contents)
            .map(|(r, c)| llama_chat_message {
                role: r.as_ptr(),
                content: c.as_ptr(),
            })
            .collect();
        unsafe {
            let needed = llama_chat_apply_template(
                template.as_ptr(),
                chat.as_ptr(),
                chat.len(),
                true,
                std::ptr::null_mut(),
                0,
            );
            anyhow::ensure!(
                needed >= 0,
                "La plantilla de chat del GGUF no es compatible con esta versión de llama.cpp; actualiza el motor o configura una plantilla explícita."
            );
            let capacity = needed
                .checked_add(1)
                .context("Plantilla demasiado grande")?;
            let mut buffer = vec![0u8; capacity as usize];
            let written = llama_chat_apply_template(
                template.as_ptr(),
                chat.as_ptr(),
                chat.len(),
                true,
                buffer.as_mut_ptr().cast(),
                capacity,
            );
            anyhow::ensure!(
                written >= 0 && written <= needed,
                "No se pudo aplicar la plantilla de chat del modelo"
            );
            buffer.truncate(written as usize);
            String::from_utf8(buffer).context("La plantilla de chat produjo texto UTF-8 inválido")
        }
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>> {
        unsafe {
            let text_c = CString::new(text)?;
            let mut tokens: Vec<i32> = vec![0; 8192];
            let n_tokens = llama_tokenize(
                self.vocab,
                text_c.as_ptr(),
                text.len() as i32,
                tokens.as_mut_ptr(),
                tokens.len() as i32,
                add_special,
                true,
            );

            if n_tokens < 0 {
                // n_tokens_max was too small; retry with correct size
                let needed = (-n_tokens) as usize;
                let mut tokens: Vec<i32> = vec![0; needed];
                let n_tokens = llama_tokenize(
                    self.vocab,
                    text_c.as_ptr(),
                    text.len() as i32,
                    tokens.as_mut_ptr(),
                    tokens.len() as i32,
                    add_special,
                    true,
                );
                if n_tokens <= 0 {
                    anyhow::bail!(
                        "llama_tokenize retry failed: returned {} for '{}'",
                        n_tokens,
                        text
                    );
                }
                tokens.truncate(n_tokens as usize);
                return Ok(tokens);
            }

            tokens.truncate(n_tokens as usize);
            Ok(tokens)
        }
    }

    pub fn detokenize(&self, token: i32) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.detokenize_bytes(token)?).to_string())
    }

    /// Return the raw bytes of a token piece. A UTF-8 character can be split
    /// across consecutive tokens, so callers that build a response must join
    /// the bytes before decoding instead of converting each piece separately.
    pub fn detokenize_bytes(&self, token: i32) -> Result<Vec<u8>> {
        unsafe {
            let mut buffer: Vec<u8> = vec![0; 256];
            let n = llama_token_to_piece(
                self.vocab,
                token,
                buffer.as_mut_ptr() as *mut std::ffi::c_char,
                buffer.len() as i32,
                0,
                false,
            );

            match piece_len_or_needed(n) {
                Ok(len) => {
                    buffer.truncate(len);
                    Ok(buffer)
                }
                Err(needed) => {
                    // Token piece was larger than 256 bytes; retry with the
                    // exact size llama.cpp reported instead of dropping it.
                    let mut buffer: Vec<u8> = vec![0; needed];
                    let n = llama_token_to_piece(
                        self.vocab,
                        token,
                        buffer.as_mut_ptr() as *mut std::ffi::c_char,
                        buffer.len() as i32,
                        0,
                        false,
                    );
                    match piece_len_or_needed(n) {
                        Ok(len) => {
                            buffer.truncate(len);
                            Ok(buffer)
                        }
                        Err(_) => {
                            anyhow::bail!("llama_token_to_piece retry failed for token {}", token)
                        }
                    }
                }
            }
        }
    }

    pub fn decode(&mut self, tokens: &mut [i32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let chunk_size = self.n_batch as usize;
        for chunk in tokens.chunks_mut(chunk_size) {
            unsafe {
                let batch = llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32);
                let ret = llama_decode(self.ctx, batch);
                if ret != 0 {
                    anyhow::bail!("Failed to decode batch (ret={})", ret);
                }
            }
        }
        Ok(())
    }

    pub fn sample(&self, top_k: i32, top_p: f32, temp: f32) -> Result<i32> {
        let sampler = Sampler::new(top_k, top_p, temp);
        unsafe { Ok(llama_sampler_sample(sampler.0, self.ctx, -1)) }
    }

    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { llama_vocab_is_eog(self.vocab, token) }
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: u32) -> Result<String> {
        self.generate_with(prompt, max_tokens, self.top_k, self.top_p, self.temp)
    }

    /// Generate with per-request sampling parameters (OpenAI API compatibility).
    pub fn generate_with(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        top_k: i32,
        top_p: f32,
        temp: f32,
    ) -> Result<String> {
        self.generate_with_bos(prompt, max_tokens, top_k, top_p, temp, false)
    }

    /// Auto templates normally omit BOS; let the vocabulary decide whether
    /// the beginning-of-sequence token is required.
    pub fn generate_with_bos(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        top_k: i32,
        top_p: f32,
        temp: f32,
        add_special: bool,
    ) -> Result<String> {
        Ok(self
            .generate_with_bos_and_count(prompt, max_tokens, top_k, top_p, temp, add_special)?
            .0)
    }

    /// Return the actual generated token count, excluding the end-of-generation token.
    pub fn generate_with_bos_and_count(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        top_k: i32,
        top_p: f32,
        temp: f32,
        add_special: bool,
    ) -> Result<(String, u32)> {
        self.clear_memory();
        let mut tokens = self
            .tokenize(prompt, add_special)
            .context("Failed to tokenize prompt")?;
        self.decode(&mut tokens)
            .context("Failed to decode prompt")?;

        let mut output = Vec::new();
        let mut completion_tokens = 0;
        // The sampler (including its PRNG state) must live for the complete
        // response, rather than being reset to the same seed at every token.
        let sampler = Sampler::new(top_k, top_p, temp);

        for i in 0..max_tokens {
            let token = unsafe { llama_sampler_sample(sampler.0, self.ctx, -1) };
            if self.is_eog(token) {
                break;
            }
            completion_tokens += 1;
            let piece = self
                .detokenize_bytes(token)
                .context(format!("Failed to detokenize token at position {}", i))?;
            // llama.cpp may split one UTF-8 character across tokens. Join the
            // raw bytes and decode once so `ñ`, `ü`, CJK and emoji are not
            // replaced by U+FFFD in the middle of the response.
            output.extend_from_slice(&piece);

            let mut single = [token];
            self.decode(&mut single)
                .context(format!("Failed to decode token at position {}", i))?;
        }

        let text = strip_reasoning_markers(&decode_piece_bytes(&output));
        Ok((text, completion_tokens))
    }

    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    pub fn n_batch(&self) -> u32 {
        self.n_batch
    }

    pub fn is_valid(&self) -> bool {
        !self.vocab.is_null()
    }

    /// Current sampling defaults (top_k, top_p, temp).
    pub fn sampling(&self) -> (i32, f32, f32) {
        (self.top_k, self.top_p, self.temp)
    }

    pub fn clear_memory(&self) {
        unsafe {
            let mem = llama_get_memory(self.ctx);
            if !mem.is_null() {
                llama_memory_clear(mem, true);
            }
        }
    }
}

impl LlamaContext {
    /// Create a null-pointer LlamaContext for testing methods that don't
    /// call tokenize/generate. Drop is safe (checks null before free).
    pub fn null() -> Self {
        Self {
            _backend: None,
            model: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
            vocab: std::ptr::null_mut(),
            n_ctx: 4096,
            n_batch: 2048,
            n_gpu_layers: 0,
            top_k: 40,
            top_p: 0.95,
            temp: 0.8,
        }
    }
}

impl Drop for LlamaContext {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                llama_free(self.ctx);
            }
            if !self.model.is_null() {
                llama_model_free(self.model);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_template_merges_system_and_formats_turns() {
        let messages = vec![
            ("system".into(), "Instrucciones".into()),
            ("user".into(), "Hola".into()),
            ("assistant".into(), "Buenas".into()),
            ("user".into(), "Otra vez".into()),
        ];
        let prompt = LlamaContext::apply_chat_template(c"gemma", &messages).unwrap();
        assert_eq!(
            prompt,
            "<start_of_turn>user\nInstrucciones\n\nHola<end_of_turn>\n<start_of_turn>model\nBuenas<end_of_turn>\n<start_of_turn>user\nOtra vez<end_of_turn>\n<start_of_turn>model\n"
        );
        assert!(!prompt.contains("<|im_start|>"));
    }

    #[test]
    fn unknown_template_fails_instead_of_guessing() {
        let messages = vec![("user".into(), "Hola".into())];
        let error = LlamaContext::apply_chat_template(c"unknown-template", &messages).unwrap_err();
        assert!(error.to_string().contains("no es compatible"));
    }

    #[test]
    fn null_test_context_does_not_change_backend_refcount() {
        let before = BACKEND_REFCOUNT.load(Ordering::SeqCst);
        drop(LlamaContext::null());
        assert_eq!(BACKEND_REFCOUNT.load(Ordering::SeqCst), before);
    }

    #[test]
    fn batch_override_only_reduces_the_default_and_respects_context() {
        assert_eq!(resolve_batch_size(8192, None), 2048);
        assert_eq!(resolve_batch_size(8192, Some("128")), 128);
        assert_eq!(resolve_batch_size(1024, Some("4096")), 1024);
        assert_eq!(resolve_batch_size(8192, Some("0")), 2048);
        assert_eq!(resolve_batch_size(8192, Some("invalid")), 2048);
    }

    #[test]
    fn kv_cache_type_known_names() {
        assert_eq!(kv_cache_ggml_type("f16"), GGML_TYPE_F16);
        assert_eq!(kv_cache_ggml_type("F16"), GGML_TYPE_F16);
        assert_eq!(kv_cache_ggml_type(" f32 "), GGML_TYPE_F32);
        assert_eq!(kv_cache_ggml_type("q8_0"), GGML_TYPE_Q8_0);
        assert_eq!(kv_cache_ggml_type("turbo2"), GGML_TYPE_TURBO2_0);
        assert_eq!(kv_cache_ggml_type("turbo3"), GGML_TYPE_TURBO3_0);
        assert_eq!(kv_cache_ggml_type("turbo4"), GGML_TYPE_TURBO4_0);
    }

    #[test]
    fn kv_cache_type_unknown_falls_back_to_f16() {
        assert_eq!(kv_cache_ggml_type("nonsense"), GGML_TYPE_F16);
        assert_eq!(kv_cache_ggml_type(""), GGML_TYPE_F16);
    }

    #[test]
    fn kv_is_quantized_classifies_floats_and_codecs() {
        assert!(!kv_is_quantized(GGML_TYPE_F16));
        assert!(!kv_is_quantized(GGML_TYPE_F32));
        assert!(!kv_is_quantized(GGML_TYPE_BF16));
        assert!(kv_is_quantized(GGML_TYPE_Q4_0));
        assert!(kv_is_quantized(GGML_TYPE_TURBO2_0));
        assert!(kv_is_quantized(GGML_TYPE_TURBO4_0));
    }

    #[test]
    fn is_valid_kv_cache_type_accepts_known_rejects_unknown() {
        for name in ["f16", "F16", " f32 ", "q8_0", "turbo2", "turbo3", "turbo4"] {
            assert!(is_valid_kv_cache_type(name), "{name} should be valid");
        }
        for name in ["", "turbo5", "fp16", "nonsense", "q3_0"] {
            assert!(!is_valid_kv_cache_type(name), "{name} should be invalid");
        }
    }

    #[test]
    fn piece_len_or_needed_classifies_return_values() {
        assert_eq!(piece_len_or_needed(5), Ok(5));
        assert_eq!(piece_len_or_needed(0), Ok(0));
        assert_eq!(piece_len_or_needed(256), Ok(256));
        // Negative → buffer too small; need the absolute value of bytes.
        assert_eq!(piece_len_or_needed(-300), Err(300));
        assert_eq!(piece_len_or_needed(-1), Err(1));
    }

    #[test]
    fn decode_piece_bytes_joins_split_utf8() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0xC3]); // first byte of ñ
        bytes.extend_from_slice(&[0xB1]); // second byte of ñ
        bytes.extend_from_slice("andú".as_bytes());
        assert_eq!(decode_piece_bytes(&bytes), "ñandú");
    }

    #[test]
    fn reasoning_markers_are_removed_from_answers() {
        assert_eq!(
            strip_reasoning_markers("<think>razonamiento</think>\nRespuesta"),
            "Respuesta"
        );
        assert_eq!(
            strip_reasoning_markers("Antes <think>uno</think> medio <think>dos</think> final"),
            "Antes  medio  final"
        );
        assert_eq!(strip_reasoning_markers("<think>sin cierre"), "");
        assert_eq!(strip_reasoning_markers("sin marcadores"), "sin marcadores");
    }

    #[test]
    fn kv_fidelity_rank_orders_k_above_v_for_recommended_config() {
        // Recommended asymmetric config: K=f16, V=turbo3 → K must rank higher.
        assert!(kv_fidelity_rank(GGML_TYPE_F16) > kv_fidelity_rank(GGML_TYPE_TURBO3_0));
        // Symmetric float config: equal rank (no warning).
        assert_eq!(
            kv_fidelity_rank(GGML_TYPE_F16),
            kv_fidelity_rank(GGML_TYPE_F16)
        );
        // turbo4 was "rehabilitated" to beat q4_0 on fidelity.
        assert!(kv_fidelity_rank(GGML_TYPE_TURBO4_0) > kv_fidelity_rank(GGML_TYPE_Q4_0));
    }
}
