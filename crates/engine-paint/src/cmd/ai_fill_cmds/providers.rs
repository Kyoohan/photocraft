//! Cloud and local HTTP backends for `edit.aiFill`.
//!
//! Supported providers:
//! - `openai`: OpenAI Images Edit API (`/v1/images/edits`, multipart/form-data) or compatible endpoints.
//! - `gemini`: Google Gemini image editing (`generateContent` with inline base64 PNGs).
//! - `automatic1111`: Local Stable Diffusion WebUI / Forge (`/sdapi/v1/img2img`).
//! - `comfyui`: Local ComfyUI server (`/upload/image`, `/prompt`, `/history/{id}`, `/view`).
//! - `custom`: Generic JSON POST endpoint returning either raw image bytes or base64 JSON.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};

use super::{Params, Provider};
use crate::jobs::JobCtx;
use crate::{EngineError, Result};

/// Encoded PNG inputs sent to an AI inpainting backend.
pub(super) struct EncodedRequest {
    /// Cropped context composite as RGBA8 PNG.
    pub image_png: Vec<u8>,
    /// Mask with white (255) = fill, black (0) = preserve (for Gemini, A1111, ComfyUI, Custom).
    pub white_mask_png: Vec<u8>,
    /// Mask with alpha = 0 = fill, alpha = 255 = preserve (for OpenAI Images Edit API).
    pub alpha_mask_png: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Decodes a base64 string (optionally prefixed with `data:image/...;base64,`) into raw bytes.
pub(super) fn decode_base64_image(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = match trimmed.split_once(";base64,") {
        Some((_, b64)) => b64.trim(),
        None => trimmed,
    };
    BASE64.decode(payload).map_err(|e| EngineError::Other(format!("AI Fill: invalid base64 image in response: {e}")))
}

/// Builds a `multipart/form-data` body from text fields and binary file parts.
pub(super) fn build_multipart(boundary: &str, fields: &[(&str, &str)], files: &[(&str, &str, &str, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    for (name, filename, content_type, data) in files {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

/// Extracts either base64 image bytes or a downloadable URL from common JSON response shapes.
pub(super) enum JsonImage {
    Bytes(Vec<u8>),
    Url(String),
}

pub(super) fn extract_image_from_json(val: &Value) -> Result<JsonImage> {
    // OpenAI / OpenAI-compatible: { "data": [ { "b64_json": "..." } | { "url": "..." } ] }
    if let Some(first) = val.get("data").and_then(Value::as_array).and_then(|a| a.first()) {
        if let Some(b64) = first.get("b64_json").and_then(Value::as_str) {
            return Ok(JsonImage::Bytes(decode_base64_image(b64)?));
        }
        if let Some(url) = first.get("url").and_then(Value::as_str) {
            return Ok(JsonImage::Url(url.to_string()));
        }
    }
    // Automatic1111 / generic array: { "images": [ "<b64>" ] }
    if let Some(b64) = val.get("images").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str) {
        return Ok(JsonImage::Bytes(decode_base64_image(b64)?));
    }
    // Generic single-field: { "image": "<b64>" } or { "output": "<b64 or url>" }
    for key in ["image", "output", "result"] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            if s.starts_with("http://") || s.starts_with("https://") {
                return Ok(JsonImage::Url(s.to_string()));
            }
            return Ok(JsonImage::Bytes(decode_base64_image(s)?));
        }
        if let Some(s) = val.get(key).and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str) {
            if s.starts_with("http://") || s.starts_with("https://") {
                return Ok(JsonImage::Url(s.to_string()));
            }
            return Ok(JsonImage::Bytes(decode_base64_image(s)?));
        }
    }
    // Gemini: { "candidates": [ { "content": { "parts": [ { "inlineData": { "data": "..." } } ] } } ] }
    if let Some(candidates) = val.get("candidates").and_then(Value::as_array) {
        for cand in candidates {
            let parts = cand.get("content").and_then(|c| c.get("parts")).and_then(Value::as_array);
            if let Some(parts) = parts {
                for part in parts {
                    let inline = part.get("inlineData").or_else(|| part.get("inline_data"));
                    if let Some(data) = inline.and_then(|i| i.get("data")).and_then(Value::as_str) {
                        return Ok(JsonImage::Bytes(decode_base64_image(data)?));
                    }
                }
            }
        }
    }
    Err(EngineError::Other("AI Fill: response JSON did not contain an image".into()))
}

/// Builds a default ComfyUI inpainting workflow JSON graph.
pub(super) fn default_comfyui_workflow(image_name: &str, mask_name: &str, params: &Params) -> Value {
    let seed = params.seed.unwrap_or(42).max(0);
    let ckpt = if params.model.is_empty() { "v1-5-pruned-emaonly.safetensors" } else { params.model.as_str() };
    json!({
        "1": { "class_type": "CheckpointLoaderSimple", "inputs": { "ckpt_name": ckpt } },
        "2": { "class_type": "LoadImage", "inputs": { "image": image_name } },
        "3": { "class_type": "LoadImage", "inputs": { "image": mask_name } },
        "4": { "class_type": "ImageToMask", "inputs": { "image": ["3", 0], "channel": "red" } },
        "5": {
            "class_type": "VAEEncodeForInpaint",
            "inputs": { "pixels": ["2", 0], "vae": ["1", 2], "mask": ["4", 0], "grow_mask_by": params.feather.min(64) }
        },
        "6": { "class_type": "CLIPTextEncode", "inputs": { "text": params.effective_prompt(), "clip": ["1", 1] } },
        "7": { "class_type": "CLIPTextEncode", "inputs": { "text": params.negative_prompt, "clip": ["1", 1] } },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": params.steps,
                "cfg": params.guidance,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": params.strength,
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0]
            }
        },
        "9": { "class_type": "VAEDecode", "inputs": { "samples": ["8", 0], "vae": ["1", 2] } },
        "10": { "class_type": "SaveImage", "inputs": { "filename_prefix": "photocraft_aifill", "images": ["9", 0] } }
    })
}

/// Applies placeholder substitution to a custom ComfyUI workflow template string.
pub(super) fn substitute_comfyui_workflow(template: &str, image_name: &str, mask_name: &str, params: &Params) -> Result<Value> {
    let seed = params.seed.unwrap_or(42).max(0).to_string();
    let replaced = template
        .replace("{{IMAGE}}", image_name)
        .replace("{{MASK}}", mask_name)
        .replace("{{PROMPT}}", &params.effective_prompt().replace('"', "\\\""))
        .replace("{{NEGATIVE_PROMPT}}", &params.negative_prompt.replace('"', "\\\""))
        .replace("{{SEED}}", &seed);
    serde_json::from_str(&replaced).map_err(|e| EngineError::Other(format!("AI Fill: invalid ComfyUI workflow JSON: {e}")))
}

#[cfg(target_arch = "wasm32")]
pub(super) fn execute_request(_params: &Params, _req: &EncodedRequest, _ctx: &JobCtx) -> Result<Vec<u8>> {
    Err(EngineError::Other("AI Fill HTTP requests are only available in the native desktop app".into()))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn execute_request(params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    ctx.check()?;
    ctx.progress(0.25, "Sending request to AI backend");
    let config = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(180))).http_status_as_error(false).build();
    let agent: ureq::Agent = config.into();
    match params.provider {
        Provider::OpenAi => call_openai(&agent, params, req, ctx),
        Provider::Gemini => call_gemini(&agent, params, req, ctx),
        Provider::Automatic1111 => call_a1111(&agent, params, req, ctx),
        Provider::ComfyUi => call_comfyui(&agent, params, req, ctx),
        Provider::Custom => call_custom(&agent, params, req, ctx),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_api_key(params: &Params, env_names: &[&str]) -> Option<String> {
    if !params.api_key.trim().is_empty() {
        return Some(params.api_key.trim().to_string());
    }
    for name in env_names {
        if let Ok(v) = std::env::var(name)
            && !v.trim().is_empty()
        {
            return Some(v.trim().to_string());
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn read_response_bytes(mut resp: ureq::http::Response<ureq::Body>, label: &str) -> Result<(u16, String, Vec<u8>)> {
    let status = resp.status().as_u16();
    let content_type = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let bytes = resp
        .body_mut()
        .with_config()
        .limit(64 * 1024 * 1024)
        .read_to_vec()
        .map_err(|e| EngineError::Other(format!("AI Fill ({label}): failed reading response: {e}")))?;
    Ok((status, content_type, bytes))
}

#[cfg(not(target_arch = "wasm32"))]
fn check_http_status(status: u16, bytes: &[u8], label: &str) -> Result<()> {
    if (200..300).contains(&status) {
        return Ok(());
    }
    let snippet = String::from_utf8_lossy(bytes);
    let preview: String = snippet.chars().take(300).collect();
    Err(EngineError::Other(format!("AI Fill ({label}) HTTP {status}: {preview}")))
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_image_url(agent: &ureq::Agent, url: &str, label: &str) -> Result<Vec<u8>> {
    let resp = agent.get(url).call().map_err(|e| EngineError::Other(format!("AI Fill ({label}): failed downloading result image: {e}")))?;
    let (status, _, bytes) = read_response_bytes(resp, label)?;
    check_http_status(status, &bytes, label)?;
    Ok(bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_json_image(agent: &ureq::Agent, val: &Value, label: &str) -> Result<Vec<u8>> {
    match extract_image_from_json(val)? {
        JsonImage::Bytes(b) => Ok(b),
        JsonImage::Url(u) => fetch_image_url(agent, &u, label),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn call_openai(agent: &ureq::Agent, params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    let api_key = resolve_api_key(params, &["OPENAI_API_KEY", "PHOTOCRAFT_AI_API_KEY"])
        .ok_or_else(|| EngineError::Other("AI Fill (OpenAI): API key required. Set it in the AI Fill dialog or OPENAI_API_KEY.".into()))?;
    let boundary = "----PhotoCraftAiFillBoundary7MA4YWxkTrZu0gW";
    let prompt = params.effective_prompt();
    let mut fields: Vec<(&str, &str)> = vec![("prompt", &prompt)];
    if !params.model.is_empty() {
        fields.push(("model", &params.model));
    }
    if params.model.starts_with("dall-e") {
        fields.push(("response_format", "b64_json"));
    }
    let body = build_multipart(
        boundary,
        &fields,
        &[("image", "image.png", "image/png", &req.image_png), ("mask", "mask.png", "image/png", &req.alpha_mask_png)],
    );
    ctx.check()?;
    let resp = agent
        .post(&params.endpoint)
        .header("Authorization", &format!("Bearer {api_key}"))
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| EngineError::Other(format!("AI Fill (OpenAI): request failed: {e}")))?;
    ctx.progress(0.75, "Decoding AI response");
    let (status, _, bytes) = read_response_bytes(resp, "OpenAI")?;
    check_http_status(status, &bytes, "OpenAI")?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (OpenAI): invalid JSON: {e}")))?;
    resolve_json_image(agent, &val, "OpenAI")
}

#[cfg(not(target_arch = "wasm32"))]
fn call_gemini(agent: &ureq::Agent, params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    let api_key = resolve_api_key(params, &["GEMINI_API_KEY", "GOOGLE_API_KEY", "PHOTOCRAFT_AI_API_KEY"])
        .ok_or_else(|| EngineError::Other("AI Fill (Gemini): API key required. Set it in the AI Fill dialog or GEMINI_API_KEY.".into()))?;
    let model = if params.model.is_empty() { "gemini-2.5-flash-image" } else { params.model.as_str() };
    let base = params.endpoint.trim_end_matches('/');
    let url = if base.contains(":generateContent") { base.to_string() } else { format!("{base}/{model}:generateContent") };
    let instruction = format!(
        "Edit the first image by seamlessly inpainting ONLY the white region indicated in the second mask image. \
         Preserve everything in the black region of the mask unchanged. Prompt: {}",
        params.effective_prompt()
    );
    let payload = json!({
        "contents": [{
            "parts": [
                { "text": instruction },
                { "inlineData": { "mimeType": "image/png", "data": BASE64.encode(&req.image_png) } },
                { "inlineData": { "mimeType": "image/png", "data": BASE64.encode(&req.white_mask_png) } }
            ]
        }],
        "generationConfig": { "responseModalities": ["IMAGE"] }
    });
    let body = serde_json::to_vec(&payload).map_err(|e| EngineError::Other(format!("AI Fill (Gemini): failed encoding request: {e}")))?;
    ctx.check()?;
    let resp = agent
        .post(&url)
        .header("x-goog-api-key", &api_key)
        .header("Content-Type", "application/json")
        .send(&body[..])
        .map_err(|e| EngineError::Other(format!("AI Fill (Gemini): request failed: {e}")))?;
    ctx.progress(0.75, "Decoding AI response");
    let (status, _, bytes) = read_response_bytes(resp, "Gemini")?;
    check_http_status(status, &bytes, "Gemini")?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (Gemini): invalid JSON: {e}")))?;
    resolve_json_image(agent, &val, "Gemini")
}

#[cfg(not(target_arch = "wasm32"))]
fn call_a1111(agent: &ureq::Agent, params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    let mut payload = json!({
        "init_images": [BASE64.encode(&req.image_png)],
        "mask": BASE64.encode(&req.white_mask_png),
        "prompt": params.effective_prompt(),
        "negative_prompt": params.negative_prompt,
        "denoising_strength": params.strength,
        "steps": params.steps,
        "cfg_scale": params.guidance,
        "width": req.width,
        "height": req.height,
        "inpainting_fill": 1,
        "inpaint_full_res": true,
        "inpaint_full_res_padding": 32,
        "mask_blur": params.feather.min(64),
        "seed": params.seed.unwrap_or(-1),
    });
    if !params.model.is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("override_settings".into(), json!({ "sd_model_checkpoint": params.model }));
    }
    let body = serde_json::to_vec(&payload).map_err(|e| EngineError::Other(format!("AI Fill (A1111): failed encoding request: {e}")))?;
    ctx.check()?;
    let mut builder = agent.post(&params.endpoint).header("Content-Type", "application/json");
    if let Some(key) = resolve_api_key(params, &["PHOTOCRAFT_AI_API_KEY"]) {
        builder = builder.header("Authorization", &format!("Bearer {key}"));
    }
    let resp = builder.send(&body[..]).map_err(|e| EngineError::Other(format!("AI Fill (Automatic1111): request failed: {e}")))?;
    ctx.progress(0.75, "Decoding AI response");
    let (status, _, bytes) = read_response_bytes(resp, "Automatic1111")?;
    check_http_status(status, &bytes, "Automatic1111")?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (Automatic1111): invalid JSON: {e}")))?;
    resolve_json_image(agent, &val, "Automatic1111")
}

#[cfg(not(target_arch = "wasm32"))]
fn upload_comfyui_image(agent: &ureq::Agent, base: &str, filename: &str, png: &[u8]) -> Result<String> {
    let boundary = "----PhotoCraftComfyUploadBoundary7MA4YWxkTrZu0gW";
    let body = build_multipart(boundary, &[("overwrite", "true")], &[("image", filename, "image/png", png)]);
    let resp = agent
        .post(&format!("{base}/upload/image"))
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): upload failed: {e}")))?;
    let (status, _, bytes) = read_response_bytes(resp, "ComfyUI upload")?;
    check_http_status(status, &bytes, "ComfyUI upload")?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): invalid upload JSON: {e}")))?;
    Ok(val.get("name").and_then(Value::as_str).unwrap_or(filename).to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_comfyui_output(agent: &ureq::Agent, base: &str, prompt_id: &str, ctx: &JobCtx) -> Result<(String, String, String)> {
    for attempt in 0..360 {
        ctx.check()?;
        let frac = 0.35 + (attempt as f32 / 360.0) * 0.45;
        ctx.progress(frac.min(0.8), "Waiting for ComfyUI generation");
        let resp = agent
            .get(&format!("{base}/history/{prompt_id}"))
            .call()
            .map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): history poll failed: {e}")))?;
        let (status, _, bytes) = read_response_bytes(resp, "ComfyUI history")?;
        check_http_status(status, &bytes, "ComfyUI history")?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): invalid history JSON: {e}")))?;
        if let Some(outputs) = val.get(prompt_id).and_then(|p| p.get("outputs")).and_then(Value::as_object) {
            for node_out in outputs.values() {
                if let Some(img) = node_out.get("images").and_then(Value::as_array).and_then(|a| a.first())
                    && let Some(fname) = img.get("filename").and_then(Value::as_str)
                {
                    let subfolder = img.get("subfolder").and_then(Value::as_str).unwrap_or("").to_string();
                    let kind = img.get("type").and_then(Value::as_str).unwrap_or("output").to_string();
                    return Ok((fname.to_string(), subfolder, kind));
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Err(EngineError::Other("AI Fill (ComfyUI): timed out waiting for output".into()))
}

#[cfg(not(target_arch = "wasm32"))]
fn call_comfyui(agent: &ureq::Agent, params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    let base = params.endpoint.trim_end_matches('/');
    let img_name = upload_comfyui_image(agent, base, "photocraft_input.png", &req.image_png)?;
    let mask_name = upload_comfyui_image(agent, base, "photocraft_mask.png", &req.white_mask_png)?;
    let graph = match params.workflow.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(template) => substitute_comfyui_workflow(template, &img_name, &mask_name, params)?,
        None => default_comfyui_workflow(&img_name, &mask_name, params),
    };
    let payload = json!({ "prompt": graph });
    let body = serde_json::to_vec(&payload).map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): failed encoding prompt: {e}")))?;
    ctx.check()?;
    let resp = agent
        .post(&format!("{base}/prompt"))
        .header("Content-Type", "application/json")
        .send(&body[..])
        .map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): queue failed: {e}")))?;
    let (status, _, bytes) = read_response_bytes(resp, "ComfyUI prompt")?;
    check_http_status(status, &bytes, "ComfyUI prompt")?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (ComfyUI): invalid prompt response: {e}")))?;
    let prompt_id =
        val.get("prompt_id").and_then(Value::as_str).ok_or_else(|| EngineError::Other("AI Fill (ComfyUI): response missing `prompt_id`".into()))?;
    let (filename, subfolder, kind) = poll_comfyui_output(agent, base, prompt_id, ctx)?;
    ctx.progress(0.85, "Downloading ComfyUI output");
    let view_url = format!("{base}/view?filename={filename}&subfolder={subfolder}&type={kind}");
    fetch_image_url(agent, &view_url, "ComfyUI view")
}

#[cfg(not(target_arch = "wasm32"))]
fn call_custom(agent: &ureq::Agent, params: &Params, req: &EncodedRequest, ctx: &JobCtx) -> Result<Vec<u8>> {
    let payload = json!({
        "prompt": params.effective_prompt(),
        "negative_prompt": params.negative_prompt,
        "image": BASE64.encode(&req.image_png),
        "mask": BASE64.encode(&req.white_mask_png),
        "width": req.width,
        "height": req.height,
        "strength": params.strength,
        "steps": params.steps,
        "guidance": params.guidance,
        "seed": params.seed.unwrap_or(-1),
        "model": params.model,
    });
    let body = serde_json::to_vec(&payload).map_err(|e| EngineError::Other(format!("AI Fill (Custom): failed encoding request: {e}")))?;
    ctx.check()?;
    let mut builder = agent.post(&params.endpoint).header("Content-Type", "application/json");
    if let Some(key) = resolve_api_key(params, &["PHOTOCRAFT_AI_API_KEY"]) {
        builder = builder.header("Authorization", &format!("Bearer {key}"));
    }
    let resp = builder.send(&body[..]).map_err(|e| EngineError::Other(format!("AI Fill (Custom): request failed: {e}")))?;
    ctx.progress(0.75, "Decoding AI response");
    let (status, content_type, bytes) = read_response_bytes(resp, "Custom")?;
    check_http_status(status, &bytes, "Custom")?;
    if content_type.starts_with("image/") {
        return Ok(bytes);
    }
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Other(format!("AI Fill (Custom): invalid JSON response: {e}")))?;
    resolve_json_image(agent, &val, "Custom")
}
