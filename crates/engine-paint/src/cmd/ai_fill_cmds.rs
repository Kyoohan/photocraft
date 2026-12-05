//! Edit › AI Fill… (`edit.aiFill`): Photoshop-style generative AI inpainting inside the active
//! selection, powered by either cloud APIs (OpenAI, Google Gemini) or local AI servers
//! (Automatic1111 / Forge, ComfyUI, or any custom HTTP inpainting endpoint).
//!
//! Runs as a background job (`crate::jobs::run`) so network/GPU inference never blocks the UI
//! thread and can be cancelled. Results land on a new non-destructive pixel layer above the active
//! layer by default (or directly into the active pixel layer when `newLayer: false`), as one undo
//! step.

mod providers;
#[cfg(test)]
mod tests;

use photocraft_codecs::{ChannelLayout, Format, Image, SampleType as CodecSample};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_compose::composite_to_surface;
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_geom::Rect;
use photocraft_paint::retouch::Region;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

use providers::{EncodedRequest, execute_request};

/// Engine command id for AI Fill.
pub const COMMAND: &str = "edit.aiFill";

/// Key in `Preferences::dialogs` storing remembered AI Fill provider & defaults.
pub const REMEMBERED_PREFS: &str = "edit.aiFill";

/// History step label.
const HISTORY: &str = "AI Fill";

/// Maximum context crop dimension in pixels before downscaling for inference.
const MAX_INFERENCE_DIM: u32 = 2048;

/// All supported AI Fill providers: `(key, label)`.
pub const PROVIDERS: [(&str, &str); 5] = [
    ("openai", "OpenAI (Cloud)"),
    ("gemini", "Google Gemini (Cloud)"),
    ("automatic1111", "Automatic1111 / Forge (Local)"),
    ("comfyui", "ComfyUI (Local)"),
    ("custom", "Custom HTTP Endpoint"),
];

/// Supported AI Fill backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    OpenAi,
    Gemini,
    Automatic1111,
    ComfyUi,
    Custom,
}

impl Provider {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai" => Some(Self::OpenAi),
            "gemini" => Some(Self::Gemini),
            "automatic1111" | "a1111" | "webui" | "forge" => Some(Self::Automatic1111),
            "comfyui" | "comfy" => Some(Self::ComfyUi),
            "custom" | "http" => Some(Self::Custom),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Gemini => "gemini",
            Self::Automatic1111 => "automatic1111",
            Self::ComfyUi => "comfyui",
            Self::Custom => "custom",
        }
    }

    pub fn default_endpoint(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1/images/edits",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta/models",
            Self::Automatic1111 => "http://127.0.0.1:7860/sdapi/v1/img2img",
            Self::ComfyUi => "http://127.0.0.1:8188",
            Self::Custom => "http://127.0.0.1:8000/inpaint",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::OpenAi => "gpt-image-1",
            Self::Gemini => "gemini-2.5-flash-image",
            Self::Automatic1111 => "",
            Self::ComfyUi => "v1-5-pruned-emaonly.safetensors",
            Self::Custom => "",
        }
    }
}

/// Default endpoint URL for a provider key (used by UI dialogs).
pub fn default_endpoint_for(key: &str) -> &'static str {
    Provider::parse(key).unwrap_or(Provider::OpenAi).default_endpoint()
}

/// Default model name for a provider key (used by UI dialogs).
pub fn default_model_for(key: &str) -> &'static str {
    Provider::parse(key).unwrap_or(Provider::OpenAi).default_model()
}

/// Parsed and validated parameters for an AI Fill job.
#[derive(Clone, Debug)]
pub(super) struct Params {
    pub prompt: String,
    pub negative_prompt: String,
    pub provider: Provider,
    pub endpoint: String,
    pub model: String,
    pub api_key: String,
    pub new_layer: bool,
    pub sample_all_layers: bool,
    pub strength: f32,
    pub steps: u32,
    pub guidance: f32,
    pub feather: u32,
    pub padding: Option<u32>,
    pub seed: Option<i64>,
    pub workflow: Option<String>,
}

impl Params {
    pub fn effective_prompt(&self) -> String {
        let trimmed = self.prompt.trim();
        if trimmed.is_empty() {
            "seamlessly fill the masked area matching the surrounding image lighting, perspective, and texture".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: COMMAND.into(), msg: msg.into() }
}

fn str_param(p: &Value, saved: Option<&Value>, key: &str) -> Result<Option<String>> {
    match p.get(key) {
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Null) | None => Ok(saved.and_then(|v| v.get(key)).and_then(Value::as_str).map(str::to_owned)),
        Some(v) => Err(bad(format!("`{key}` must be a string, not {v}"))),
    }
}

fn bool_param(p: &Value, saved: Option<&Value>, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(Value::Null) | None => Ok(saved.and_then(|v| v.get(key)).and_then(Value::as_bool).unwrap_or(default)),
        Some(v) => Err(bad(format!("`{key}` must be true or false, not {v}"))),
    }
}

fn f32_param(p: &Value, saved: Option<&Value>, key: &str, default: f32, min: f32, max: f32) -> Result<f32> {
    let raw = match p.get(key) {
        Some(Value::Null) | None => saved.and_then(|v| v.get(key)).and_then(Value::as_f64).unwrap_or(f64::from(default)),
        Some(v) => v.as_f64().filter(|n| n.is_finite()).ok_or_else(|| bad(format!("`{key}` must be a number, not {v}")))?,
    };
    Ok((raw as f32).clamp(min, max))
}

fn u32_param(p: &Value, saved: Option<&Value>, key: &str, default: u32, min: u32, max: u32) -> Result<u32> {
    let raw = match p.get(key) {
        Some(Value::Null) | None => saved.and_then(|v| v.get(key)).and_then(Value::as_u64).unwrap_or(u64::from(default)),
        Some(v) => v.as_u64().ok_or_else(|| bad(format!("`{key}` must be a non-negative integer, not {v}")))?,
    };
    Ok((raw.min(u64::from(u32::MAX)) as u32).clamp(min, max))
}

fn parse_params(s: &Session, p: &Value) -> Result<Params> {
    let saved = s.prefs().dialogs.get(REMEMBERED_PREFS);
    let provider_str = str_param(p, saved, "provider")?.unwrap_or_else(|| "openai".to_string());
    let provider = Provider::parse(&provider_str).ok_or_else(|| bad(format!("unknown provider `{provider_str}` (openai|gemini|automatic1111|comfyui|custom)")))?;
    let endpoint = str_param(p, saved, "endpoint")?
        .filter(|e| !e.trim().is_empty())
        .unwrap_or_else(|| provider.default_endpoint().to_string());
    let model = str_param(p, saved, "model")?
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| provider.default_model().to_string());
    let prompt = str_param(p, None, "prompt")?.unwrap_or_default();
    let negative_prompt = str_param(p, saved, "negativePrompt")?.unwrap_or_default();
    let api_key = str_param(p, saved, "apiKey")?.unwrap_or_default();
    let new_layer = bool_param(p, saved, "newLayer", true)?;
    let sample_all_layers = bool_param(p, saved, "sampleAllLayers", true)?;
    let strength = f32_param(p, saved, "strength", 0.85, 0.05, 1.0)?;
    let steps = u32_param(p, saved, "steps", 25, 1, 150)?;
    let guidance = f32_param(p, saved, "guidance", 7.0, 1.0, 30.0)?;
    let feather = u32_param(p, saved, "feather", 4, 0, 64)?;
    let padding = match p.get("padding") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(format!("`padding` must be an integer, not {v}")))?.min(2048) as u32),
    };
    let seed = match p.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_i64().ok_or_else(|| bad(format!("`seed` must be an integer, not {v}")))?),
    };
    let workflow = str_param(p, saved, "workflow")?;
    Ok(Params { prompt, negative_prompt, provider, endpoint, model, api_key, new_layer, sample_all_layers, strength, steps, guidance, feather, padding, seed, workflow })
}

/// Precondition: an open document with an active non-empty selection in a supported colour mode.
pub fn enabled(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or_else(|| "no open document".to_string())?;
    if matches!(st.doc.mode, ColorMode::Bitmap | ColorMode::Indexed) {
        return Err("AI Fill is not available in Bitmap or Indexed Color documents".into());
    }
    let sel = st.doc.selection.as_ref().ok_or_else(|| "AI Fill requires an active selection".to_string())?;
    if sel.content_bounds().intersect(&st.doc.bounds()).is_empty() {
        return Err("AI Fill requires a non-empty selection inside the canvas".into());
    }
    Ok(())
}

/// Computes the context window around `sel_bounds`, clamped to `doc_bounds`.
pub(super) fn context_rect(sel_bounds: Rect, doc_bounds: Rect, explicit_padding: Option<u32>) -> Rect {
    let side = sel_bounds.width().max(sel_bounds.height());
    let pad = explicit_padding.unwrap_or_else(|| (side / 2).clamp(64, 512)) as i32;
    Rect::new(
        sel_bounds.x0.saturating_sub(pad),
        sel_bounds.y0.saturating_sub(pad),
        sel_bounds.x1.saturating_add(pad),
        sel_bounds.y1.saturating_add(pad),
    )
    .intersect(&doc_bounds)
}

/// Bilinearly resizes an RGBA8 buffer from `(sw, sh)` to `(dw, dh)`.
pub(super) fn resize_rgba8(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let (sw_u, sh_u, dw_u, dh_u) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let mut out = vec![0u8; dw_u.saturating_mul(dh_u).saturating_mul(4)];
    if sw_u == 0 || sh_u == 0 || dw_u == 0 || dh_u == 0 {
        return out;
    }
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh_u {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh_u - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh_u - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw_u {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw_u - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw_u - 1);
            let wx = fx - x0 as f32;
            let i00 = (y0 * sw_u + x0) * 4;
            let i10 = (y0 * sw_u + x1) * 4;
            let i01 = (y1 * sw_u + x0) * 4;
            let i11 = (y1 * sw_u + x1) * 4;
            let dst = (y * dw_u + x) * 4;
            for c in 0..4 {
                let top = f32::from(src[i00 + c]) * (1.0 - wx) + f32::from(src[i10 + c]) * wx;
                let bot = f32::from(src[i01 + c]) * (1.0 - wx) + f32::from(src[i11 + c]) * wx;
                out[dst + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Applies a separable box blur of `radius` pixels to a single-channel mask `[0.0..=1.0]`.
pub(super) fn feather_mask(mask: &[f32], w: usize, h: usize, radius: u32) -> Vec<f32> {
    let r = radius as usize;
    if r == 0 || w == 0 || h == 0 || mask.len() != w * h {
        return mask.to_vec();
    }
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut sum = 0.0f32;
            for xi in x0..=x1 {
                sum += mask[row + xi];
            }
            horiz[row + x] = sum / (x1 - x0 + 1) as f32;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        let count = (y1 - y0 + 1) as f32;
        for x in 0..w {
            let mut sum = 0.0f32;
            for yi in y0..=y1 {
                sum += horiz[yi * w + x];
            }
            out[y * w + x] = (sum / count).clamp(0.0, 1.0);
        }
    }
    out
}

fn encode_rgba_png(w: u32, h: u32, rgba: Vec<u8>) -> Result<Vec<u8>> {
    let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba).map_err(|e| EngineError::Other(format!("AI Fill: failed building PNG: {e}")))?;
    photocraft_codecs::encode(&img, Format::Png, &Default::default()).map_err(|e| EngineError::Other(format!("AI Fill: failed encoding PNG: {e}")))
}

fn extract_mask_coverage(sel: &Surface, rect: Rect) -> Vec<f32> {
    let reg = Region::read(sel, rect);
    let count = (rect.width() as usize).saturating_mul(rect.height() as usize);
    let mut cov = vec![0.0f32; count];
    let ch = reg.ch.max(1);
    for (dst, px) in cov.iter_mut().zip(reg.data.chunks_exact(ch)) {
        *dst = px[0].clamp(0.0, 1.0);
    }
    cov
}

fn extract_context_rgba(doc: &Document, active_layer: Option<LayerId>, rect: Rect, sample_all_layers: bool) -> Result<Vec<u8>> {
    let rgba_fmt = PixelFormat::new(ColorMode::Rgb, SampleType::U8, true);
    let surf = if sample_all_layers {
        composite_to_surface(doc, rect, rgba_fmt, None)
    } else if let Some(src) = active_layer.and_then(|id| doc.layer(id)).and_then(Layer::surface) {
        let reg = Region::read(src, rect);
        let mut out = vec![0u8; (rect.width() as usize) * (rect.height() as usize) * 4];
        for (dst, px) in out.as_chunks_mut::<4>().0.iter_mut().zip(reg.data.chunks_exact(reg.ch.max(1))) {
            let (r, g, b, a) = match reg.ch {
                1 => (px[0], px[0], px[0], 1.0),
                2 => (px[0], px[0], px[0], px[1]),
                3 => (px[0], px[1], px[2], 1.0),
                _ => (px[0], px[1], px[2], px[3]),
            };
            dst[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        return Ok(out);
    } else {
        composite_to_surface(doc, rect, rgba_fmt, None)
    };
    let reg = Region::read(&surf, rect);
    let mut out = vec![0u8; (rect.width() as usize) * (rect.height() as usize) * 4];
    for (dst, px) in out.as_chunks_mut::<4>().0.iter_mut().zip(reg.data.as_chunks::<4>().0) {
        dst[0] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        dst[3] = (px[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    Ok(out)
}

fn prepare_request(
    doc: &Document,
    active_layer: Option<LayerId>,
    crop: Rect,
    mask_cov: &[f32],
    sample_all_layers: bool,
) -> Result<EncodedRequest> {
    let raw_w = crop.width();
    let raw_h = crop.height();
    let mut rgba = extract_context_rgba(doc, active_layer, crop, sample_all_layers)?;
    let (send_w, send_h) = if raw_w > MAX_INFERENCE_DIM || raw_h > MAX_INFERENCE_DIM {
        let scale = (MAX_INFERENCE_DIM as f32 / raw_w.max(raw_h) as f32).min(1.0);
        (((raw_w as f32 * scale).round() as u32).max(1), ((raw_h as f32 * scale).round() as u32).max(1))
    } else {
        (raw_w, raw_h)
    };
    if send_w != raw_w || send_h != raw_h {
        rgba = resize_rgba8(&rgba, raw_w, raw_h, send_w, send_h);
    }
    let mut white_mask = vec![0u8; (raw_w as usize) * (raw_h as usize) * 4];
    let mut alpha_mask = vec![0u8; (raw_w as usize) * (raw_h as usize) * 4];
    for (i, &c) in mask_cov.iter().enumerate() {
        let v = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        let off = i * 4;
        // White = fill, black = keep.
        white_mask[off] = v;
        white_mask[off + 1] = v;
        white_mask[off + 2] = v;
        white_mask[off + 3] = 255;
        // OpenAI convention: alpha 0 = fill, alpha 255 = keep.
        alpha_mask[off] = 255;
        alpha_mask[off + 1] = 255;
        alpha_mask[off + 2] = 255;
        alpha_mask[off + 3] = 255u8.saturating_sub(v);
    }
    if send_w != raw_w || send_h != raw_h {
        white_mask = resize_rgba8(&white_mask, raw_w, raw_h, send_w, send_h);
        alpha_mask = resize_rgba8(&alpha_mask, raw_w, raw_h, send_w, send_h);
    }
    Ok(EncodedRequest {
        image_png: encode_rgba_png(send_w, send_h, rgba)?,
        white_mask_png: encode_rgba_png(send_w, send_h, white_mask)?,
        alpha_mask_png: encode_rgba_png(send_w, send_h, alpha_mask)?,
        width: send_w,
        height: send_h,
    })
}

/// Decoded RGBA8 pixels fitted to `crop` dimensions, paired with the feathered selection mask.
struct FillResult {
    crop: Rect,
    rgba: Vec<u8>,
    mask: Vec<f32>,
}

fn result_layer_name(doc: &Document, prompt: &str) -> String {
    let trimmed = prompt.trim();
    let base = if trimmed.is_empty() {
        "AI Fill".to_string()
    } else {
        let short: String = trimmed.chars().take(36).collect();
        if trimmed.chars().count() > 36 { format!("AI Fill: {short}…") } else { format!("AI Fill: {short}") }
    };
    if doc.walk().into_iter().any(|(_, _, l)| l.name == base) { doc.next_layer_name(&base) } else { base }
}

fn rgba_to_doc_pixel(r: f32, g: f32, b: f32, a: f32, mode: ColorMode, dst: &mut [f32]) {
    match (mode, dst.len()) {
        (ColorMode::Grayscale, 2) => {
            dst[0] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            dst[1] = a;
        }
        (ColorMode::Grayscale, 1) => {
            dst[0] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        (ColorMode::Cmyk, 5) => {
            let k = 1.0 - r.max(g).max(b);
            let denom = (1.0 - k).max(1e-6);
            dst[0] = (1.0 - r - k) / denom;
            dst[1] = (1.0 - g - k) / denom;
            dst[2] = (1.0 - b - k) / denom;
            dst[3] = k;
            dst[4] = a;
        }
        (_, 4) => {
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
            dst[3] = a;
        }
        (_, 3) => {
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        }
        _ => {
            if let Some(first) = dst.first_mut() {
                *first = r;
            }
        }
    }
}

fn apply_to_new_layer(doc: &mut Document, anchor: Option<LayerId>, prompt: &str, res: &FillResult) -> Result<(Rect, LayerId)> {
    let base = doc.pixel_format();
    let fmt = PixelFormat::new(base.mode, base.sample, true);
    let ch = fmt.channels();
    let count = (res.crop.width() as usize) * (res.crop.height() as usize);
    let mut data = vec![0.0f32; count * ch];
    for i in 0..count {
        let m = res.mask[i].clamp(0.0, 1.0);
        if m <= 0.0 {
            continue;
        }
        let off = i * 4;
        let r = f32::from(res.rgba[off]) / 255.0;
        let g = f32::from(res.rgba[off + 1]) / 255.0;
        let b = f32::from(res.rgba[off + 2]) / 255.0;
        let a = (f32::from(res.rgba[off + 3]) / 255.0) * m;
        rgba_to_doc_pixel(r, g, b, a, base.mode, &mut data[i * ch..(i + 1) * ch]);
    }
    let mut layer = Layer::raster(result_layer_name(doc, prompt), fmt);
    crate::pixels_mut(&mut layer)?.write_region(res.crop, &data);
    let nid = crate::layer_place::insert_new(doc, anchor, layer, crate::layer_place::Place::Above);
    Ok((res.crop, nid))
}

fn apply_to_active_layer(doc: &mut Document, id: LayerId, res: &FillResult) -> Result<Rect> {
    crate::commands::check_pixels_unlocked(doc, id)?;
    let layer = doc.layer_mut(id).ok_or_else(|| EngineError::Other(format!("layer {} not found", id.0)))?;
    let surf = crate::pixels_mut(layer)?;
    let fmt = surf.format();
    let ch = fmt.channels();
    let reg = Region::read(surf, res.crop);
    let mut data = reg.data;
    let count = (res.crop.width() as usize) * (res.crop.height() as usize);
    let mut tmp = vec![0.0f32; ch];
    for i in 0..count {
        let m = res.mask[i].clamp(0.0, 1.0);
        if m <= 0.0 {
            continue;
        }
        let off = i * 4;
        let r = f32::from(res.rgba[off]) / 255.0;
        let g = f32::from(res.rgba[off + 1]) / 255.0;
        let b = f32::from(res.rgba[off + 2]) / 255.0;
        let a = f32::from(res.rgba[off + 3]) / 255.0;
        rgba_to_doc_pixel(r, g, b, a, fmt.mode, &mut tmp);
        let dst = &mut data[i * ch..(i + 1) * ch];
        for c in 0..ch {
            dst[c] = dst[c] * (1.0 - m) + tmp[c] * m;
        }
    }
    surf.write_region(res.crop, &data);
    Ok(res.crop)
}

/// Executes `edit.aiFill` as a cancellable background job.
pub fn ai_fill(s: &mut Session, p: &Value) -> Result<Value> {
    if let Err(msg) = enabled(s) {
        return Err(EngineError::Other(msg));
    }
    let params = parse_params(s, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let doc_bounds = st.doc.bounds();
    let sel = st.doc.selection.as_ref().ok_or_else(|| EngineError::Other("AI Fill requires an active selection".into()))?;
    let sel_bounds = sel.content_bounds().intersect(&doc_bounds);
    if sel_bounds.is_empty() {
        return Err(EngineError::Other("AI Fill requires a non-empty selection inside the canvas".into()));
    }
    let crop = context_rect(sel_bounds, doc_bounds, params.padding);
    let anchor = st.active_layer;
    if !params.new_layer {
        let lid = anchor.ok_or_else(|| EngineError::Other("AI Fill into current layer requires an active pixel layer".into()))?;
        crate::commands::check_pixels_unlocked(&st.doc, lid)?;
        if st.doc.layer(lid).and_then(Layer::surface).is_none() {
            return Err(EngineError::Other("AI Fill into current layer requires a pixel layer (or enable New Layer)".into()));
        }
    }
    let doc_snap = st.doc.clone();
    let provider_key = params.provider.key();
    let prompt_for_layer = params.prompt.clone();
    let new_layer = params.new_layer;
    crate::jobs::run(
        s,
        HISTORY,
        true,
        move |ctx| {
            ctx.progress(0.05, "Preparing image and mask");
            let sel_snap = doc_snap.selection.as_ref().ok_or_else(|| EngineError::Other("selection missing".into()))?;
            let raw_mask = extract_mask_coverage(sel_snap, crop);
            let req = prepare_request(&doc_snap, anchor, crop, &raw_mask, params.sample_all_layers)?;
            let resp_bytes = execute_request(&params, &req, ctx)?;
            ctx.check()?;
            ctx.progress(0.90, "Compositing AI Fill result");
            let decoded = photocraft_codecs::decode(&resp_bytes)
                .map_err(|e| EngineError::Other(format!("AI Fill: failed decoding returned image: {e}")))?
                .convert(ChannelLayout::Rgba, CodecSample::U8);
            let rgba = resize_rgba8(decoded.data(), decoded.width(), decoded.height(), crop.width(), crop.height());
            let mask = feather_mask(&raw_mask, crop.width() as usize, crop.height() as usize, params.feather);
            Ok(FillResult { crop, rgba, mask })
        },
        move |s, filled| {
            if new_layer {
                let (damage, nid) = s.edit(HISTORY, |doc, active| {
                    let r = apply_to_new_layer(doc, anchor, &prompt_for_layer, &filled)?;
                    *active = Some(r.1);
                    Ok(r)
                })?;
                s.hint_damage(damage);
                Ok(json!({
                    "provider": provider_key,
                    "layer": nid.0,
                    "bounds": [damage.x0, damage.y0, damage.x1, damage.y1],
                }))
            } else {
                let lid = anchor.ok_or_else(|| EngineError::Other("no active layer".into()))?;
                let damage = s.edit(HISTORY, |doc, _| apply_to_active_layer(doc, lid, &filled))?;
                s.hint_damage(damage);
                Ok(json!({
                    "provider": provider_key,
                    "layer": lid.0,
                    "bounds": [damage.x0, damage.y0, damage.x1, damage.y1],
                }))
            }
        },
    )
}

/// Command table for `edit.aiFill`.
pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "edit.aiFill",
        "AI Fill…",
        ["Edit"],
        None,
        r##"{"prompt":string="" (what to generate inside the selection),"negativePrompt":string="","provider":"openai|gemini|automatic1111|comfyui|custom"="openai","endpoint":string? (provider URL),"model":string?,"apiKey":string? (falls back to env vars),"newLayer":bool=true (output on a new layer above active),"sampleAllLayers":bool=true,"strength":0.05..1.0=0.85,"steps":1..150=25,"guidance":1.0..30.0=7.0,"feather":0..64=4,"padding":u32?,"seed":i64?,"workflow":string? (ComfyUI workflow template JSON)} → {"provider","layer","bounds":[x0,y0,x1,y1]}"##,
        enabled,
        ai_fill
    )]
}
