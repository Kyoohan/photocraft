//! Edit › AI Fill… (`edit.aiFill`): modal dialog for configuring prompt, cloud/local AI backend,
//! endpoint, model, API key, and blending options.
//!
//! Remembers provider, endpoint, model, and generation parameters in `Preferences::dialogs["edit.aiFill"]`
//! so both this dialog and the Selection Contextual Task Bar share the same settings across restarts.

use craft::ui::contract::Bind;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use craft::ui::runtime::memory::SaveKey;
use photocraft_engine::ai_fill_cmds::{PROVIDERS, REMEMBERED_PREFS};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::params::{captured, open_param};

/// Engine command id for AI Fill.
pub const COMMAND: &str = photocraft_engine::ai_fill_cmds::COMMAND;
const REMEMBER: &str = "photocraft.dialog.edit.aiFill";

fn rows() -> Vec<Param> {
    let providers = PROVIDERS.iter().map(|(k, l)| (k.to_string(), Label::from(tl!(l)))).collect();
    vec![
        Param::new("prompt", tl!("Prompt:"), ParamKind::text("")),
        Param::new("negativePrompt", tl!("Negative Prompt:"), ParamKind::text("")),
        Param::new("provider", tl!("Provider:"), ParamKind::choice(providers, Some("openai".into()))),
        Param::new("endpoint", tl!("Endpoint URL (blank = default):"), ParamKind::text("")),
        Param::new("model", tl!("Model (blank = default):"), ParamKind::text("")),
        Param::new("apiKey", tl!("API Key (blank = env var):"), ParamKind::text("")),
        Param::new("newLayer", tl!("Output to New Layer"), ParamKind::bool(true)),
        Param::new("sampleAllLayers", tl!("Sample All Layers"), ParamKind::bool(true)),
        Param::new("feather", tl!("Edge Feather (px):"), ParamKind::number(Some(0.0), Some(64.0), 4.0, 1.0, 0)),
        Param::new("strength", tl!("Strength:"), ParamKind::number(Some(0.05), Some(1.0), 0.85, 0.05, 2)),
        Param::new("steps", tl!("Steps:"), ParamKind::number(Some(1.0), Some(150.0), 25.0, 1.0, 0)),
        Param::new("guidance", tl!("Guidance:"), ParamKind::number(Some(1.0), Some(30.0), 7.0, 0.5, 1)),
    ]
}

fn defaults() -> DialogFields {
    let mut f = DialogFields::new();
    f.set("prompt", "");
    f.set("negativePrompt", "");
    f.set("provider", "openai");
    f.set("endpoint", "");
    f.set("model", "");
    f.set("apiKey", "");
    f.set("newLayer", true);
    f.set("sampleAllLayers", true);
    f.set("feather", 4.0);
    f.set("strength", 0.85);
    f.set("steps", 25.0);
    f.set("guidance", 7.0);
    f
}

fn initial_fields(app: &PhotocraftApp) -> DialogFields {
    let mut f = defaults();
    if !app.ui.ai_fill_prompt.is_empty() {
        f.set("prompt", app.ui.ai_fill_prompt.clone());
    }
    if let Some(saved) = app.session.prefs().dialogs.get(REMEMBERED_PREFS) {
        for key in ["negativePrompt", "provider", "endpoint", "model", "apiKey"] {
            if let Some(v) = saved.get(key).and_then(Value::as_str) {
                f.set(key, v);
            }
        }
        for key in ["newLayer", "sampleAllLayers"] {
            if let Some(b) = saved.get(key).and_then(Value::as_bool) {
                f.set(key, b);
            }
        }
        for key in ["feather", "strength", "steps", "guidance"] {
            if let Some(n) = saved.get(key).and_then(Value::as_f64) {
                f.set(key, n);
            }
        }
    }
    f
}

/// Opens the AI Fill dialog, capturing the active document id.
pub fn open(app: &mut PhotocraftApp) -> DialogId {
    let mut held = json!({});
    if let Some(st) = app.session.active() {
        held["document"] = json!(st.doc.id.0);
    }
    let fields = initial_fields(app);
    let dialog_rows = rows();
    let reset = defaults();
    let title = Label::from(tl!("AI Fill"));
    open_param(app, COMMAND, fields, held, move |fields| {
        ParamDialog::new(COMMAND, title.clone(), dialog_rows.clone())
            .values(Bind::bound(fields))
            .remember(SaveKey::named(REMEMBER))
            .reset_to(reset.clone())
    })
}

/// Whether `key` belongs to the AI Fill dialog.
pub(crate) fn owns(key: &str) -> bool {
    key == COMMAND
}

/// Validates that the document opened on is still active.
pub(crate) fn check(app: &mut PhotocraftApp, result: &ParamResult) -> Result<(), Label> {
    let held = captured(app, &result.key);
    let st = app.session.active().ok_or_else(|| Label::from(tl!("The document is closed")))?;
    if held.get("document").and_then(Value::as_u64) != Some(st.doc.id.0) {
        return Err(Label::from(tl!("The active document changed. Open AI Fill again.")));
    }
    if st.doc.selection.is_none() {
        return Err(Label::from(tl!("AI Fill requires an active selection.")));
    }
    Ok(())
}

/// Builds `edit.aiFill` command params from dialog fields.
pub(crate) fn params(f: &DialogFields) -> Value {
    let mut obj = serde_json::Map::new();
    let prompt = f.text("prompt").unwrap_or("").trim().to_string();
    obj.insert("prompt".into(), json!(prompt));
    if let Some(neg) = f.text("negativePrompt").filter(|s| !s.trim().is_empty()) {
        obj.insert("negativePrompt".into(), json!(neg.trim()));
    }
    let provider = f.text("provider").unwrap_or("openai");
    obj.insert("provider".into(), json!(provider));
    if let Some(ep) = f.text("endpoint").filter(|s| !s.trim().is_empty()) {
        obj.insert("endpoint".into(), json!(ep.trim()));
    }
    if let Some(model) = f.text("model").filter(|s| !s.trim().is_empty()) {
        obj.insert("model".into(), json!(model.trim()));
    }
    if let Some(key) = f.text("apiKey").filter(|s| !s.trim().is_empty()) {
        obj.insert("apiKey".into(), json!(key.trim()));
    }
    obj.insert("newLayer".into(), json!(f.bool("newLayer").unwrap_or(true)));
    obj.insert("sampleAllLayers".into(), json!(f.bool("sampleAllLayers").unwrap_or(true)));
    obj.insert("feather".into(), json!(f.number("feather").unwrap_or(4.0).round().clamp(0.0, 64.0) as u32));
    obj.insert("strength".into(), json!(f.number("strength").unwrap_or(0.85).clamp(0.05, 1.0)));
    obj.insert("steps".into(), json!(f.number("steps").unwrap_or(25.0).round().clamp(1.0, 150.0) as u32));
    obj.insert("guidance".into(), json!(f.number("guidance").unwrap_or(7.0).clamp(1.0, 30.0)));
    Value::Object(obj)
}

/// Saves non-prompt settings to `Preferences::dialogs["edit.aiFill"]` and starts the AI Fill job.
pub(crate) fn run(app: &mut PhotocraftApp, _ctx: &egui::Context, result: ParamResult) {
    let p = params(&result.fields);
    if let Some(prompt) = result.fields.text("prompt") {
        app.ui.ai_fill_prompt = prompt.to_string();
    }
    // Persist provider & options so the Selection Contextual Task Bar can run with one click.
    let mut saved = p.clone();
    if let Some(map) = saved.as_object_mut() {
        map.remove("prompt");
    }
    let _ = app.session.execute("prefs.set", json!({ "values": { "dialogs": { REMEMBERED_PREFS: saved } } }));
    if let Err(e) = app.run(COMMAND, p) {
        crate::notices::error(app, e);
    }
}
