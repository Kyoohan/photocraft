//! Selection Contextual Task Bar: Photoshop-style floating bar under an active selection with an
//! inline AI Fill prompt input, one-click Generate button, and Settings button.
//!
//! Shown when the active document has a non-empty selection, `Window › Contextual Task Bar` is on,
//! no dialog or higher-priority bar (Crop, Transform, Shape, Type, Frame) is active, and chrome is
//! visible.

use craft::behavior::kurbo::Point;
use craft::ui::buttons::Button;
use craft::ui::canvas_controls::TaskBar;
use craft::ui::contract::{Bind, Show as _};
use craft::ui::runtime::env::Label;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::{TaskBarContext, Tool};

struct SelectionTarget {
    doc: u64,
    bounds: [f64; 4],
}

fn target(app: &PhotocraftApp) -> Option<SelectionTarget> {
    if !app.ui.panels.context_task_bar
        || app.ui.tool == Tool::Crop
        || app.ui.transform.is_some()
        || app.transform_preview.is_some()
        || app.dialog_open()
        || crate::canvas::tools::in_gesture(app)
        || crate::view_cmds::chrome_hiding(app)
    {
        return None;
    }
    if !app.session.is_enabled(crate::ai_fill_ui::COMMAND) {
        return None;
    }
    let st = app.session.active()?;
    let sel = st.doc.selection.as_ref()?;
    let rect = sel.content_bounds().intersect(&st.doc.bounds());
    if rect.is_empty() {
        return None;
    }
    Some(SelectionTarget { doc: st.doc.id.0, bounds: [f64::from(rect.x0), f64::from(rect.y0), f64::from(rect.x1), f64::from(rect.y1)] })
}

/// Whether the Selection Contextual Task Bar can show now.
pub fn eligible(app: &PhotocraftApp) -> bool {
    target(app).is_some()
}

/// Shows the AI Fill contextual task bar under the active selection, inside `area`.
pub fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui, area: egui::Rect) -> bool {
    let Some(t) = target(app) else {
        return false;
    };
    app.ui.enter_task_bar_context(TaskBarContext::Selection { doc: t.doc });
    let [x0, y0, x1, y1] = t.bounds;
    let anchor = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
    let mut place = app.ui.panels.task_bar;
    let mut prompt = app.ui.ai_fill_prompt.clone();
    let mut generate = false;
    let mut open_settings = false;
    let output = TaskBar::new(Label::from(tl!("Selection Task Bar")), &anchor, Bind::bound(&mut place)).show(ui, area, |ui, cx| {
        let edit = ui.add(
            egui::TextEdit::singleline(&mut prompt)
                .desired_width(210.0)
                .hint_text(tl!("AI Fill: describe what to generate…")),
        );
        if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            generate = true;
        }
        if Button::new(Label::from(tl!("AI Fill"))).show(ui).clicked() {
            generate = true;
        }
        if Button::new(Label::from(tl!("Options…"))).show(ui).clicked() {
            open_settings = true;
        }
        cx.more_menu(ui);
    });
    app.ui.ai_fill_prompt = prompt;
    app.ui.panels.task_bar = place;
    if output.output.hide {
        app.ui.panels.context_task_bar = false;
        return true;
    }
    let r = output.output.rect;
    app.ui.task_bar_shown = Some([r.min.x, r.min.y, r.max.x, r.max.y]);
    if open_settings {
        let _ = crate::ai_fill_ui::open(app);
    } else if generate {
        let prompt_text = app.ui.ai_fill_prompt.trim().to_string();
        if let Err(e) = app.run(crate::ai_fill_ui::COMMAND, json!({ "prompt": prompt_text })) {
            crate::notices::error(app, e);
        }
    }
    true
}
