use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use photocraft_codecs::{ChannelLayout, Format, Image};
use photocraft_geom::Rect;
use serde_json::json;

use super::providers::{JsonImage, build_multipart, decode_base64_image, extract_image_from_json};
use super::{COMMAND, context_rect, feather_mask, resize_rgba8};

fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgba);
    }
    let img = Image::from_u8(w, h, ChannelLayout::Rgba, data).unwrap();
    photocraft_codecs::encode(&img, Format::Png, &Default::default()).unwrap()
}

#[test]
fn context_rect_expands_and_clamps_to_document() {
    let doc = Rect::new(0, 0, 200, 150);
    let sel = Rect::new(10, 10, 50, 50);
    let crop = context_rect(sel, doc, Some(30));
    assert_eq!(crop, Rect::new(0, 0, 80, 80));
}

#[test]
fn resize_rgba8_preserves_solid_color() {
    let src = [40u8, 120, 200, 255].repeat(16);
    let dst = resize_rgba8(&src, 4, 4, 8, 6);
    assert_eq!(dst.len(), 8 * 6 * 4);
    for px in dst.chunks_exact(4) {
        assert_eq!(px, [40, 120, 200, 255]);
    }
}

#[test]
fn feather_mask_softens_hard_edge() {
    let mut mask = vec![0.0f32; 9 * 9];
    for y in 3..6 {
        for x in 3..6 {
            mask[y * 9 + x] = 1.0;
        }
    }
    let soft = feather_mask(&mask, 9, 9, 1);
    assert!(soft[4 * 9 + 4] > 0.9);
    assert!(soft[2 * 9 + 4] > 0.0 && soft[2 * 9 + 4] < 1.0);
    assert_eq!(soft[0], 0.0);
}

#[test]
fn multipart_and_json_extractors_handle_all_provider_shapes() {
    let body = build_multipart("BOUND", &[("prompt", "fox")], &[("image", "a.png", "image/png", b"PNG")]);
    let s = String::from_utf8_lossy(&body);
    assert!(s.contains("--BOUND\r\n"));
    assert!(s.contains("name=\"prompt\"\r\n\r\nfox\r\n"));
    assert!(s.contains("filename=\"a.png\""));
    assert!(s.ends_with("--BOUND--\r\n"));

    let b64 = BASE64.encode(b"hello");
    assert_eq!(decode_base64_image(&format!("data:image/png;base64,{b64}")).unwrap(), b"hello");

    let openai = json!({ "data": [{ "b64_json": b64 }] });
    assert!(matches!(extract_image_from_json(&openai).unwrap(), JsonImage::Bytes(b) if b == b"hello"));

    let a1111 = json!({ "images": [b64] });
    assert!(matches!(extract_image_from_json(&a1111).unwrap(), JsonImage::Bytes(b) if b == b"hello"));

    let gemini = json!({ "candidates": [{ "content": { "parts": [{ "inlineData": { "mimeType": "image/png", "data": b64 } }] } }] });
    assert!(matches!(extract_image_from_json(&gemini).unwrap(), JsonImage::Bytes(b) if b == b"hello"));
}

#[test]
fn ai_fill_requires_selection_and_valid_provider() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    let err = s.execute(COMMAND, json!({"prompt": "sky"})).unwrap_err();
    assert!(err.to_string().contains("selection"), "{err}");

    s.execute("select.rect", json!({"x": 4, "y": 4, "width": 16, "height": 16})).unwrap();
    let err = s.execute(COMMAND, json!({"provider": "unknown_backend"})).unwrap_err();
    assert!(err.to_string().contains("unknown provider"), "{err}");
}

#[test]
fn ai_fill_end_to_end_with_local_http_backend_and_undo() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let reply_png = solid_png(32, 32, [20, 220, 40, 255]);
    let reply_b64 = BASE64.encode(&reply_png);
    let json_body = json!({ "image": reply_b64 }).to_string();

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut req_buf = vec![0u8; 4096];
        let _ = stream.read(&mut req_buf);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json_body.len(),
            json_body
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
    let initial_layers = s.active().unwrap().doc.walk().len();
    s.execute("select.rect", json!({"x": 8, "y": 8, "width": 16, "height": 16})).unwrap();

    let res = s
        .execute(
            COMMAND,
            json!({
                "prompt": "green forest",
                "provider": "custom",
                "endpoint": format!("http://{addr}/inpaint"),
                "feather": 0,
                "newLayer": true
            }),
        )
        .unwrap();
    server.join().unwrap();

    assert_eq!(res["provider"], "custom");
    let st = s.active().unwrap();
    assert_eq!(st.doc.walk().len(), initial_layers + 1);
    let new_id = photocraft_doc::LayerId(res["layer"].as_u64().unwrap());
    let layer = st.doc.layer(new_id).unwrap();
    assert_eq!(layer.name, "AI Fill: green forest");

    // Inside selection should be green; outside selection should be transparent on the new layer.
    let surf = layer.surface().unwrap();
    let inside = surf.rgba(12, 12);
    assert!(inside[1] > 0.8 && inside[0] < 0.2 && inside[3] > 0.9, "inside={inside:?}");
    let outside = surf.rgba(2, 2);
    assert!(outside[3] < 0.01, "outside={outside:?}");

    // Single undo removes the AI Fill layer cleanly.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.walk().len(), initial_layers);
}
