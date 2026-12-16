use std::path::PathBuf;

#[test]
fn verifies_qt_created_segment_with_memvid_core() {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../qt/tests/fixtures/qt-mv2-compat.mv2");
    assert!(
        fixture.is_file(),
        "missing Qt MV2 fixture: {}",
        fixture.display()
    );
    memvid_core::Memvid::verify(&fixture, false).expect("memvid-core must verify the Qt segment");

    let mut reader =
        memvid_agent_core::memvid::reader::Reader::open(&fixture).expect("open Qt segment");
    assert_eq!(reader.frame_count(), 1);
    let frames = reader.enumerate().expect("enumerate Qt frames");
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].uri.as_deref(), Some("mv2://qt-compat"));
    let text = reader.read_text(frames[0].id).expect("read Qt frame");
    let record: serde_json::Value = serde_json::from_str(&text).expect("frame JSON");
    assert_eq!(record["id"], "qt-compat");
    assert_eq!(record["title"], "Compatibilidad Qt");
    assert_eq!(record["messages"][0]["content"], "hola");
    assert_eq!(record["messages"][1]["content"], "respuesta");
}
