use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;

#[test]
fn sidecar_downloads_searches_and_rebuilds_mv2_memory() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = [0u8; 2048];
        let _ = stream.read(&mut request);
        let body = "<html><body><h1>Python</h1><p>Las listas de Python recorren colecciones y el diccionario asocia claves con valores.</p></body></html>";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes()).unwrap();
        stream.flush().unwrap();
    });
    let dir = tempfile::tempdir().unwrap();
    let catalog = serde_json::json!([{
        "key": "python",
        "name": "Python",
        "resources": [{"title": "Mini Python", "url": format!("http://{address}/python.html")}]
    }]);
    std::fs::write(
        dir.path().join("languages_catalog.json"),
        serde_json::to_string(&catalog).unwrap(),
    )
    .unwrap();
    let binary = env!("CARGO_BIN_EXE_genesys-da-memvid");

    let download = Command::new(binary)
        .args([
            "download-books",
            "--language",
            "python",
            "--limit",
            "1",
            "--memory-dir",
            dir.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(download.status.success(), "{:?}", download);
    let summary: serde_json::Value = serde_json::from_slice(&download.stdout).unwrap();
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["language_key"], "python");
    assert_eq!(summary["resources_ingested"], 1);
    assert!(summary["chunks_indexed"].as_u64().unwrap() >= 1);
    assert!(
        std::fs::read_dir(dir.path().join("knowledge"))
            .unwrap()
            .filter_map(|entry| entry.ok())
            .any(|entry| entry.path().extension().and_then(|value| value.to_str()) == Some("mv2"))
    );

    let search = Command::new(binary)
        .args([
            "search",
            "--query",
            "diccionario",
            "--limit",
            "3",
            "--memory-dir",
            dir.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(search.status.success(), "{:?}", search);
    let matches: serde_json::Value = serde_json::from_slice(&search.stdout).unwrap();
    assert!(!matches.as_array().unwrap().is_empty());
    assert!(
        matches[0]["content"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("diccionario")
    );

    let rebuild = Command::new(binary)
        .args(["rebuild", "--memory-dir", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(rebuild.status.success(), "{:?}", rebuild);
    let rebuilt: serde_json::Value = serde_json::from_slice(&rebuild.stdout).unwrap();
    assert!(rebuilt["entries"].as_u64().unwrap() >= 1);

    let languages = Command::new(binary)
        .args(["languages", "--memory-dir", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(languages.status.success(), "{:?}", languages);
    let catalog: serde_json::Value = serde_json::from_slice(&languages.stdout).unwrap();
    assert_eq!(catalog["languages"][0]["key"], "python");

    let status = Command::new(binary)
        .args(["status", "--memory-dir", dir.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(status.status.success(), "{:?}", status);
    let status_json: serde_json::Value = serde_json::from_slice(&status.stdout).unwrap();
    assert!(status_json["entries"].as_u64().unwrap() >= 1);
    assert!(status_json["knowledge_segments"].as_u64().unwrap() >= 1);
    server.join().unwrap();
}
