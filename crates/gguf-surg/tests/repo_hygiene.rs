use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.join("scripts/verify.sh").is_file().then_some(root)
}

fn banned_codename() -> &'static str {
    // Decoded from ASCII bytes so this hygiene test never embeds the literal token.
    const BYTES: [u8; 5] = [0x61, 0x74, 0x6c, 0x61, 0x73];
    std::str::from_utf8(&BYTES).expect("valid ascii")
}

fn assert_xml_comments_well_formed(path: &str, content: &str) {
    let mut rest = content;
    while let Some(start) = rest.find("<!--") {
        let after_open = &rest[start + 4..];
        let end = after_open
            .find("-->")
            .unwrap_or_else(|| panic!("{path}: unterminated XML comment"));
        let body = &after_open[..end];
        assert!(
            !body.contains("--"),
            "{path}: XML 1.0 §2.5 forbids '--' inside comment: {body:?}"
        );
        assert!(
            !body.ends_with('-'),
            "{path}: XML 1.0 §2.5 forbids trailing '-' before '-->': {body:?}"
        );
        rest = &after_open[end + 3..];
    }
}

fn collect_pattern_ids(svg: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut rest = svg;
    while let Some(idx) = rest.find("<pattern ") {
        let after = &rest[idx + "<pattern ".len()..];
        let end_tag = after.find('>').unwrap_or(after.len());
        let tag = &after[..end_tag];
        if let Some(id_pos) = tag.find("id=\"") {
            let id_start = &tag[id_pos + 4..];
            if let Some(id_end) = id_start.find('"') {
                ids.push(id_start[..id_end].to_owned());
            }
        }
        rest = &after[end_tag..];
    }
    ids
}

#[test]
fn forbids_github_actions_directory() {
    let Some(root) = workspace_root() else {
        return;
    };
    assert!(
        !root.join(".github").exists(),
        ".github directory is forbidden by repository policy"
    );
}

#[test]
fn svg_assets_have_no_internal_codename_ids_or_external_cdns() {
    let Some(root) = workspace_root() else {
        return;
    };
    let banned = banned_codename();
    for (rel, expected_pattern_id) in [
        ("assets/gguf-surg-plate.svg", "plate-grid"),
        ("assets/gguf-surg-plate-dark.svg", "plate-grid-dark"),
    ] {
        let svg = fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let trimmed = svg.trim();
        assert!(
            trimmed.starts_with("<svg ") && trimmed.ends_with("</svg>"),
            "{rel}: must be a standalone <svg>...</svg> document"
        );
        assert_xml_comments_well_formed(rel, &svg);

        let pattern_ids = collect_pattern_ids(&svg);
        assert_eq!(
            pattern_ids,
            vec![expected_pattern_id.to_owned()],
            "{rel}: expected sole <pattern id=\"{expected_pattern_id}\">, got {pattern_ids:?}"
        );
        assert!(
            svg.contains(&format!("fill=\"url(#{expected_pattern_id})\"")),
            "{rel}: expected fill=\"url(#{expected_pattern_id})\" reference"
        );

        let lower = svg.to_ascii_lowercase();
        assert!(
            !lower.contains(banned),
            "{rel}: contains prohibited internal codename"
        );

        let without_xmlns = svg.replace("xmlns=\"http://www.w3.org/2000/svg\"", "");
        let lower_urls = without_xmlns.to_ascii_lowercase();
        assert!(
            !lower_urls.contains("http://") && !lower_urls.contains("https://"),
            "{rel}: external http(s) URLs are prohibited in SVG assets"
        );
        assert!(
            !lower_urls.contains("@font-face") && !lower_urls.contains("data:font/"),
            "{rel}: embedded font payloads are unexpected in system-fallback SVG plates"
        );
    }
}

#[test]
fn readme_and_svgs_do_not_overclaim_sub_16mib_rss_on_multi_mib_headers() {
    let Some(root) = workspace_root() else {
        return;
    };
    let readme = fs::read_to_string(root.join("README.md")).expect("read README.md");
    let readme_lower = readme.to_ascii_lowercase();
    assert!(
        !readme_lower.contains("< 16 mib` rss on multi-mib headers")
            && !readme_lower.contains("< 16 mib rss on multi-mib headers"),
        "README.md must not claim < 16 MiB RSS on multi-MiB headers"
    );
    assert!(
        readme.contains("8 MiB")
            && readme.contains("O(header)")
            && readme_lower.contains("compact-header")
            && readme.contains("< 16 MiB"),
        "README.md must qualify < 16 MiB RSS to compact-header fixtures alongside 8 MiB stream buffer + O(header)"
    );

    for rel in [
        "assets/gguf-surg-plate.svg",
        "assets/gguf-surg-plate-dark.svg",
    ] {
        let svg = fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let lower = svg.to_ascii_lowercase();
        assert!(
            !lower.contains("16.0 mib cap") && !lower.contains("16 mib cap"),
            "{rel}: must not display an unqualified 16.0 MiB cap label"
        );
        assert!(
            svg.contains("16.0 MiB ref") && svg.contains("O(hdr)"),
            "{rel}: must qualify the Panel 03 reference line and O(hdr) scaling"
        );
    }
}
