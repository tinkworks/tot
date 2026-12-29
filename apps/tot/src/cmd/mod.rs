pub(crate) mod eval;
pub(crate) mod gate;
pub(crate) mod holdout;
pub(crate) mod lanes;
pub(crate) mod plan;
pub(crate) mod runs;
pub(crate) mod score;
pub(crate) mod train;

use std::path::Path;

/// Writes `contents` to `path` via a temp file + rename so readers never see a partial file.
pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{}.tmp-{}", path.file_name().and_then(|n| n.to_str()).unwrap_or("file"), std::process::id()));
    let written = std::fs::write(&tmp, contents).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        // The write or the rename failed: the temp file is this call's to remove.
        let _ = std::fs::remove_file(&tmp);
    }
    written
}
