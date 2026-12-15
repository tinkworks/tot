//! Report file parsing: no input panics, and a file that parses serializes to JSON that
//! parses back to the same file.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::metrics::file::ReportFile;

fuzz_target!(|input: &[u8]| {
    if let Ok(file) = ReportFile::parse(input) {
        let json = file.to_json();
        let again = ReportFile::parse(json.as_bytes()).expect("own JSON parses");
        assert_eq!(again, file);
    }
    if let Ok(text) = std::str::from_utf8(input) {
        let _ = ReportFile::parse(text.as_bytes());
    }
});
