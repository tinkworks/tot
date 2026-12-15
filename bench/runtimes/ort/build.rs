//! ONNX Runtime's prebuilt macOS library calls `__isPlatformVersionAtLeast` (CoreML availability
//! checks), which lives in clang's runtime library; rustc links with `-nodefaultlibs`, so add it.
#[expect(clippy::disallowed_methods, reason = "a build script asks the toolchain once")]
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let out = std::process::Command::new("xcrun").args(["clang", "-print-resource-dir"]).output().expect("xcrun clang");
        let dir = String::from_utf8(out.stdout).expect("utf-8 path");
        println!("cargo:rustc-link-arg-bins={}/lib/darwin/libclang_rt.osx.a", dir.trim());
    }
}
