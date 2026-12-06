//! The prebuilt static ONNX Runtime contains CoreML code that calls `__isPlatformVersionAtLeast`
//! from Clang's runtime library, which rustc does not link on its own. Link it from the active
//! toolchain.
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = Command::new("clang")
        .arg("--print-runtime-dir")
        .output()
        .expect("running clang");
    let dir = String::from_utf8(out.stdout).expect("clang output");
    println!("cargo:rustc-link-arg={}/libclang_rt.osx.a", dir.trim());
}
