use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cpp_dir = manifest_dir.join("../../cpp");
    let build_dir = cpp_dir.join("build");
    let lib_path = build_dir.join("libkvopt_bridge.a");
    let header_path = cpp_dir.join("include/kvopt_ffi.h");

    assert!(
        lib_path.exists(),
        "libkvopt_bridge.a not found at {}. Build the C++ bridge first with CMake.",
        lib_path.display()
    );

    println!("cargo:rerun-if-changed={}", lib_path.display());
    println!("cargo:rerun-if-changed={}", header_path.display());
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=kvopt_bridge");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
