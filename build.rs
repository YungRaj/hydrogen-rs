//! Build script compiling optional Cantera and CUDA-Q C++ FFI bridges when enabled.

fn main() {
    #[cfg(feature = "cantera-ffi")]
    {
        let mut build = cxx_build::bridge("pipeline/reactors/cantera_ffi.rs");
        build
            .file("pipeline/reactors/cantera_bridge.cpp")
            .include(".")
            .std("c++17");
        if let Ok(inc) = std::env::var("CANTERA_INCLUDE_DIR") {
            build.include(inc);
        }
        if let Ok(lib) = std::env::var("CANTERA_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
        }
        build.compile("hydrogen_cantera_bridge");
        println!("cargo:rustc-link-lib=cantera");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_ffi.rs");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_bridge.hpp");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_bridge.cpp");
    }

    #[cfg(feature = "cudaq-ffi")]
    {
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let lib_path = out_dir.join("libhydrogen_cudaq_bridge.so");
        let nvqpp = std::env::var("CUDAQ_CXX").unwrap_or_else(|_| "nvq++".to_owned());
        let mut cmd = std::process::Command::new(&nvqpp);
        cmd.arg("--target")
            .arg("nvidia")
            .arg("-shared")
            .arg("-fPIC")
            .arg("-std=c++20")
            .arg("-I")
            .arg(".")
            .arg("pipeline/validation/cudaq_bridge.cpp")
            .arg("-o")
            .arg(&lib_path);
        if let Ok(inc) = std::env::var("CUDAQ_INCLUDE_DIR") {
            cmd.arg("-I").arg(inc);
        }
        let status = cmd.status().unwrap_or_else(|e| {
            panic!("failed to invoke CUDA-Q compiler `{nvqpp}`: {e}");
        });
        assert!(status.success(), "`nvq++` failed with status {status}");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
        if let Ok(lib) = std::env::var("CUDAQ_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
        }
        println!("cargo:rustc-link-lib=dylib=hydrogen_cudaq_bridge");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_ffi.rs");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.hpp");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.cpp");
    }
}
