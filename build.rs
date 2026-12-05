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
        let mut build = cxx_build::bridge("pipeline/validation/cudaq_ffi.rs");
        build
            .file("pipeline/validation/cudaq_bridge.cpp")
            .include(".")
            .std("c++20");
        if let Ok(inc) = std::env::var("CUDAQ_INCLUDE_DIR") {
            build.include(inc);
        }
        if let Ok(lib) = std::env::var("CUDAQ_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
        }
        build.compile("hydrogen_cudaq_bridge");
        println!("cargo:rustc-link-lib=cudaq");
        println!("cargo:rustc-link-lib=custatevec");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_ffi.rs");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.hpp");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.cpp");
    }
}
