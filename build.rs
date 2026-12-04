fn main() {
    #[cfg(feature = "cantera-ffi")]
    {
        cxx_build::bridge("pipeline/reactors/cantera_ffi.rs")
            .file("pipeline/reactors/cantera_bridge.cpp")
            .std("c++17")
            .compile("hydrogen_cantera_bridge");
        println!("cargo:rustc-link-lib=cantera");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_ffi.rs");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_bridge.hpp");
        println!("cargo:rerun-if-changed=pipeline/reactors/cantera_bridge.cpp");
    }

    #[cfg(feature = "cudaq-ffi")]
    {
        cxx_build::bridge("pipeline/validation/cudaq_ffi.rs")
            .file("pipeline/validation/cudaq_bridge.cpp")
            .std("c++20")
            .compile("hydrogen_cudaq_bridge");
        println!("cargo:rustc-link-lib=cudaq");
        println!("cargo:rustc-link-lib=custatevec");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_ffi.rs");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.hpp");
        println!("cargo:rerun-if-changed=pipeline/validation/cudaq_bridge.cpp");
    }
}
