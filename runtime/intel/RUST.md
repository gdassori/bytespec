# Intel fixed B3 Rust path

From this directory on Linux with Rust 1.87 or newer:

```sh
rustc --edition=2021 -Dwarnings --test b3.rs -o b3-tests
./b3-tests
rustc --edition=2021 -Dwarnings --crate-type lib b3.rs
rustc --edition=2021 -Dwarnings --extern b3=libb3.rlib inspect.rs -o b3-inspect
./b3-inspect "$CORE_GGUF" "$PLE_GGUF"
```

Use previously verified, immutable model files. The inspector checks GGUF
directory bounds and embedding geometry, records the draft graph, checks PRISM metadata and expert tier maps, and reads the seed frame. It does
not authenticate model contents, initialize the GPU or measure throughput.
The tests use sparse fixtures and mock the synchronous Intel ABI.
