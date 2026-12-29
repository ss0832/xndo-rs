# Licence files for crates whose package ships none of their own

A few dependencies declare `MIT` in their Cargo manifest but publish no
licence file of their own in the crate package (`faer` ships only the
licences of the code it bundles, `COPYING.*`), so the MIT copyright and permission
notice they require cannot be copied from the registry. The files here are
the licence files from each crate's own upstream repository (the
`repository` field of its manifest), fetched unchanged on 2026-12-27.
`tools/collect_rust_licenses.py` attaches them to the crates below and
marks them as upstream copies.

| file | upstream | crates |
| --- | --- | --- |
| `equator-LICENSE` | https://github.com/sarah-ek/equator (LICENSE) | `equator`, `equator-macro` |
| `nano-gemm-LICENSE` | https://github.com/sarah-ek/nano-gemm (LICENSE) | `nano-gemm`, `nano-gemm-*` |
| `pulp-LICENSE` | https://github.com/sarah-quinones/pulp (LICENSE) | `pulp-wasm-simd-flag` |
| `faer-LICENSE` | https://github.com/sarah-quinones/faer-rs (LICENSE; the manifest names the Codeberg mirror of the same repository) | `faer`, `faer-traits` |
| `valuable-LICENSE` | https://github.com/tokio-rs/valuable (LICENSE) | `valuable` |
