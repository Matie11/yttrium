## Summary
Describe what changed and why.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Performance / planner improvement
- [ ] Documentation / example profile
- [ ] CI / build / packaging

## Verification Checklist
- [ ] `cargo fmt --all -- --check` passes (and `app/src-tauri` formatted)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --workspace` passes
- [ ] `cd app && npm run build` passes (if frontend touched)
- [ ] `cd app/src-tauri && cargo clippy --all-targets -- -D warnings` passes (if Tauri crate touched)
- [ ] No secrets, API keys, `yttrium-endpoints.json`, personal paths, model weights, or unverified benchmark numbers are included
- [ ] Quality-first policy preserved (100% exact MoE routing, native weights, exact full-history KV cache)
