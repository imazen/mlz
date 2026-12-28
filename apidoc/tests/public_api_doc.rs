//! Writes `docs/public-api/` for `mlz`. Regenerate with `just api-doc`, verify with
//! `just api-doc-check`.

#[test]
fn public_api_surface_docs_are_current() {
    zenutils_apidoc::ApiDoc::new()
        .workspace_dir("..")
        .crates(["mlz"])
        .run();
}
