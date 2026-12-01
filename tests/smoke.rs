use m2v::{Embedder, M2vError, OpenOptions};

#[test]
#[ignore = "TDD: TASK-M0-001"]
fn smoke_bootstrap() {
    let opts = OpenOptions::default();
    assert_eq!(opts.max_tokens, 256);
    let _res: Result<Embedder<384>, M2vError> = Embedder::open("nonexistent.m2v", opts);
}
