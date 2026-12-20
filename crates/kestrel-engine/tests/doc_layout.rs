//! C154: the shared `registry::packed::DocLayout` splits documents exactly like the
//! trainer's batches (`data::HostBatch::from_rows`), so ops checked against DocLayout see
//! the same `positions` / `doc_start` the models get at training time.

use kestrel_cuda::registry::packed::DocLayout;
use kestrel_engine::data::{HostBatch, synth_docs};

#[test]
fn doc_layout_matches_host_batch() {
    for (b, s, mean_doc, seed) in [
        (4usize, 256usize, 17usize, 1u64),
        (2, 2048, 300, 2),
        (3, 64, 2, 3),
    ] {
        let tokens = synth_docs(1000, b, s, seed, Some(0), mean_doc);
        for (eos, masking) in [(Some(0), true), (None, false)] {
            let hb = HostBatch::from_rows(0, b, s, tokens.clone(), eos, masking);
            let l = DocLayout::from_tokens(&tokens, b, s, eos);
            assert_eq!(l.positions, hb.positions, "b={b} s={s} eos={eos:?}");
            assert_eq!(l.doc_start, hb.doc_start);
            assert_eq!(l.lengths, hb.doc_lengths);
            // Labels never cross a boundary: the trainer only ignores row ends, so a
            // document end inside a row predicts the next document's first token there.
            let t = l.targets(&tokens, -1);
            for i in 0..b * s {
                if l.is_doc_end(i) {
                    assert_eq!(t[i], -1);
                } else {
                    assert_eq!(t[i], hb.targets[i]);
                }
            }
        }
    }
}
