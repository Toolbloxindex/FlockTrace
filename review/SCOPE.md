# BP01 audit scope

The published pilot summaries and program were visible before the audit. Code here does not import the study implementation. Only BP01 is read, using an experiment predicate on every Parquet row access.

1. Audit field equality and color/slot consistency. Compare supplied overlap lists with the union of all published intervals in each recording. Distinguish any intersection, at least 20 ms, at least half the target, complete coverage, and overlapping pairs of separately scored windows. Reconcile crops by onset, offset, context and overlapping microphone samples.
2. Check exact audio segments, poses, recording and file identifiers across dates. Inspect channels and score input boundaries. Try crop length and frame count as an identity shortcut. Inspect spectral relationships between body and microphone signals as a warning test, without claiming physical isolation.
3. Rebuild the ensemble decision and controls from saved logits. Compare paired outcomes under row, crop-cluster and stem resampling. Try equal cluster and equal stem weights. Check sensitivity to individual callers and dates, near coincidences of onset and offset, and the matched ablation. Assess body consistency specifically when only one labeled caller is active.
4. The primary decision remains the locked rule. Further checks are post hoc and do not replace the original analysis. Output consists only of derived diagnostics.
