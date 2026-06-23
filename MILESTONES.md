# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 03:44] - none
- Audited the prior compact reproduction and found it was too loose for a defensible milestone above `none`.
- Rewired the active method to instantiate the upstream Flow Poke Transformer implementation at small scale, with the paper's sparse tokens, RoPE attention, adaptive conditioning, query-causal inference, and full-covariance GMM head.
- Fixed the evaluation contract so `eval/` regenerates deterministic benchmark labels instead of trusting method-provided labels.
- Submitting a fresh GPU smoke run to establish whether the upstream-FPT path reaches `method_runs` and supports the synthetic core claim.

### [2026-06-23 04:06] - core_claim_plus
- Continuation reset starts from `core_claim_plus`, one level below the previous `secondary_claims` claim.
- Audited method and evaluation code again: active code now uses the upstream FPT transformer/distribution computation with a local image embedder, and `eval/` reconstructs labels independently from method artifacts.
- Historical output artifacts still come from the older compact path, so submitting a fresh full local reproduction job to generate current scores for both synthetic settings.

## Stop Justification
- Not stopped.
