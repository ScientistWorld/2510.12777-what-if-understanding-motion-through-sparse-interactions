# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-23 03:44] - none
- Audited the prior compact reproduction and found it was too loose for a defensible milestone above `none`.
- Rewired the active method to instantiate the upstream Flow Poke Transformer implementation at small scale, with the paper's sparse tokens, RoPE attention, adaptive conditioning, query-causal inference, and full-covariance GMM head.
- Fixed the evaluation contract so `eval/` regenerates deterministic benchmark labels instead of trusting method-provided labels.
- Submitting a fresh GPU smoke run to establish whether the upstream-FPT path reaches `method_runs` and supports the synthetic core claim.

## Stop Justification
- Not stopped.
