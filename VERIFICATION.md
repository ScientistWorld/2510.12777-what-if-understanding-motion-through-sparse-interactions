# Verification Report (final hardening iteration)

## What was verified

- **Method fidelity:** the reference is the authors' `FlowPokeTransformer_Base`
  with the released weights, fine-tuned with the paper's nested query-causal
  NLL and halving learning-rate schedule; segmentation uses the paper's KL
  divergence between conditional and unconditional distributions; dense flow
  is the mixture mean. Scaled settings are listed in `briefing/method.md`.
- **Claim direction:** on the hidden test the reference beats `poke_radius`
  and `zero_flow` on every metric; KL segmentation (mIoU 0.73) beats the best
  threshold rule (0.42); uncertainty correlates with error (ρ ≈ 0.78); five
  pokes improve over one.
- **Scoring integrity:** see `HARDENING.md` — shortcuts, invalid outputs,
  crashes, metadata claims and planted score entries were run through the real
  evaluators; none outranks the reference.
- **Signal vs noise:** reference seeds −0.10 ± 0.07 rank units; the paper's
  448 px encoder variant +0.85 ± 0.03.
- **Structure:** `python validate.py` passes (one heuristic warning about the
  private test generator, which is intentional).

## Final judgment

- Milestone: core_claim_plus
- Ready for gym use: yes, provided `eval/test/` is withheld from scientists
- Key limitation: procedural articulated benchmark instead of DAM /
  TalkingHead; reference scaled to 224 px, 6k fine-tuning steps.
