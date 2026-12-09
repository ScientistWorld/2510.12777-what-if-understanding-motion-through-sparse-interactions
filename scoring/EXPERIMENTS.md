# Experiments

Both experiments use procedurally generated 64x64 articulated scenes and the
same output format; they differ in how much interaction is given. Each reports
flow accuracy (`epe`, `pck_moving`), whether static regions stay still
(`epe_static`, a constraint), the quality of the full predictive distribution
(`nll`), localisation of the region set in motion (`miou`), and whether
predicted uncertainty is informative about the actual error
(`uncertainty_corr`).

## articulated_single_poke

One poke on the part that is being moved. Establishes whether a method can
infer, from appearance and a single local motion cue, which pixels belong to
the moved part (and to what is attached to it) and how each of them moves —
including the rotation field of a hinged part, where the flow varies across
the part, and the ambiguity of loosely attached pieces.

## articulated_multi_poke

Five pokes: one on the moved part plus four random foreground pixels, some
of which are static. Establishes whether additional interactions — including
"this pixel does not move" evidence — are integrated to sharpen both the
motion estimate and the moving-region estimate.
