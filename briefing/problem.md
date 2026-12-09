# Problem Definition

## Research Question

Given one image and a few sparse "pokes" — pixel positions together with the
2D motion that each of those pixels undergoes — predict the motion at every
other point of the scene. The answer is a *distribution* over the 2D flow of
each query point, because a few pokes rarely determine the motion uniquely
(which part is attached to which, how far a loosely attached piece follows).

## Setting in this gym

Scenes are procedurally generated 64x64 images of articulated assemblies:
textured bodies carrying parts that rotate about a hinge pin or slide along a
rail, possibly with further pieces attached rigidly or loosely to a moving
part, plus clutter, decoy markers, background texture and pixel noise. In
every scene exactly one part is driven; everything kinematically attached to
it moves with it (loose pieces only follow with some probability), all else is
static. The first poke always lies on the driven part; further pokes are
random foreground pixels (moving or not). Motions are the true per-pixel
displacements of the rendered parts.

The training-scene generator (`data/scenes.py`) is public and can produce
unlimited training data. Test scenes come from the same distribution, drawn
with seeds that only the hidden evaluator knows.

## Why It Matters

Sparse interaction is a natural interface for understanding and controlling
motion: a model that answers "what moves, and how, if I push here?" has to
understand object structure (parts, joints, attachment) from appearance alone
and has to represent its uncertainty honestly where the scene is ambiguous.

## Success Criteria

A good solution predicts accurate flow on the moving points, keeps static
points still, localises the region set in motion by the pokes, assigns high
likelihood to the true motion, and reports uncertainty that tracks its actual
error — with one poke and with several.
