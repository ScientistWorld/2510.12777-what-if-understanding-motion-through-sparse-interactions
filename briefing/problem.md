# Problem Definition

## Research Question

Given a single image and a small set of sparse user interactions that specify how one or more points should move, predict the resulting motion field at arbitrary query points in the scene. The prediction should handle ambiguous future motion, articulated objects, and regions that may remain static.

## Why It Matters

Sparse interaction is a natural interface for controllable video and image editing. A useful system should infer plausible object-level and part-level motion from very few constraints, rather than requiring a dense flow field from the user.

## Success Criteria

A successful solution predicts accurate query-point flow, identifies the moving region implied by the interaction, preserves static regions, and reports uncertainty that is meaningfully related to prediction error when the future motion is ambiguous.
