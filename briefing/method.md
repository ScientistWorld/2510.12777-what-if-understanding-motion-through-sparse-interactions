# Paper's Method

## Key Contribution

The paper introduces Flow Poke Transformer, a sparse-interaction motion model that predicts distributions over query-point flow from an image plus sparse pokes. It is designed to support "what if" interaction: a user specifies a possible local motion, and the model infers the likely resulting scene motion.

## Approach

The method encodes image features, builds tokens for observed pokes and target query points, embeds sparse flow values, applies query-causal self-attention over interaction tokens, and cross-attends to image tokens. The output head predicts a Gaussian mixture distribution over 2D flow for each query point, using full covariance matrices. Dense flow is obtained by evaluating the same sparse-query model on a grid of query points.

## Main Claims

The primary claim is that sparse interactions can predict plausible object and part motion more accurately than generic video or drag-editing baselines. Secondary claims are that the probabilistic output captures ambiguity, that uncertainty correlates with prediction error, and that dense evaluation can support moving-object segmentation.
