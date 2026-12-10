# Paper's Method

## Key Contribution

The paper introduces the Flow Poke Transformer (FPT), a sparse-interaction
motion model that predicts, for any query point, a distribution over its 2D
motion given an image and a few "pokes" (points with known motion). It is
designed for "what if" reasoning: specify a local motion and read off the
likely response of the rest of the scene, including its uncertainty.

## Approach

Image features from a DINOv2-R ViT-B/14 encoder (fine-tuned jointly) are
cross-attended by a transformer over poke and query tokens. Poke tokens embed
position (2D RoPE) and a Fourier embedding of the poke flow; query tokens use
a learned token instead of flow. A query-causal attention mask lets query
group g see only the first g pokes, so one teacher-forced pass trains the
unconditional distribution and every poke prefix. The output head predicts a
full-covariance Gaussian mixture per query (in float64) and the model is
trained by negative log-likelihood. Dense flow is the mixture mean on a query
grid; moving parts are segmented by thresholding the KL divergence between the
conditional and unconditional distributions; the mixture spread is the
uncertainty. For articulated objects the released model is fine-tuned on the
target domain with an exponentially halving learning rate.

## This gym's reference implementation

`method/fpt_reproduction/` builds the authors' `FlowPokeTransformer_Base`
from `method/flow-poke-transformer` (offline DINOv2 construction), loads the
released checkpoint and fine-tunes it on the gym's training generator with the
nested query-causal NLL (6k steps, batch 64, lr 1e-5 halving every 2k, encoder
at 224 px, quarter-pixel target dequantisation noise), calibrates the KL
threshold per poke count on its own generator scenes, and predicts with the
mixture mean. Paper settings it scales down: 448 px encoder input, 30k steps,
batch 128, lr 5e-7.

## Main Claims

Sparse pokes yield accurate dense motion (better than generic video or drag
baselines); the predicted distributions are multimodal where the motion is
ambiguous; predicted uncertainty correlates with error (Pearson 0.64); and
the KL-based score segments moving parts better than motion-magnitude
thresholding.
