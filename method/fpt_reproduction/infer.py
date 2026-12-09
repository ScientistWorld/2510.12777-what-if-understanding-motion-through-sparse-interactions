"""Inference helpers for the scaled FPT: dense GMM prediction and KL segmentation."""

from __future__ import annotations

import torch

from pathlib import Path

from method.fpt_reproduction.model import OfficialTinyFPT, ReleasedFPT

ROOT = Path(__file__).resolve().parents[2]


def build_model(cfg: dict) -> OfficialTinyFPT:
    if cfg.get("arch", "tiny") == "fpt_base":
        return ReleasedFPT(image_size=cfg["image_size"], components=cfg["components"])
    return OfficialTinyFPT(
        width=cfg["width"], depth=cfg["depth"], d_head=cfg["d_head"], components=cfg["components"],
        image_size=64, image_encoder=cfg["image_encoder"], image_embed_dim=cfg["image_embed_dim"],
        patch_size=cfg["patch_size"], image_depth=cfg["image_depth"], image_heads=cfg["image_heads"],
    )


def model_from_checkpoint(ckpt: dict, device) -> OfficialTinyFPT:
    """Model of a saved run; runs without own weights point at the released checkpoint (zero-shot)."""
    model = build_model(ckpt["config"])
    if ckpt.get("model") is not None:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_released(ROOT / ckpt["released_path"])
    return model.to(device).eval()


@torch.no_grad()
def gmm_params(model, image, poke_pos, poke_flow, query_pos, chunk: int = 1024):
    """Per-query GMM (logits [B,Q,M], means [B,Q,M,2], scale_tril [B,Q,M,2,2]) in float64.

    Queries never attend to each other, so evaluating them in chunks gives the
    same distributions as one pass.
    """
    d_img = model.embed_image(image)
    logits, means, trils = [], [], []
    for s in range(0, query_pos.shape[1], chunk):
        dist = model(image, poke_pos, poke_flow, query_pos[:, s:s + chunk], d_img=d_img)
        logits.append(dist.mixture_distribution.logits)
        means.append(dist.component_distribution.loc)
        trils.append(dist.component_distribution.scale_tril)
    return torch.cat(logits, 1), torch.cat(means, 1), torch.cat(trils, 1)


def gaussian_kl(mu0, L0, mu1, L1):
    """KL(N(mu0, L0 L0^T) || N(mu1, L1 L1^T)) for 2D Gaussians (broadcasting)."""
    shape = torch.broadcast_shapes(L0.shape, L1.shape)
    L0, L1 = L0.expand(shape), L1.expand(shape)
    mu0, mu1 = mu0.expand(shape[:-1]), mu1.expand(shape[:-1])
    m = torch.linalg.solve_triangular(L1, L0, upper=False)
    trace = (m * m).sum(dim=(-1, -2))
    d = torch.linalg.solve_triangular(L1, (mu1 - mu0)[..., None], upper=False)[..., 0]
    maha = (d * d).sum(-1)
    logdet = 2 * (torch.log(torch.diagonal(L1, dim1=-2, dim2=-1)).sum(-1)
                  - torch.log(torch.diagonal(L0, dim1=-2, dim2=-1)).sum(-1))
    return 0.5 * (trace + maha - 2.0 + logdet)


def matched_bound_kl(logits_f, mu_f, L_f, logits_g, mu_g, L_g):
    """Matched-bound approximation of KL(f || g) between GMMs (Goldberger & Greenspan, 2003).

    Each component a of f is matched to the component b of g minimising
    KL(f_a || g_b) - log w_b; then KL ~ sum_a pi_a [KL(f_a || g_m(a)) + log pi_a - log w_m(a)].
    """
    logw_f = torch.log_softmax(logits_f, -1)
    logw_g = torch.log_softmax(logits_g, -1)
    kl_ab = gaussian_kl(mu_f[..., :, None, :], L_f[..., :, None, :, :], mu_g[..., None, :, :], L_g[..., None, :, :, :])
    cost = kl_ab - logw_g[..., None, :]
    best = cost.min(dim=-1).values
    return (logw_f.exp() * (best + logw_f)).sum(-1).clamp_min(0.0)


def mixture_mean(logits, means):
    return (torch.softmax(logits, -1)[..., None] * means).sum(-2)


@torch.no_grad()
def predict_arrays(model, inputs: dict, device, taus: dict | None, batch: int = 32, drop_pokes: bool = False):
    """Run the model on an inputs dict and return the benchmark output tensors (float32, CPU).

    The conditional distribution uses all pokes; the unconditional one uses
    none. Moving-part segmentation thresholds their matched-bound KL (paper
    Eq. 3) at the calibrated threshold for this poke count.
    """
    n = inputs["image"].shape[0]
    k = inputs["poke_pos"].shape[1]
    out = {"flow": [], "mix_logits": [], "means": [], "scale_tril": [], "seg_prob": [], "kl": []}
    for s in range(0, n, batch):
        image = inputs["image"][s:s + batch].to(device).float()
        pp = inputs["poke_pos"][s:s + batch].to(device).float()
        pf = inputs["poke_flow"][s:s + batch].to(device).float()
        qp = inputs["query_pos"][s:s + batch].to(device).float()
        lg_u, mu_u, L_u = gmm_params(model, image, pp[:, :0], pf[:, :0], qp)
        if drop_pokes or k == 0:
            lg_c, mu_c, L_c = lg_u, mu_u, L_u
        else:
            lg_c, mu_c, L_c = gmm_params(model, image, pp, pf, qp)
        kl = matched_bound_kl(lg_c, mu_c, L_c, lg_u, mu_u, L_u)
        if taus is None or k == 0 or drop_pokes:
            seg = torch.zeros_like(kl)
        else:
            tau = taus[min(taus, key=lambda t: abs(int(t) - k))]
            seg = torch.sigmoid(4.0 * (torch.log(kl.clamp_min(1e-8)) - torch.log(torch.tensor(float(tau), dtype=kl.dtype, device=kl.device))))
        # Flow cannot exceed one image width: clip the parameters of (negligible-weight)
        # components that drifted outside that range so they do not distort the mixture.
        mu_out = mu_c.clamp(-1.0, 1.0)
        out["flow"].append(mixture_mean(lg_c, mu_out).clamp(-1.0, 1.0).float().cpu())
        out["mix_logits"].append(torch.log_softmax(lg_c, -1).float().cpu())
        out["means"].append(mu_out.float().cpu())
        out["scale_tril"].append(L_c.clamp(-1.0, 1.0).float().cpu())
        out["seg_prob"].append(seg.float().cpu())
        out["kl"].append(kl.float().cpu())
    return {key: torch.cat(v, 0) for key, v in out.items()}
