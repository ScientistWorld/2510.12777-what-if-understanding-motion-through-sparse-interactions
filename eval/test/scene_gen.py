"""Procedural articulated scenes for sparse-poke motion prediction.

Each scene is a 64x64 RGB image of one or two articulated objects on a
cluttered, textured background. An object is a static body carrying one or two
movable parts:

* revolute part: an arm that rotates in the image plane about a pivot pin
  (light disc drawn on top of the joint);
* prismatic part: a slider that translates along a rail (dark line drawn on the
  body under the slider, visible beyond its ends).

A movable part may carry a small child piece at its far end. A rigid child
moves with its parent. A loose child (marked by a coloured dot) follows its
parent with a probability encoded by the dot colour (yellow: 0.75, cyan: 0.25)
and otherwise stays where it is. This is the stochastic part of the future.

Exactly one movable part per scene is *driven*. The future motion of every
visible pixel is piecewise rigid: the driven part and its rigid child move with
the joint transform, a loose child follows or not, and everything else
(bodies, rails, pins, other parts, distractors, background) is static.
Colours, textures, sizes, orientations, layouts and clutter are random, and
distractor dots share the marker colours.

Coordinates are normalised to [0, 1]^2 with x to the right and y down. Flow is
in the same units, so one pixel of the 64x64 image is 1/64. Every position used
by the benchmark (pokes, queries) is a pixel centre ((col + 0.5) / 64,
(row + 0.5) / 64), and the flow there is the flow of the visible surface.

Public entry points:
  make_scene(entropy)                   -> dense scene (image, flow, masks)
  make_instance(entropy, n_pokes)       -> benchmark instance (inputs + answers)
  query_pixel_index(), pixel_positions()
``entropy`` is anything numpy.random.default_rng accepts (an int or a list of
ints). The same entropy always yields the same scene.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

IMAGE_SIZE = 64
QUERY_GRID = 32  # 32 x 32 query points, every second pixel

PIN_COLOR = np.array([0.92, 0.92, 0.86])
RAIL_COLOR = np.array([-0.93, -0.93, -0.90])
LOOSE_COLORS = {0.75: np.array([0.95, 0.82, -0.75]), 0.25: np.array([-0.75, 0.85, 0.95])}
MARKER_LIKE = [PIN_COLOR, LOOSE_COLORS[0.75], LOOSE_COLORS[0.25], RAIL_COLOR]


@dataclass(frozen=True)
class SceneConfig:
    image_size: int = IMAGE_SIZE
    noise_std: float = 0.03
    min_poke_flow: float = 0.015  # a poke must move by about one pixel
    min_driven_pixels: int = 16  # visible driven-part pixels with at least min_poke_flow
    min_moving_queries: int = 4  # moving points on the 32x32 query grid


DEFAULT = SceneConfig()


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def pixel_positions(n: int = IMAGE_SIZE) -> np.ndarray:
    """[n*n, 2] (x, y) positions of pixel centres in row-major order."""
    c = (np.arange(n) + 0.5) / n
    ys, xs = np.meshgrid(c, c, indexing="ij")
    return np.stack([xs.ravel(), ys.ravel()], axis=-1)


def query_pixel_index(n: int = IMAGE_SIZE, grid: int = QUERY_GRID) -> np.ndarray:
    """Flat pixel indices of the fixed query grid (every second pixel)."""
    step = n // grid
    idx = step * np.arange(grid) + step // 2
    rows, cols = np.meshgrid(idx, idx, indexing="ij")
    return (rows * n + cols).ravel()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _rot(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _local(prim: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ca, sa = math.cos(prim["ang"]), math.sin(prim["ang"])
    dx, dy = x - prim["cx"], y - prim["cy"]
    return ca * dx + sa * dy, -sa * dx + ca * dy


def _inside(prim: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if prim["shape"] == "rect":
        return (np.abs(u) <= prim["hw"]) & (np.abs(v) <= prim["hh"])
    return (u / prim["hw"]) ** 2 + (v / prim["hh"]) ** 2 <= 1.0  # ellipse / disc


# ---------------------------------------------------------------------------
# appearance
# ---------------------------------------------------------------------------


def _texture(rng: np.random.Generator, flat_prob: float = 0.3) -> dict:
    r = rng.random()
    if r < flat_prob:
        kind = 0
    else:
        kind = int(rng.integers(1, 4))  # 1 stripes, 2 checker, 3 linear gradient
    return {
        "kind": kind,
        "freq": float(rng.uniform(6.0, 16.0)),
        "ang": float(rng.uniform(0.0, math.pi)),
        "ph": float(rng.uniform(0.0, 2 * math.pi)),
        "ph2": float(rng.uniform(0.0, 2 * math.pi)),
        "amp": float(rng.uniform(0.10, 0.35)),
        "cvec": _unit(rng.normal(size=3)),
    }


def _color(rng: np.random.Generator, avoid: list[np.ndarray] | None = None, min_dist: float = 0.55) -> np.ndarray:
    c = rng.uniform(-0.85, 0.85, size=3)
    for _ in range(8):
        if not avoid or min(np.abs(c - a).sum() for a in avoid) >= min_dist:
            break
        c = rng.uniform(-0.85, 0.85, size=3)
    return c


def _shade(prim: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    tex = prim["tex"]
    k = tex["kind"]
    if k == 0:
        t = np.zeros_like(u)
    elif k == 1:
        t = np.sign(np.sin(2 * math.pi * tex["freq"] * (math.cos(tex["ang"]) * u + math.sin(tex["ang"]) * v) + tex["ph"]))
    elif k == 2:
        t = np.sign(np.sin(2 * math.pi * tex["freq"] * u + tex["ph"]) * np.sin(2 * math.pi * tex["freq"] * v + tex["ph2"]))
    else:
        size = max(prim["hw"], prim["hh"])
        t = np.clip((math.cos(tex["ang"]) * u + math.sin(tex["ang"]) * v) / size, -1.0, 1.0)
    return prim["color"][:, None] + tex["amp"] * t[None, :] * tex["cvec"][:, None]


def _prim(shape, cx, cy, hw, hh, ang, color, tex, group=-1, role="static", part=-1) -> dict:
    return {
        "shape": shape, "cx": float(cx), "cy": float(cy), "hw": float(hw), "hh": float(hh),
        "ang": float(ang), "color": np.asarray(color, dtype=np.float64), "tex": tex,
        "group": int(group), "role": role, "part": int(part),
    }


FLAT = {"kind": 0, "freq": 1.0, "ang": 0.0, "ph": 0.0, "ph2": 0.0, "amp": 0.0, "cvec": np.zeros(3)}


def _background(rng: np.random.Generator) -> dict:
    return {
        "color": rng.uniform(-0.8, 0.6, size=3),
        "grad_ang": float(rng.uniform(0, 2 * math.pi)),
        "grad_amp": float(rng.uniform(0.0, 0.35)),
        "grad_cvec": _unit(rng.normal(size=3)),
        "noise": rng.uniform(-1.0, 1.0, size=(3, 5, 5)) * float(rng.uniform(0.05, 0.25)),
    }


def _render_background(bg: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    g = (x - 0.5) * math.cos(bg["grad_ang"]) + (y - 0.5) * math.sin(bg["grad_ang"])
    img = bg["color"][:, None] + bg["grad_amp"] * g[None, :] * bg["grad_cvec"][:, None]
    # bilinear upsampling of a 5x5 random grid
    gx, gy = np.clip(x * 4.0, 0, 4 - 1e-9), np.clip(y * 4.0, 0, 4 - 1e-9)
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - x0, gy - y0
    n = bg["noise"]
    val = (n[:, y0, x0] * (1 - fx) * (1 - fy) + n[:, y0, x0 + 1] * fx * (1 - fy)
           + n[:, y0 + 1, x0] * (1 - fx) * fy + n[:, y0 + 1, x0 + 1] * fx * fy)
    return img + val


# ---------------------------------------------------------------------------
# scene layout
# ---------------------------------------------------------------------------


def _make_object(rng: np.random.Generator, center: np.ndarray, layers: dict, parts: list) -> None:
    bx, by = center
    bw, bh = rng.uniform(0.11, 0.18), rng.uniform(0.08, 0.14)
    phi = rng.uniform(-math.pi, math.pi)
    body_color = _color(rng)
    layers["body"].append(_prim("rect", bx, by, bw, bh, phi, body_color, _texture(rng)))
    e1 = np.array([math.cos(phi), math.sin(phi)])
    e2 = np.array([-math.sin(phi), math.cos(phi)])
    sides = [(e1, bw, e2, bh), (-e1, bw, e2, bh), (e2, bh, e1, bw), (-e2, bh, e1, bw)]
    n_parts = 1 if rng.random() < 0.5 else 2
    for side in rng.choice(4, size=n_parts, replace=False):
        normal, d_n, tangent, d_t = sides[int(side)]
        attach = np.array([bx, by]) + d_n * normal + rng.uniform(-0.6, 0.6) * d_t * tangent
        j = len(parts)
        part_color = _color(rng, avoid=[body_color])
        if rng.random() < 0.5:
            # revolute arm rotating about a pivot just inside the body edge
            pivot = attach - 0.02 * normal
            direction = _rot(normal, rng.uniform(-0.9, 0.9))
            half_len, half_w = rng.uniform(0.08, 0.14), rng.uniform(0.03, 0.05)
            centre = pivot + (half_len - 0.025) * direction
            ang = math.atan2(direction[1], direction[0])
            layers["part"].append(_prim("rect", centre[0], centre[1], half_len, half_w, ang, part_color,
                                        _texture(rng), group=2 * j, role="part", part=j))
            layers["pin"].append(_prim("ellipse", pivot[0], pivot[1], 0.025, 0.025, 0.0, PIN_COLOR, FLAT))
            tip = pivot + (2 * half_len - 0.06) * direction
            info = {"kind": "revolute", "pivot": pivot, "dir": direction}
        else:
            # prismatic slider partly inserted in the body, sliding along a rail
            axis = _rot(normal, rng.uniform(-0.25, 0.25))
            half_len, half_w = rng.uniform(0.07, 0.11), rng.uniform(0.04, 0.07)
            centre = attach + 0.3 * half_len * axis
            ang = math.atan2(axis[1], axis[0])
            layers["rail"].append(_prim("rect", centre[0], centre[1], half_len + 0.07, 0.011, ang,
                                        RAIL_COLOR + rng.uniform(-0.04, 0.04, 3), FLAT))
            layers["part"].append(_prim("rect", centre[0], centre[1], half_len, half_w, ang, part_color,
                                        _texture(rng), group=2 * j, role="part", part=j))
            tip = centre + (half_len - 0.03) * axis
            info = {"kind": "prismatic", "axis": axis}
        info.update({"index": j, "loose": False, "p_follow": 1.0})
        if rng.random() < 0.55:
            ch_half = rng.uniform(0.035, 0.055, size=2)
            ch_ang = ang + rng.uniform(-0.6, 0.6)
            loose = rng.random() < 0.5
            ch_color = _color(rng, avoid=[part_color], min_dist=0.45)
            group = 2 * j + 1 if loose else 2 * j
            layers["child"].append(_prim("rect", tip[0], tip[1], ch_half[0], ch_half[1], ch_ang, ch_color,
                                         _texture(rng, flat_prob=0.5), group=group, role="child", part=j))
            if loose:
                p = 0.75 if rng.random() < 0.5 else 0.25
                layers["marker"].append(_prim("ellipse", tip[0], tip[1], 0.026, 0.026, 0.0,
                                              LOOSE_COLORS[p], FLAT, group=group, role="child", part=j))
                info.update({"loose": True, "p_follow": p})
            info["has_child"] = True
        else:
            info["has_child"] = False
        parts.append(info)


def _random_shape(rng: np.random.Generator, lo: float, hi: float, avoid=None) -> dict:
    return _prim("rect" if rng.random() < 0.5 else "ellipse", rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0),
                 rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(-math.pi, math.pi),
                 _color(rng, avoid=avoid), _texture(rng))


def _sample_motion(rng: np.random.Generator, part: dict) -> tuple[float, float, float, float, float]:
    """(theta, cx, cy, tx, ty) of the rigid transform x -> R(theta)(x - c) + c + t."""
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if part["kind"] == "revolute":
        theta = sign * rng.uniform(0.25, 0.7)
        return theta, part["pivot"][0], part["pivot"][1], 0.0, 0.0
    s = sign * rng.uniform(0.05, 0.14)
    return 0.0, 0.0, 0.0, s * part["axis"][0], s * part["axis"][1]


def _apply_flow(T, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    theta, cx, cy, tx, ty = T
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    return np.stack([(c - 1.0) * dx - s * dy + tx, s * dx + (c - 1.0) * dy + ty], axis=-1)


def _try_scene(rng: np.random.Generator, cfg: SceneConfig) -> dict | None:
    n = cfg.image_size
    pos = pixel_positions(n)
    X, Y = pos[:, 0], pos[:, 1]
    bg = _background(rng)

    layers = {k: [] for k in ("back", "decoy", "body", "rail", "part", "child", "marker", "pin", "front")}
    for _ in range(int(rng.integers(1, 4))):
        layers["back"].append(_random_shape(rng, 0.04, 0.16))
    for _ in range(int(rng.integers(0, 4))):
        col = MARKER_LIKE[int(rng.integers(len(MARKER_LIKE)))]
        r = rng.uniform(0.02, 0.03)
        layers["decoy"].append(_prim("ellipse", rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97), r, r, 0.0,
                                     col + rng.uniform(-0.05, 0.05, 3), FLAT))

    parts: list[dict] = []
    n_obj = 1 if rng.random() < 0.35 else 2
    centres = []
    for _ in range(n_obj):
        for _try in range(20):
            c = rng.uniform(0.25, 0.75, size=2)
            if all(np.linalg.norm(c - o) > 0.33 for o in centres):
                centres.append(c)
                break
    for c in centres:
        _make_object(rng, c, layers, parts)
    if rng.random() < 0.3:
        layers["front"].append(_random_shape(rng, 0.03, 0.08))

    prims = [p for k in ("back", "decoy", "body", "rail", "part", "child", "marker", "pin", "front") for p in layers[k]]

    # which part is driven, how it moves, and whether loose children follow
    driven = int(rng.integers(len(parts)))
    transforms = {}
    follows = {}
    for part in parts:
        if part["index"] == driven:
            T = _sample_motion(rng, part)
            transforms[2 * part["index"]] = T
            if part["loose"]:
                follows[part["index"]] = bool(rng.random() < part["p_follow"])
                if follows[part["index"]]:
                    transforms[2 * part["index"] + 1] = T

    # render: painter's order, the last primitive covering a pixel is visible
    img = _render_background(bg, X, Y)
    vis = np.full(X.shape[0], -1, dtype=np.int64)
    for i, p in enumerate(prims):
        u, v = _local(p, X, Y)
        m = _inside(p, u, v)
        if not m.any():
            continue
        img[:, m] = _shade(p, u[m], v[m])
        vis[m] = i
    img = img + rng.normal(0.0, cfg.noise_std, size=img.shape)
    img_u8 = np.round((np.clip(img, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)

    flow = np.zeros((X.shape[0], 2), dtype=np.float64)
    for i, p in enumerate(prims):
        T = transforms.get(p["group"]) if p["group"] >= 0 else None
        if T is None:
            continue
        m = vis == i
        if m.any():
            flow[m] = _apply_flow(T, X[m], Y[m])

    driven_prim = [i for i, p in enumerate(prims) if p["role"] == "part" and p["part"] == driven]
    driven_pix = np.isin(vis, driven_prim) & (np.linalg.norm(flow, axis=-1) >= cfg.min_poke_flow)
    if driven_pix.sum() < cfg.min_driven_pixels:
        return None
    moving = np.linalg.norm(flow, axis=-1) > 1e-9
    if moving[query_pixel_index(n)].sum() < cfg.min_moving_queries:
        return None

    image = img_u8.reshape(3, n, n)
    return {
        "image_u8": image,
        "image": (image.astype(np.float32) / 127.5 - 1.0),
        "flow": flow.reshape(n, n, 2).astype(np.float32),
        "moving": moving.reshape(n, n),
        "driven": driven_pix.reshape(n, n),
        "foreground": (vis >= 0).reshape(n, n),
        "info": {
            "n_objects": len(centres),
            "n_parts": len(parts),
            "driven_kind": parts[driven]["kind"],
            "driven_has_child": parts[driven]["has_child"],
            "driven_child_loose": parts[driven]["loose"],
            "child_follows": follows.get(driven),
        },
    }


def _scene_from_rng(rng: np.random.Generator, cfg: SceneConfig) -> dict:
    for _ in range(200):
        scene = _try_scene(rng, cfg)
        if scene is not None:
            return scene
    raise RuntimeError("could not generate a valid scene")


def make_scene(entropy, cfg: SceneConfig = DEFAULT) -> dict:
    """Dense scene: image [3,64,64] in [-1,1], flow [64,64,2], boolean masks [64,64].

    ``driven`` marks visible pixels of the driven part that move by at least
    ``min_poke_flow``; ``moving`` marks every pixel with non-zero flow;
    ``foreground`` marks every pixel not showing the background.
    """
    return _scene_from_rng(np.random.default_rng(entropy), cfg)


def make_instance(entropy, n_pokes: int, cfg: SceneConfig = DEFAULT) -> dict:
    """Benchmark instance: one poke on the driven part, the rest on random foreground pixels.

    Returns inputs (image, poke_pos, poke_flow, query_pos) and answers
    (query_flow, query_moving) as numpy arrays.
    """
    rng = np.random.default_rng(entropy)
    scene = _scene_from_rng(rng, cfg)
    n = cfg.image_size
    pos = pixel_positions(n)
    flow = scene["flow"].reshape(-1, 2)
    driven_idx = np.flatnonzero(scene["driven"].ravel())
    fg_idx = np.flatnonzero(scene["foreground"].ravel())
    poke_idx = [int(rng.choice(driven_idx))]
    if n_pokes > 1:
        poke_idx += [int(i) for i in rng.choice(fg_idx, size=n_pokes - 1, replace=True)]
    poke_idx = np.asarray(poke_idx, dtype=np.int64)
    q_idx = query_pixel_index(n)
    return {
        "image": scene["image"],
        "poke_pos": pos[poke_idx].astype(np.float32),
        "poke_flow": flow[poke_idx].astype(np.float32),
        "query_pos": pos[q_idx].astype(np.float32),
        "query_flow": flow[q_idx].astype(np.float32),
        "query_moving": scene["moving"].ravel()[q_idx],
        "info": scene["info"],
    }
