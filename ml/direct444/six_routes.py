"""On 6x6, use an exact inner reduction and pass the remaining axis work to D."""

import numpy as np
import torch
from five_bench import digest
from five_flex import make_search
from n_model import ACTIONS, ALL
from n_palette import Palette
from n_relax import configure
from six_flex import OPEN_ALL, OPEN_TWO, Flexible

OPTIONS = {"flex-half": ACTIONS["q"], "flex-two": OPEN_TWO, "flex-all": OPEN_ALL}


def aligned_frames(axes, target, frames, colors):
    """Front.prepare already undid each spatial frame, so the pure axis varies."""
    basis = torch.arange(3, device=axes.device)
    pure = ((axes[:, :, None] == basis) == (target[:, None] == basis)).all(1)
    if not bool(pure.any(1).all()):
        raise ValueError("the projection has no staged centre axis")
    # Each source axis has exactly two maps to R/L, up to axis signs.
    options = torch.stack([frames[colors[frames, i] % 3 == 1] for i in range(3)])
    return options[pure.long().argmax(1)]


def configure_bridge(folder, g, mode, config, front, relay):
    if g.n != 6:
        raise ValueError("use six layers")
    if mode == "flex-reopen":
        configure(folder, g, "axes,joint,factor", config, front)
    elif mode in OPTIONS:
        config["models"]["flex6.npz"] = digest(folder / "flex6.npz")
        if front is not None:
            dev = front.idx.device
            front.free_axes = True
            front.palette = Palette(g, dev, "factor")
            with np.load(folder / "flex6.npz", allow_pickle=False) as archive:
                model = Flexible.load(g, "t", archive).to(dev)
            front.models["t"] = model.bfloat16() if dev == "cuda" else model
            front.keys = "laut"
            moves = OPTIONS[mode]
            front.actions = {**front.actions, "t": moves}
            face = ALL // 3
            valid = np.vstack(
                (
                    (face[:, None] % 3 != face % 3) | (face[:, None] < face),
                    np.ones(54, bool),
                )
            )
            front.allowed["t"] = torch.tensor(
                valid & np.isin(ALL, moves)[None], device=dev
            )
    else:
        raise ValueError(f"unknown bridge variant {mode}")
    config["variant"] = mode
    config["models"]["bridge-d.npz"] = digest(folder / "bridge-d.npz")
    if relay is not None:
        return make_search(
            folder, relay, "reopen" if mode == "flex-reopen" else "joint"
        )
    return None
