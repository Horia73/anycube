"""Ablations for multi-layer reduction, evaluated from blind root states."""

import numpy as np
from five_bench import digest
from n_contacts import Contact
from n_generic import Generic
from n_geometry import Geometry
from n_joint import Together

PALETTES = {"observe", "expand", "factor"}
OPTIONS = {"axes", "delay", "joint", "contacts", "bands", "pool"} | PALETTES


def configure(folder, g, options, config, front):
    if not options:
        return
    chosen = options.split(",")
    if len(set(chosen)) != len(chosen) or set(chosen) - OPTIONS:
        raise ValueError(f"unknown or duplicate options {options}")
    config["variant"] = options
    n = g.n
    mode = PALETTES.intersection(chosen)
    if mode and (n != 6 or len(mode) != 1 or "axes" not in chosen):
        raise ValueError("choose a single palette probe with axes on size 6")
    use_joint = "joint" in chosen and n % 2 == 0
    use_contacts = "contacts" in chosen and n >= 7
    use_bands = "bands" in chosen and n >= 9
    for use, name in (
        (use_joint, "joint6.npz"),
        (use_contacts, "contacts7.npz"),
        (use_bands, "contacts9.npz"),
    ):
        if use:
            config["models"][name] = digest(folder / name)
    if front is None:
        return
    front.free_axes = "axes" in chosen
    if mode:
        from n_palette import Palette

        front.palette = Palette(g, front.idx.device, mode.pop())
    if isinstance(front, Generic):
        front.delay_sign = "delay" in chosen
        front.joint = use_joint
        front.pool = 2048 if "pool" in chosen else 512
        engines = front.engines
    else:
        engines = {n: front}

    def load_model(size, cls, file, key):
        dev = engines[size].idx.device
        with np.load(folder / file, allow_pickle=False) as archive:
            model = cls.load(Geometry(size), key, archive).to(dev)
        return model.bfloat16() if dev == "cuda" else model

    if use_joint:
        six = engines[6]
        six.models["t"] = load_model(6, Together, "joint6.npz", "t")
        six.actions = {**six.actions, "t": six.actions["q"]}
        six.allowed["t"] = six.allowed["q"]
        six.keys = "laubt"
    if use_contacts:
        engines[7].models["q"] = load_model(7, Contact, "contacts7.npz", "7")
    if use_bands:
        engines[9].models["9"] = load_model(9, Contact, "contacts9.npz", "9")
