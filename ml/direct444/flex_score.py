"""Use the full-cube score before staging and when prioritizing exact outer lookups."""

import numpy as np
import torch
from cube import ANCHOR, SOLVED
from finish import CORNERS, WINGS

SITES = np.r_[CORNERS.ravel(), WINGS[:12].ravel()]


class FlexScore:
    def __init__(self, cube, model, device="cuda"):
        self.device = device
        self.model = model
        # Expand one representative of each paired edge and the six home centres.
        indices = np.empty(96, int)
        indices[SITES] = np.arange(48)
        indices[WINGS[12:, ::-1]] = indices[WINGS[:12]]
        sites = np.arange(96).reshape(6, 16)[:, [5, 6, 9, 10]]
        indices[sites] = 48 + np.arange(6)[:, None]
        self.indices = torch.tensor(indices, device=device)
        self.colors = torch.arange(6, device=device, dtype=torch.uint8)
        self.frames = torch.tensor(cube.frames, device=device, dtype=torch.long)
        self.anchor = self.frames[:, ANCHOR]
        self.pattern = torch.tensor(SOLVED[ANCHOR], device=device)
        self.face = torch.tensor(np.argsort(cube.colors, axis=1), device=device)

    def normalize(self, states):
        fits = (states[:, self.anchor] == self.pattern).all(dim=2)
        frame = fits.int().argmax(1)
        return states.gather(1, self.frames[frame]), frame

    def expand(self, rows):
        held = torch.cat((rows, self.colors.expand(len(rows), -1)), dim=1)
        return held[:, self.indices]

    @torch.inference_mode()
    def priorities(self, state):
        """Map the 27 anchored logits back to physical stage partitions."""
        x, frame = self.normalize(torch.as_tensor(state[None], device=self.device))
        _, policy = self.model(x)
        faces = self.face[frame[0]]
        lookup = torch.cat((faces, 6 + faces[:3] % 3))
        return (
            policy[0].reshape(9, 3)[lookup].flatten().argsort(descending=True).tolist()
        )

    @torch.inference_mode()
    def reduced(self, rows):
        """Score every row in the same frame used to generate training walks."""
        x, _ = self.normalize(self.expand(rows))
        value, logits = self.model(x)
        # A confident first turn is a tie-breaker at comparable predicted depths.
        return value - 0.3 * logits[:, :18].softmax(1).amax(1)
