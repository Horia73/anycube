"""Train the move policy without changing the search scale on wins or fresh walks."""

from copy import deepcopy

import torch
from torch.nn import functional as F


def frozen(net):
    # Gradients through the adapted copy still flow, but small batches of
    # winner states must not overwrite running normalization statistics.
    net.eval()
    return deepcopy(net).requires_grad_(False)


def anchored(reference, live, value, logits, real):
    """Match the old score scale and promote observed actions on real paths.

    Labels for remaining phase cost are upper bounds. In this treatment the
    value prediction stays near the previous network on both distributions.
    With the original logits as a soft target, training on fresh walks limits
    policy drift without assuming every inverse walk is the shortest path.
    """
    with torch.no_grad():
        prior, policy = reference(*live[:2])
        targets = policy.log_softmax(1)
    logp = logits.log_softmax(1)
    kl = (targets.exp() * (targets - logp)).sum(1).mean()
    dist = F.smooth_l1_loss(value, prior)
    observed = -logp[:real].gather(1, live[2][:real, None]).flatten()
    weights = live[4][:real]
    return (weights * observed).sum() / weights.sum() + 2.0 * kl + 0.75 * dist
