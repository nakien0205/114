"""Copied unchanged on 30 Nov 2026 from research/flicker-check-20261126/flicker_gate.py (the evaluated gate) for the VMS demo.

Flicker-pyramid contextual attention for the YOLO26 Detect head (in-network version of the check-2 gate).

Module (training-free in this version; a and T can become learnable parameters later):
  1. Input: a causal flicker map F (B x 1 x 640 x 640), letterboxed exactly like the image (zeros in the padding).
  2. Flicker pyramid: for each detection level with stride s (4, 8, 16, 32 for YOLO26n-P2),
        P_s = maxpool_3x3,stride1( maxpool_s,stride_s(F) ),
     i.e. the strongest flicker within the cell and its 8 neighbours, on the same grid as that level's features.
  3. Attention on the fire-class logits of each level, before the end-to-end head's top-k selection:
        logit_fire += a_s * (2 * clamp(P_s / T, 0, 1) - 1).
     Smoke logits and all box outputs are unchanged. With a = 0 the model is exactly the baseline.

Both heads (one-to-many and one-to-one) are gated, so the same code serves training; at inference only one-to-one
is used. The flicker map is handed to the head through `head.flicker` before each forward pass.
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlickerPyramidGate(nn.Module):
    def __init__(self, strides, a=1.0, T=14.424, fire_class=0, learnable=False):
        super().__init__()
        self.strides = [int(s) for s in strides]
        init = torch.full((len(self.strides),), float(a))
        if learnable:
            self.a = nn.Parameter(init)
        else:
            self.register_buffer('a', init)
        self.register_buffer('T', torch.tensor(float(T)))
        self.fire_class = fire_class

    def pyramid(self, fmap, shapes):
        out = []
        for s, (h, w) in zip(self.strides, shapes):
            p = F.max_pool2d(fmap, s, s)
            p = F.max_pool2d(p, 3, 1, 1)
            assert p.shape[-2:] == (h, w), (p.shape, h, w, s)
            out.append(p)
        return out

    def shift(self, fmap, shapes):
        """Additive fire-logit shift, flattened like Detect's score tensor: B x 1 x sum(h*w)."""
        parts = [(self.a[i] * (2 * (p / self.T).clamp(0, 1) - 1)).flatten(2) for i, p in enumerate(self.pyramid(fmap, shapes))]
        return torch.cat(parts, -1)


def attach(model, a=1.0, T=14.424, learnable=False):
    """Insert the gate into an Ultralytics DetectionModel's Detect head (in place). Returns the head."""
    head = model.model[-1]
    head.flicker_gate = FlickerPyramidGate(head.stride.tolist(), a, T, learnable=learnable).to(next(model.parameters()).device)
    head.flicker = None
    orig = type(head).forward_head

    def forward_head(self, x, box_head=None, cls_head=None):
        out = orig(self, x, box_head, cls_head)
        if out and self.flicker is not None:
            sh = self.flicker_gate.shift(self.flicker.to(out['scores'].dtype), [xi.shape[-2:] for xi in x])
            fc = self.flicker_gate.fire_class
            out['scores'] = torch.cat([out['scores'][:, :fc], out['scores'][:, fc:fc + 1] + sh, out['scores'][:, fc + 1:]], 1)
        return out

    head.forward_head = types.MethodType(forward_head, head)
    return head
