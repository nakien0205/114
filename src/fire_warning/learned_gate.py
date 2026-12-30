"""LFG-v1 (`flicker1` in the code): the learned flicker gate, for the VMS demo.

It sits in the Detect head: the causal flicker map is pooled onto each detection level's grid, and a small network
(433 parameters) turns it and the detector's own fire logit into a shift of that logit, before the end-to-end top-k.
Boxes and smoke logits are unchanged. `pyramid`, `frame_g`, `features` and `MLPShift` are the evaluated module, unchanged.
OFFSET is the constant of the tested setting; it does not change the ranking of boxes within a frame.
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

S_MAX = 4.0
OFFSET = 0.4


def pyramid(fmap, strides, shapes):
    """fmap B x 1 x 640 x 640 -> (Pm, Pa, level) each B x N (flattened like Detect's scores)."""
    pm, pa, lv = [], [], []
    for k, (s, (h, w)) in enumerate(zip(strides, shapes)):
        m = F.max_pool2d(F.max_pool2d(fmap, s, s), 3, 1, 1)
        a = F.avg_pool2d(F.avg_pool2d(fmap, s, s), 3, 1, 1, count_include_pad=False)
        assert m.shape[-2:] == (h, w), (m.shape, h, w, s)
        pm.append(m.flatten(1)); pa.append(a.flatten(1)); lv.append(torch.full_like(m.flatten(1), k))
    return torch.cat(pm, 1), torch.cat(pa, 1), torch.cat(lv, 1)


def frame_g(fmap):
    """99th percentile of each frame's letterboxed flicker map, B."""
    return torch.quantile(fmap.flatten(1).float(), 0.99, dim=1)


def features(z, pm, pa, g, lv):
    """All B x N (g: B). Returns B x 8 x N."""
    g = g[:, None].expand_as(z)
    oh = F.one_hot(lv.long(), 4).permute(0, 2, 1).to(z.dtype)
    return torch.cat([(z / 4)[:, None], (torch.log1p(pm) / 3)[:, None], (torch.log1p(pa) / 3)[:, None],
                      (torch.log1p(g) / 3)[:, None], oh], 1)


class MLPShift(nn.Module):
    kind = 'mlp'

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(8, 16, 1), nn.SiLU(), nn.Conv1d(16, 16, 1), nn.SiLU(), nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, pm, pa, g, lv):
        return S_MAX * torch.tanh(self.net(features(z, pm, pa, g, lv))[:, 0])


def attach_learned(model, state_dict, offset=OFFSET):
    """Insert the learned gate into an Ultralytics DetectionModel's Detect head (in place). Returns the head.

    Set head.flicker (B x 1 x 640 x 640) before each forward pass; with head.flicker None the model is unchanged.
    The gate always runs in FP32, also when the detector runs in FP16."""
    head = model.model[-1]
    gate = MLPShift()
    gate.load_state_dict(state_dict)
    head.learned_gate = gate.to(next(model.parameters()).device).float().eval()
    head.flicker = None
    strides = [int(s) for s in head.stride.tolist()]
    orig = type(head).forward_head

    def forward_head(self, x, box_head=None, cls_head=None):
        out = orig(self, x, box_head, cls_head)
        if out and self.flicker is not None:
            fm, z = self.flicker.float(), out['scores'][:, 0].float()
            pm, pa, lv = pyramid(fm, strides, [xi.shape[-2:] for xi in x])
            z = z + (self.learned_gate(z, pm, pa, frame_g(fm), lv) + offset)
            out['scores'] = torch.cat([z[:, None].to(out['scores'].dtype), out['scores'][:, 1:]], 1)
        return out

    head.forward_head = types.MethodType(forward_head, head)
    return head
