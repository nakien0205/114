"""Flicker 1 in the VMS demo: weights, formula and head wiring, on made-up numbers (no detector run, no video)."""
import hashlib
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from fire_warning import learned_gate as lg  # noqa: E402
from fire_warning import vms_demo as vd  # noqa: E402

STRIDES, SHAPES = [4, 8, 16, 32], [(160, 160), (80, 80), (40, 40), (20, 20)]
N = sum(h * w for h, w in SHAPES)


class Head(torch.nn.Module):
    """Stands in for Detect: returns fixed scores (fire, smoke)."""
    stride = torch.tensor([4., 8., 16., 32.])

    def __init__(self, scores):
        super().__init__(); self.scores, self.p = scores, torch.nn.Parameter(torch.zeros(1))

    def forward_head(self, x, box_head=None, cls_head=None):
        return dict(scores=self.scores, boxes='unchanged')


def state(seed):
    return torch.load(vd.FLICKER1[seed][0], map_location='cpu', weights_only=True)


@pytest.mark.parametrize('seed', ['42', '2026'])
def test_weights_match_the_tested_files(seed):
    path, sha = vd.FLICKER1[seed]
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    assert state(seed)['checkpoint_sha256'] == vd.CHECKPOINTS[seed][1]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
def test_head_shifts_fire_only_and_by_the_tested_formula(dtype):
    torch.manual_seed(0)
    scores, fm = torch.randn(1, 2, N).to(dtype) * 3 - 4, torch.rand(1, 1, 640, 640) * 30
    head = Head(scores); model = types.SimpleNamespace(model=[head], parameters=head.parameters)
    assert lg.attach_learned(model, state('42')['state_dict']) is head
    x = [torch.zeros(1, 1, h, w) for h, w in SHAPES]
    with torch.no_grad():
        assert head.forward_head(x)['scores'] is scores  # no flicker map: unchanged
        head.flicker = fm
        out = head.forward_head(x)
        gate = lg.MLPShift(); gate.load_state_dict(state('42')['state_dict'])
        z = scores[:, 0].float(); pm, pa, lv = lg.pyramid(fm, STRIDES, SHAPES)
        want = z + (gate(z, pm, pa, lg.frame_g(fm), lv) + 0.4)
    assert out['boxes'] == 'unchanged' and torch.equal(out['scores'][:, 1], scores[:, 1])
    assert out['scores'].dtype == dtype and torch.equal(out['scores'][:, 0], want.to(dtype))
    assert (want - z).abs().max() > 0.5  # the gate does something


def test_copied_module_equals_the_research_module():
    src = Path(__file__).resolve().parents[2] / 'research/learned-flicker-20261127/lfg.py'
    if not src.exists():
        pytest.skip('research folder not in this checkout')
    import inspect
    text = src.read_text(encoding='utf-8')
    for f in (lg.pyramid, lg.frame_g, lg.features, lg.MLPShift):
        assert inspect.getsource(f) in text
