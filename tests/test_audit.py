from pathlib import Path
import json
import sys

import numpy as np
import torch

from dhlab.walkforward import parse_h10
from dhlab.metrics import holm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from jump_audit import band, delta
from fx_audit import intervals


def test_zero_jump_delta_and_zero_width():
    lm = torch.tensor([-.04, 0., .04])
    t = torch.tensor(.1)
    expected = torch.special.ndtr((lm+.02*t)/(.2*t.sqrt()))
    assert torch.allclose(delta(lm, t, .2, 0), expected)
    assert torch.allclose(band(expected[None], 0), expected[[0,1,2,2]][None])


def test_paired_blocks_constant_differences():
    x = np.tile(np.exp([2., 3., 3., 3., 1., 1., 1.]), (103, 1))
    assert np.allclose(intervals(x, 30, 50), [[2.,2.],[1.,1.]])


def test_html_dates_and_missing_quotes():
    d, x = parse_h10('<th>04-JAN-21</th> 1.10 05-JAN-21 ND 06-JAN-21 1.12')
    assert d == ['2021-01-04', '2021-01-06']
    assert x.tolist() == [1.10, 1.12]


def test_replay_matches_registered_results():
    a = json.loads((ROOT/'results/fx_audit.json').read_text())
    b = json.loads((ROOT/'results/limits.json').read_text())['pooled'][1]
    holm(list(a['replay'].values()))
    for group, t in a['replay'].items():
        orig = b['tests']['limit_vs_'+group]
        assert np.allclose(t['d'], orig['d'], atol=.0001)
        assert abs(t['p_holm']-orig['p_holm']) < .0001
        assert t['sig'] == orig['sig'] == 0
