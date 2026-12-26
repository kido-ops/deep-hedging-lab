"""Exploratory replay, separate from the two original tests. Run from repository root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dhlab.diagnostics import Capped
from dhlab.limits import CURRENCIES, KEYS, Panel, score
from dhlab.realdata import windows
from dhlab.walkforward import MAIN_COST, VOL_WIDE, fold_of, h10, load, score_pl, parse_h10


def intervals(x, block, draws=2000):
    """x[date, policy seed] = mean exponential loss across a balanced panel."""
    n = len(x)
    rng = np.random.default_rng(91)
    starts = rng.integers(0, n-block+1, (draws, -(-n//block)))
    ends = starts + block
    ends[:, -1] -= ends.shape[1]*block - n
    sums = np.vstack([np.zeros(x.shape[1]), x.cumsum(0)])
    means = (sums[ends] - sums[starts]).sum(1)/n
    errors = np.log(means)
    limited = errors[:, 4:7].mean(1)
    return [np.quantile(v-limited, [.025, .975]).tolist()
            for v in (errors[:, 1:4].mean(1), errors[:, 0])]


def summary(x):
    r = np.log(x.mean(0))
    return dict(classical=r[0], hist=r[1:4].mean(), limit=r[4:7].mean(), cap_only=r[7:].mean())


@torch.no_grad()
def run(folder):
    torch.set_num_threads(2)
    ref = json.loads(Path('results/limits.json').read_text())['pooled'][1]
    choice = json.loads(Path('results/walkforward.json').read_text())['choice'][str(MAIN_COST)]
    raw, dates, hashes, events = {}, {}, {}, {}
    for m in CURRENCIES:
        d, prices = parse_h10((folder/f'{m}.html').read_text('latin1')) if folder else h10(m)
        n = d.index(ref['last']) + 31
        d, prices = d[:n], prices[:n]
        hashes[m] = hashlib.sha256(json.dumps([d, prices.tolist()]).encode()).hexdigest()
        s, q, st = windows(d, prices)
        q = q.clamp(*VOL_WIDE)
        if len(set(st)) != len(st) or (dates and st != dates['eu']):
            raise ValueError('Expected aligned dates. Do not impute missing prices.')
        dates[m] = st
        pl, _ = score((s, q, st), choice, MAIN_COST)
        for i in range(3):
            v = torch.zeros_like(pl['classical'])
            for f in sorted(set(map(fold_of, st))):
                mask = torch.tensor([fold_of(t) == f for t in st])
                v[mask] = score_pl(Capped(load('hist', i, f)), s[mask], q[mask], MAIN_COST)[0].double()
            pl[f'cap{i}'] = v
        raw[m] = pl
        for day in ('2015-01-15', '2016-06-24'):
            j = st.index(day)
            events[day] = np.arange(j-30, j)
    panel = Panel(raw, dates, 2000)
    out = dict(exploratory=True, dates=len(st), hashes=hashes, replay={})
    for other in ('hist', 'classical'):
        t = panel.diff(KEYS['limit'], KEYS[other])
        if not np.allclose(t['d'], ref['tests']['limit_vs_'+other]['d'], atol=.0001):
            raise ValueError(f'Replay mismatch {other}: {t}')
        out['replay'][other] = t
    keys = ['classical', *KEYS['hist'], *KEYS['limit'], 'cap0', 'cap1', 'cap2']
    p = np.stack([np.stack([raw[m][k].numpy() for k in keys], 1) for m in raw])
    x = np.exp(-p).mean(0)
    out['risk'] = summary(x)
    # Same date draws as the original panel. ES uses ceil(5% N), as in pfhedge.
    count = int(np.ceil(.05*p.shape[0]*p.shape[1]))
    def es(idx):
        z = p[:, idx, :7].transpose(2, 0, 1).copy().reshape(7, -1)
        z.partition(count-1, axis=1)
        return -z[:, :count].mean(1)
    original = es(np.arange(len(st)))
    sampled = np.stack([es(i) for i in panel.idx.numpy()])
    out['es95_saving_vs_classical'] = [original[0]-original[4:].mean(),
        *np.quantile(sampled[:, 0]-sampled[:, 4:].mean(1), [.025,.975])]
    out['retrain_saving_vs_cap_only'] = Panel(raw, dates, 2000).diff(
        ['cap0','cap1','cap2'], KEYS['limit'])['d']
    out['blocks_T1_T2_saving'] = {b: intervals(x, b) for b in (30, 60, 125, 250, 500)}
    out['drop_all_windows_exposed'] = {day: summary(np.delete(x, idx, 0)) for day, idx in events.items()}
    out['drop_both'] = summary(np.delete(x, np.concatenate(list(events.values())), 0))
    out['nonoverlap_by_start_offset'] = [summary(x[i::30]) for i in range(30)]
    out['seed_saving_vs_classical'] = (np.log(x[:,0].mean()) - np.log(x[:,4:7].mean(0))).tolist()
    out['classical_weight_exposed'] = {day: x[idx,0].sum()/x[:,0].sum() for day,idx in events.items()}
    Path('results/fx_audit.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, help='Optional local H.10 pages named eu.html, ja.html, etc.')
    run(parser.parse_args().folder)
