"""Compare the A/C/D/E arms of the instance-aligned protocol on Val725.

Reads ``<arm>-<seed>/complete.json`` and ``<arm>-<seed>/attempt-01/val/metrics.json``
in the run directory, then applies the decision table of
``experiment/plans/cmold-instance-aligned-kd-2077.md``.  Nothing is recomputed
from predictions here; the mechanism readout (same-class IoU>=.75 coverage) is
computed by ``coverage.py`` and joined on the arm name.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/ty/workspace/data/cmold-2077-paper-alignment')
ARMS = ('a', 'c', 'd', 'e')
METRICS = ('mAP', 'AP50', 'AP75')


def load(name):
    path = ROOT / name / 'complete.json'
    if not path.exists():
        return None
    done = json.loads(path.read_text())
    found = sorted((ROOT / name).glob('attempt-*/val/metrics.json'))
    assert len(found) == 1, (name, [str(f) for f in found])
    metrics = json.loads(found[0].read_text())
    return dict(complete=done, pooled=metrics['pooled'], per_recording=metrics['per_recording'])


def coverage(name):
    path = ROOT / name / 'coverage.json'
    return json.loads(path.read_text()) if path.exists() else None


def row(name, arm, seed):
    run = load(name)
    if run is None:
        return None
    pooled = run['pooled']
    out = dict(name=name, arm=arm, seed=seed, **{m: 100 * pooled[m] for m in METRICS})
    cov = coverage(name)
    if cov:
        out.update(images_with_candidate=cov['images_with_candidate'], images=cov['images'])
    return out


def main():
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = {arm: row(f'{arm}-{seed}', arm, seed) for arm in ARMS}
    found = {a: r for a, r in rows.items() if r}
    print(f'seed {seed}')
    for arm in ARMS:
        r = rows[arm]
        if r is None:
            print(f'  {arm.upper():<2} missing')
            continue
        extra = f"  covered {r['images_with_candidate']}/{r['images']}" if 'images_with_candidate' in r else ''
        print(f"  {arm.upper():<2} mAP {r['mAP']:6.2f}  AP50 {r['AP50']:6.2f}  AP75 {r['AP75']:6.2f}{extra}")
    if not {'a', 'd'} <= set(found):
        print('  verdict: waiting for A and D')
        return
    a, d = found['a'], found['d']
    c, e = found.get('c'), found.get('e')
    lines = []
    if c and d['mAP'] > a['mAP'] and d['mAP'] > c['mAP']:
        lines.append('D above A and C -> add seeds 1-2')
    elif c and d['mAP'] > a['mAP']:
        lines.append('D above A but not above C -> D does not beat the published recipe')
    else:
        lines.append('D not above A -> stop and replay (protocol stop rule)')
    if e:
        gap = d['mAP'] - e['mAP']
        if e['mAP'] > a['mAP'] and abs(gap) < 1.0:
            lines.append(f'|D-E| = {abs(gap):.2f} < 1.0 with both above A -> write "selecting KD positions with annotated boxes" as the main line')
        elif gap >= 1.0 and d['mAP'] > a['mAP']:
            lines.append(f'D-E = {gap:.2f} >= 1.0 -> true pairing vs same-class re-pairing differs; see the label-conflict caveat before calling it complementarity')
        elif gap <= -1.0:
            lines.append(f'E above D by {-gap:.2f} -> same-class re-pairing is at least as good; check the 85 label-conflict images')
        else:
            lines.append(f'|D-E| = {abs(gap):.2f} < 1.0 but a condition on A fails')
    print('  verdict: ' + '; '.join(lines))
    if len(found) > 1:
        recordings = sorted(next(iter(found.values())) and load(f"{next(iter(found))}-{seed}")['per_recording'])
        print('  per-recording mAP')
        for rec in recordings:
            cells = []
            for arm in ARMS:
                if arm in found:
                    cells.append(f"{100 * load(f'{arm}-{seed}')['per_recording'][rec]['metrics']['mAP']:6.2f}")
                else:
                    cells.append('   -  ')
            print(f"    {rec}  " + '  '.join(cells) + '   (A C D E)')
    if 'd' in found and 'e' in found:
        d2, e2 = load(f'd-{seed}'), load(f'e-{seed}')
        deltas = {rec: 100 * (d2['per_recording'][rec]['metrics']['mAP'] - e2['per_recording'][rec]['metrics']['mAP']) for rec in d2['per_recording']}
        sign = sum(v > 0 for v in deltas.values())
        print(f'  D-E per recording: D higher on {sign}/{len(deltas)} recordings; ' + ', '.join(f'{k[-6:]} {v:+.1f}' for k, v in deltas.items()))


if __name__ == '__main__':
    main()
