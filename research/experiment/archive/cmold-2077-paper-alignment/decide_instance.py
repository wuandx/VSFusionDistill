"""Apply the round-2 decision table to the seed-0 D/E readings.

python decide_instance.py <run dir> <out json>
Writes the decision plus the numbers it was made from.  The table is the one in
experiment/plans/cmold-instance-aligned-kd-2077-round2.md, section 2.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
THRESHOLD = 1.0
BASELINE = dict(a=24.24, c=28.29)  # five-seed means on Val725, see the round-2 plan
PLAN = 'experiment/plans/cmold-instance-aligned-kd-2077-round2.md'


def reading(name):
    done = json.loads((ROOT / name / 'complete.json').read_text())
    found = sorted((ROOT / name).glob('attempt-*/val/metrics.json'))
    assert len(found) == 1, name
    pooled = json.loads(found[0].read_text())['pooled']
    cov = ROOT / name / 'coverage.json'
    return dict(mAP=100 * pooled['mAP'], AP50=100 * pooled['AP50'], AP75=100 * pooled['AP75'],
                coverage75=json.loads(cov.read_text())['images_with_candidate'] if cov.exists() else None,
                epochs=done['epochs'], updates=done['updates'], raw_sha256=done['raw_sha256'])


def main():
    arms = {a: reading(f'{a}-0') for a in 'acde'}
    a, d, e = BASELINE['a'], arms['d'], arms['e']
    gap = d['mAP'] - e['mAP']
    complete = all(r['epochs'] == 200 and r['updates'] == 52000 for r in (d, e))
    above = d['mAP'] > a
    if not complete:
        rule, launch, reason = 5, [], 'complete.json is incomplete (epochs/updates); stop and wait'
    elif not above:
        rule, launch, reason = 1, [], 'D is not above the five-seed mean of A; stop as in round 1'
    elif abs(gap) < THRESHOLD and e['mAP'] > a:
        rule, launch, reason = 2, ['d-1', 'e-1', 'd-2', 'e-2'], 'both above A and |D-E| < 1.0: signal of gains from selecting positions'
    elif gap >= THRESHOLD:
        rule, launch, reason = 3, ['d-1', 'e-1', 'd-2', 'e-2'], 'D above A and D-E >= 1.0: signal of extra value of true pairing'
    else:
        rule, launch, reason = 4, ['d-1', 'e-1', 'd-2', 'e-2'], 'D above A, E not above A or E above D: more seeds needed'
    out = dict(plan=PLAN, threshold_points=THRESHOLD, baseline=BASELINE, seed=0, readings=arms,
               d_minus_e=round(gap, 2), rule=rule, reason=reason, launch=launch)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(dict(rule=rule, reason=reason, launch=launch, d_minus_e=round(gap, 2),
                          d_mAP=round(d['mAP'], 2), e_mAP=round(e['mAP'], 2), a_mean_mAP=a)))


if __name__ == '__main__':
    main()
