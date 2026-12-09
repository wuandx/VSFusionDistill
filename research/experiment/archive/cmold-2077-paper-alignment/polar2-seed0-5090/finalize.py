"""Independently score one finished polar2 arm and validate the paired result."""
import json
from pathlib import Path
import sys

from common import ROOT, read, save, sha
from score import compute

METRICS = ('mAP','AP50','AP75')


def epochs(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def accept(name):
    assert name in ('a-0','c-0')
    inputs = read(ROOT / 'inputs.json')
    meta = read(ROOT / name / 'complete.json')
    fixed = read(ROOT / 'fixed-batch.json')
    assert meta['seed'] == 0 and meta['epochs'] == 200 and meta['updates'] == 52000
    assert meta['inputs_sha256'] == sha(ROOT / 'inputs.json')
    assert '5090 D v2' in meta['device'] and meta['initial']['optimizer_states'] == 0
    assert fixed['student_sha256'] == inputs['student_sha256'] == meta['initial']['source_sha256']
    assert fixed['teacher_sha256'] == inputs['teacher_sha256']
    folder = Path(meta['weights']).parent
    assert sha(Path(meta['weights'])) == meta['raw_sha256']
    assert sha(folder/'orders.jsonl') == meta['order_sha256']
    assert sha(folder/'config.py') == meta['config_sha256']
    assert epochs(folder/'orders.jsonl') == epochs(ROOT/'inputs/raw-seed0-orders.jsonl')
    gt = ROOT/'source/sonar-data/sonar-val-coco.json'
    assert sha(gt) == inputs['val_sha256']
    result = compute(gt,folder/'val')
    assert result['predictions_sha256'] == meta['predictions_sha256']
    assert max(abs(v-meta['scores'][k]) for k,v in result['scores'].items()) < 1e-9
    assert result['scores']['APsmall'] == result['scores']['APmedium'] == -1
    if name == 'c-0':
        assert meta['teacher_sha256'] == inputs['teacher_sha256']
        kd = epochs(folder/'kd.jsonl')
        assert [(v['epoch'],v['visits']) for v in kd] == [(i,2077) for i in range(1,201)]
        result['pairs'] = sum(r['pairs'] for r in kd)
        assert result['pairs'] > 0
    else:
        assert meta['teacher_sha256'] is None
    result.update(initial=meta['initial'],order=meta['order_sha256'],raw_sha256=meta['raw_sha256'])
    save(ROOT/name/'accepted.json',result)
    print(name, {k:result['scores'][k] for k in METRICS}, flush=True)
    if name == 'c-0':
        a = read(ROOT/'a-0/accepted.json')
        assert a['initial'] == result['initial'] and a['order'] == result['order']
        delta = {k:100*(result['scores'][k]-a['scores'][k]) for k in METRICS}
        save(ROOT/'results.json',dict(seed=0,representation='polar2',endpoints={'a-0':a,'c-0':result},delta_pp=delta))
        print('Accepted polar2 C−A, percentage points:',delta,flush=True)


if __name__ == '__main__':
    accept(sys.argv[1])
