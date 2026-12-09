"""Freeze the E-arm camera permutation: same class, different recording, a bijection.

python make_permutation.py <seed>
Writes <run dir>/permutation-seed<seed>.json with the table and the rule checks.

Construction per class: deal the samples round-robin over the recordings of the class
(seed-shuffled order of recordings and of each recording's samples). In the resulting
sequence consecutive positions never share a recording, so mapping each position to the
next one is a bijection whose donor always lies in another recording.
"""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def round_robin(members, rng):
    groups = defaultdict(list)
    for row in members:
        groups[row['recording']].append(row['sample_id'])
    names = sorted(groups)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(groups[name])
    ordered = []
    while any(groups.values()):
        for name in names:
            if groups[name]:
                ordered.append(groups[name].pop(0))
    return ordered


def main():
    seed = int(sys.argv[1])
    root = Path(__file__).resolve().parent
    rows = json.loads((root/'data/sonar-train.json').read_text())
    assert len(rows) == 2077
    by_class = defaultdict(list)
    for row in rows:
        by_class[row['labels_sonar'][0]].append(row)
    table = {}
    for label, members in sorted(by_class.items()):
        ordered = round_robin(members, random.Random(f'instance-aligned-permutation:{seed}:{label}'))
        assert len(ordered) == len(members)
        for i, sample in enumerate(ordered):
            table[sample] = ordered[(i + 1) % len(ordered)]
    assert len(table) == 2077
    assert sorted(table.values()) == sorted(table), 'not a bijection'
    by_id = {row['sample_id']: row for row in rows}
    for source, donor in table.items():
        a, b = by_id[source], by_id[donor]
        assert a['recording'] != b['recording'], (source, donor)
        assert a['labels_sonar'][0] == b['labels_sonar'][0], (source, donor)
    payload = dict(seed=seed, rule='same sonar class, different recording, bijection',
                   table={k: table[k] for k in sorted(table)})
    payload['table_sha256'] = hashlib.sha256(json.dumps(payload['table'], sort_keys=True).encode()).hexdigest()
    out = root/f'permutation-seed{seed}.json'
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(out=str(out), entries=len(table), table_sha256=payload['table_sha256'],
                          classes={k: len(v) for k, v in sorted(by_class.items())}), ensure_ascii=False))


if __name__ == '__main__':
    main()
