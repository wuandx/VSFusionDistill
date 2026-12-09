"""Resolve historical workspace paths, including packed source files."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]

def resolve(value):
    rel=str(value).replace('\\','/')
    for prefix in [ROOT.as_posix()+'/', '/mnt/d/'+ROOT.as_posix()[3:]+'/']:
        if rel.lower().startswith(prefix.lower()):rel=rel[len(prefix):]
    for report in ['folder-organization/migration.json','folder-organization-second-pass/result.json']:
        record=json.loads((ROOT/'experiment/archive'/report).read_text(encoding='utf-8'))
        mapping=record['mapping']
        for old in sorted(mapping,key=len,reverse=True):
            if rel==old or rel.startswith(old+'/'):
                rel=mapping[old]+rel[len(old):];break
        if rel in record.get('packed',{}):
            item=record['packed'][rel]
            return str(ROOT/item['archive'])+'::'+item['member']
    return ROOT/rel

if __name__=='__main__':
    for value in sys.argv[1:]:print(resolve(value))
