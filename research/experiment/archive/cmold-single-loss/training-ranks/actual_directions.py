"""Derive actual supervised-plus-KD directions and their image coverage from frozen rows."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fraction(value):
    return f"{value['cells']}/{value['images']}"


def write_report():
    receipts_path = HERE/'accepted-identity.json'
    receipts = json.loads(receipts_path.read_bytes()) if receipts_path.is_file() else {}
    docs = {}
    for path in sorted(HERE.glob('*.summary.json')):
        meta = json.loads(path.read_bytes())
        h, s = meta['header'],meta['summary']
        name = path.name.split('.')[0]
        prefix = name.rsplit('-attempt-',1)[0]+'-attempt-'
        if any(key.startswith(prefix) for key in receipts) and name not in receipts:
            continue
        archive = HERE/(name+'.json.gz')
        if not archive.is_file():
            continue
        raw = archive.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==meta['evidence_sha256']
        evidence = json.loads(gzip.decompress(raw))
        assert evidence['header']==h and evidence['summary']==s
        ranks = [r for b in evidence['batches'] for r in b['records']]
        wrong = [r for r in ranks if r['y']==0 and r['tiou']>=.5 and r['siou']<.1]
        actual = h['training_objective']['obj_normalizer']
        hard = 'native' if actual=='Npos' else 'paper'

        def units(rows):
            return dict(cells=len(rows), images=len({r['id'] for r in rows}))

        def describe(rows):
            pick=lambda predicate:units([r for r in rows if predicate(r)])
            return dict(total=units(rows), kd_up=pick(lambda r:r['kd']<0),
                kd_down=pick(lambda r:r['kd']>0),kd_zero=pick(lambda r:r['kd']==0),
                actual_up=pick(lambda r:r['kd']+r[hard]<0),
                actual_down=pick(lambda r:r['kd']+r[hard]>0),
                actual_zero=pick(lambda r:r['kd']+r[hard]==0),
                npos_down_nall_up=pick(lambda r:r['kd']+r['native']>0>r['kd']+r['paper']),
                npos_up_nall_down=pick(lambda r:r['kd']+r['native']<0<r['kd']+r['paper']))
        total, bad, first = describe(ranks),describe(wrong),describe([r for r in wrong if r['rank']==1])
        prior = s['mislocalized_background']
        for key, field in [('total','positions'),('kd_up','kd_pulls_up'),('npos_down_nall_up','native_down_paper_up'),('npos_up_nall_down','native_up_paper_down')]:
            assert bad[key]['cells']==prior[field]
        assert bad['actual_up']['cells']==prior['native_net_up' if hard=='native' else 'paper_net_up']
        assert sum(bad[k]['cells'] for k in ('actual_up','actual_down','actual_zero'))==bad['total']['cells']
        docs[name] = dict(loss=h['training_objective']['change'],seed=h['freeze']['seed'],epoch=h['epoch'],denominator=actual,
            attempt=h['attempt'],evidence_sha256=meta['evidence_sha256'],member_schedule_sha256=h['member_schedule_sha256'],
            rank=s['rank'],all=total,strictly_mislocalized_background=bad,top1_mislocalized_background=first)
    ordered=sorted(docs.values(),key=lambda v:(v['seed'],v['epoch'],('native','eq21','eq23','eq21_23').index(v['loss'])))
    lines=['# 实际监督与 KD 在误配格上的合成方向','',
        '同一组 96 张图，每批 8 张。误配背景格要求教师框 IoU≥.50、学生框 IoU<.10，且学生 SimOTA 标签为 0。净抬高、压低指冻结模型上的 objectness logit 梯度下降方向。若某个背景格在实际监督加 KD 后被抬高，则 KD 的抬高作用超过该格的背景监督。每格仅属于一个方向，同图可含多个方向的格。','',
        '| 目标 / seed / 轮 | 训练分母 | rank 格 | 教师/学生/共同 IoU≥.50 | 首位双端命中图 | 误配背景格/图 | 其中 KD 单独抬高 格/图 | 实际净抬高 格/图 | 实际净压低 格/图 | 净零 格/图 | Npos 压低→Nall 抬高 格/图 | 反向 格/图 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in ordered:
        r,w=d['rank'],d['strictly_mislocalized_background']
        a=r['all']
        cells=[f"{d['loss']} / {d['seed']} / {d['epoch']}",d['denominator'],str(d['all']['total']['cells']),
            f"{a['teacher50']}/{a['student50']}/{a['both50']}",str(r['top1']['both_class50'])]
        cells += [fraction(w[k]) for k in ('total','kd_up','actual_up','actual_down','actual_zero','npos_down_nall_up','npos_up_nall_down')]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','表内的 0/0 表示 0 格、0 图。没有误配时，条件概率无定义。实际 Nall 的目标包含仅式 (21) 和双式，实际 Npos 的目标包含原生和仅式 (23)。同一节点另一个分母的净方向是反事实。','',
        '训练探针的 rank 取自每个模态的 objectness，验证集同类首位框取自后处理后的检测分数。训练图与验证图按录音分开，此表能够核验局部反馈是否出现，无法将某个训练格对应到某个验证框，也无法确定这一反馈是任何低 AP 的必要条件。','',
        '[逐格方向汇总及证据哈希](actual-directions.json) · [原登记](protocol.md)']
    for file,content in [('actual-directions.json',json.dumps(docs,indent=2)+'\n'),('actual-directions.md','\n'.join(lines)+'\n')]:
        dest=HERE/file
        temp=dest.with_suffix('.tmp-'+dest.suffix[1:])
        temp.write_text(content,encoding='utf-8')
        temp.replace(dest)
    return len(docs)


if __name__=='__main__':
    print('verified',write_report())
