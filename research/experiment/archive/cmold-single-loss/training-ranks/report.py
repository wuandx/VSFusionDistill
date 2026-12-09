"""Read the archived raw rows, independently reconcile the paired counts, and render tables."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_evidence(path, report):
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == report['evidence_sha256']
    data = json.loads(gzip.decompress(blob))
    h, s = data['header'], data['summary']
    assert h == report['header'] and s == report['summary']
    assert h['device'] == 'cpu' and h['threads'] == 2
    ranks = data['rank_rows']
    assert [row['sample'] for row in ranks] == [x[0] for x in data['mirror']]
    assert len(ranks) == len({r['sample'] for r in ranks}) == 96
    by_image = {r['sample']:r['ranks'] for r in ranks}
    assert sum(bool(v) for v in by_image.values()) == s['active_images']
    all_rows = []
    for group,batch in enumerate(data['batches']):
        n, grid = batch['positives'], batch['grids']
        assert grid == 8*8400
        batch_ids = [r['sample'] for r in ranks[8*group:8*(group+1)]]
        assert sum(len(by_image[i]) for i in batch_ids) == len(batch['records'])
        assert len({(r['id'],r['idx']) for r in batch['records']}) == len(batch['records'])
        for r in batch['records']:
            assert r['id'] in batch_ids
            t,i,_,_ = by_image[r['id']][r['rank']-1]
            assert (t,i) == (r['tiou'],r['siou'])
            assert abs(r['native']*n/grid - r['paper']) < 2e-10
            all_rows.append(r)
    wrong = [r for r in all_rows if r['y']==0 and r['tiou']>=.5 and r['siou']<.1]
    for selected,k in [(all_rows,'all'),(wrong,'mislocalized_background'),([r for r in wrong if r['rank']==1],'top1_mislocalized_background')]:
        group = s[k]
        assert (len(selected),len({r['id'] for r in selected})) == (group['positions'],group['images'])
        ndpu = [r for r in selected if r['native']+r['kd']>0>r['paper']+r['kd']]
        nupd = [r for r in selected if r['native']+r['kd']<0<r['paper']+r['kd']]
        assert len(ndpu) == group['native_down_paper_up'] and len(nupd) == group['native_up_paper_down']
        assert len({r['id'] for r in ndpu}) == group['native_down_paper_up_images']
    return h,s


def render():
    selected = {}
    receipt_file = HERE/'accepted-identity.json'
    receipts = json.loads(receipt_file.read_bytes()) if receipt_file.is_file() else {}
    for path in sorted(HERE.glob('*.summary.json')):
        obj = json.loads(path.read_bytes())
        evidence = path.with_name(path.name.replace('.summary.json','.json.gz'))
        if evidence.is_file():
            h,s = check_evidence(evidence,obj)
            key = (h['arm'],h['epoch'])
            node = f"{h['arm']}-e{h['epoch']:03d}-"
            if any(n.startswith(node) for n in receipts) and node+h['attempt'] not in receipts:
                continue
            selected[key] = h,s,evidence.name
    expected_schedule = {h['member_schedule_sha256'] for h,_,_ in selected.values()}
    assert len(expected_schedule) <= 1
    for seed in (0,1):
        for epoch in (50,200):
            group = [h for h,_,_ in selected.values() if h['epoch']==epoch and h['freeze']['seed']==seed]
            assert len({(h['initial'],h['order_prefix_sha256'],h['teacher_sha256']) for h in group}) <= 1
    lines = [
        '# 96 个训练对上的师生 rank 与背景 objectness 梯度',
        '',
        f'已复核 {len(selected)}/16 个指定的严格 C 节点。所有计数共用 Train2091 中同样的 96 张配对图、12 个批次和 49 号镜像日程。每行的配对格数随该学生超过 objectness .10 的候选而变。IoU 在各自模态内计算。',
        '',
        '| C 目标 | 训练分母 | seed | 轮 | 有 rank 图/96 | rank 格 | 教师/学生/共同 IoU≥.50 | 共同 IoU≥.75 | 共同类别正确且 IoU≥.50 | 学生首位类别正确且 IoU≥.50 | 误配背景格/图 | 该组 Npos 压低→Nall 抬高 格/图 | 占误配格 | 反向格 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for (arm,epoch),(h,s,_) in sorted(selected.items(),key=lambda item:(item[1][0]['freeze']['seed'],item[0][1],('native','eq21','eq23','eq21_23').index(item[1][0]['training_objective']['change']))):
        loss,_,seed = arm.split('-')
        r,w = s['rank']['all'],s['mislocalized_background']
        rate = f"{100*w['native_down_paper_up']/w['positions']:.1f}%" if w['positions'] else '—'
        lines.append(f"| {loss} | {h['training_objective']['obj_normalizer']} | {seed} | {epoch} | {s['active_images']} | {s['all']['positions']} | {r['teacher50']}/{r['student50']}/{r['both50']} | {r['both75']} | {r['both_class50']} | {s['rank']['top1']['student_class50']} | {w['positions']}/{w['images']} | {w['native_down_paper_up']}/{w['native_down_paper_up_images']} | {rate} | {w['native_up_paper_down']} |")
    lines.extend(['',
        '[严格 seed 0 第 50 轮的首组逐格解释](seed-0-epoch050.md) · [每臂实际梯度方向与图数](actual-directions.md)',
        '',
        '误配背景需要同时满足教师 IoU≥.50、学生 IoU<.10、学生 SimOTA 标签为 0。最后三列在这个子集内，将监督分母从批内正格数换为全部 67,200 格，同时保持学生输出、教师输出、标签和 KD 不变，比较监督加 KD 的 logit 梯度方向。训练分母为 Npos 的 native、eq23，其 Nall 方向是反事实；训练分母为 Nall 的 eq21、eq21_23，其 Npos 方向是反事实。当没有误配背景格时，格数与图数均为零，条件翻转比例记为“—”。Nall 包含每张图的全部 8,400 个输出格；rank 只在各自图像有效区域内选择。',
        '',
        '逐节点 summary.json 保存首位与全部 rank 的 IoU、类别、参与图数、两分母方向及梯度绝对值和。相邻 json.gz 含逐图镜像、逐格 IoU、SimOTA 标签和三个绝对导数。程序逐批对照真实 logits 的解析导数，本地再次按逐格原值验算表中计数。训练模式、正式节点身份和原始权重路径及 SHA-256 均在 header 内。',
        '',
        '诊断用已冻结 raw 模型的 eval 模式和其 BatchNorm 运行统计，在这一固定输出上执行原生 SimOTA 分配。训练过程的逐批 BatchNorm 统计、样本顺序和当时权重可能不同。分母替换的直接作用限于当前 logits；跨 checkpoint 的格与参与图数受完整训练历史影响。这 96 对不能给出验证集 AP 差额的因果占比。',
        '',
        '归档保留了第一次部署因版本文件哈希不匹配而在读取权重前停止的情况。工作区历史 objectness_gradient.py 的 main 函数支持多个轮次，远端历史版本的 main 固定第 50 轮。逐行核对确认本探针调用的 forward、experiment、counts 三个函数一致；远端运行锁定实际历史文件哈希。',
        '',
        '[事前登记](protocol.md) · [CPU 重放](probe.py) · [旧函数字节级复核](legacy-source-verification.json) · [部署与回收](ops.py) · [逐格独立复算](report.py)',
    ])
    temp = HERE/'README.tmp'
    temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    temp.replace(HERE/'README.md')
    return len(selected)


if __name__ == '__main__':
    print('verified',render())
