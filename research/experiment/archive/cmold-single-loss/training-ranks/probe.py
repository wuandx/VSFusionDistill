"""Replay frozen, paired training inputs on CPU. Only completed raw nodes may be opened."""
import fcntl
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import traceback

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
import objectness_gradient as obj
import rank_localization as rank
from rank_kd_runtime import select_confident
from scene_baseline_runtime import identified_state
from sonar_2655_combinations_runtime import SonarMirror
from train import SOURCE, read, sha, state_hash

HERE = Path(__file__).resolve().parent
FORMAL = Path('/root/wzl/cmold-single-loss-2091')
LEGACY = Path('/root/wzl/cmold-gap-2091')
OBJECTIVES = ('native', 'eq21', 'eq23', 'eq21_23')
EXPECTED = {
    'objectness_gradient.py': 'c2b083ff973e83719aa0b482e9be777651af8d88478954eeb2713b0edbd8bb28',
    'rank_localization.py': '47fe657a7abb6fac8bf26604ff875cbdcff821e972a96a5eaece0a7236c0e462',
    'threshold-results.json': '631af20c0d8a9e50abb0b6cf815497e54dc29f36c8d6bd9ead7af3e5f722ede6',
}


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    temp = path.with_name(path.name + '.part')
    temp.write_bytes(data)
    temp.replace(path)


def gather_counts(rank_rows, grad_batches):
    grad = [r for batch in grad_batches for r in batch['records']]
    matched = rank.counts(rank_rows)
    for scope, group in matched.items():
        entries = [entry for r in rank_rows for entry in (r['ranks'][:1] if scope == 'top1' else r['ranks'])]
        for label, threshold in [('50', .5), ('75', .75)]:
            group.update({
                'both' + label: sum(t >= threshold and s >= threshold for t, s, tc, sc in entries),
                'teacher' + label: sum(t >= threshold for t, s, tc, sc in entries),
                'student' + label: sum(s >= threshold for t, s, tc, sc in entries),
                'teacher_class' + label: sum(t >= threshold and tc for t, s, tc, sc in entries),
                'student_class' + label: sum(s >= threshold and sc for t, s, tc, sc in entries),
                'both_class' + label: sum(t >= threshold and s >= threshold and tc and sc for t, s, tc, sc in entries),
            })
    wrong = [r for r in grad if r['y'] == 0 and r['tiou'] >= .5 and r['siou'] < .1]
    def directions(group):
        out = obj.counts(group)
        out.update(images=len({r['id'] for r in group}), assigned_positive=sum(r['y'] for r in group),
                   native_down_paper_up_images=len({r['id'] for r in group if r['native'] + r['kd'] > 0 > r['paper'] + r['kd']}),
                   native_up_paper_down_images=len({r['id'] for r in group if r['native'] + r['kd'] < 0 < r['paper'] + r['kd']}),
                   native_net_zero=sum(r['native'] + r['kd'] == 0 for r in group),
                   paper_net_zero=sum(r['paper'] + r['kd'] == 0 for r in group))
        return out
    return dict(images=len(rank_rows), active_images=sum(bool(r['ranks']) for r in rank_rows),
                teacher_candidates=sum(r['teacher_candidates'] for r in rank_rows),
                student_candidates=sum(r['student_candidates'] for r in rank_rows), rank=matched,
                all=directions(grad), mislocalized_background=directions(wrong),
                top1_mislocalized_background=directions([r for r in wrong if r['rank']==1]),
                npos=[b['positives'] for b in grad_batches], nall=[b['grids'] for b in grad_batches])


def available(folder, epoch):
    accepted = folder/'accepted.json'
    receipt = read(accepted) if accepted.is_file() else None
    if epoch == 200 and receipt is None:
        return None
    folders = [folder/receipt['attempt']] if receipt else sorted(folder.glob('attempt-*'), reverse=True)
    for trial in folders:
        node = trial/f'monitor_val_actual_raw_epoch{epoch:03d}'
        if all(p.is_file() for p in (node/'metrics.json', trial/f'epoch_{epoch}.pth', trial/'orders.jsonl')):
            if len((trial/'orders.jsonl').read_bytes().splitlines()) >= epoch:
                return trial, receipt
    return None


def diagnose(loss, seed, epoch, trial, receipt):
    freeze = read(FORMAL/'preflight.json')
    contract, execution, objective = [read(trial/n) for n in ('contract.json','execution.json','objective.json')]
    assert (contract['arm'], contract['hard_loss'], contract['seed']) == ('c', loss, seed)
    assert contract['epochs'] == 200 and contract['steps_per_epoch'] == 262 and contract['kd_threshold'] == .1
    assert contract['split_sha256'] == freeze['split_sha256'] == sha(SOURCE/'freeze.json')
    assert contract['ledgers'] == freeze['ledgers'] and contract['protocol_sha256'] == freeze['files']['protocol.md']
    assert contract['prior_cfg_sha256'] == freeze['configs'][f'c-{seed}']
    assert execution['strict'] and execution['cudnn_deterministic'] and not execution['benchmark']
    assert execution['cublas_workspace'] == ':4096:8' and execution['worker_sha256'] == freeze['files']['worker.py']
    assert execution['original_worker_sha256'] == freeze['original_worker_sha256'] == sha(LEGACY/'train.py')
    assert objective['change'] == loss and objective['obj_normalizer'] == ('Nall' if loss in ('eq21','eq21_23') else 'Npos')
    assert (objective['bbox_mode'],objective['bbox_weight']) == (('linear',1) if loss in ('eq23','eq21_23') else ('square',5))
    cfg = Config.fromfile(str(trial/'resolved_config.py'), import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    assert len(ds) == 2091
    names = read(LEGACY/'threshold-results.json')['seed_members']
    index = sorted(range(len(ds)), key=lambda i: hashlib.sha256(ds.data_list[i]['sample_id'].encode()).digest())[:96]
    assert len(set(names)) == 96 and names == [ds.data_list[i]['sample_id'] for i in index]
    assert set(names) <= set(read(SOURCE/'freeze.json')['membership']['train'])
    teachers = SOURCE/'camera-teacher/train'
    camfile = teachers/'raw_epoch_50.pth'
    teacher_sha = sha(camfile)
    assert teacher_sha == freeze['teacher_sha256'] == contract['teacher_sha256'] == read(teachers/'status.json')['raw_sha256']
    cam = MODELS.build(Config.fromfile(str(teachers/'resolved_config.py'), import_custom_modules=False).model).eval()
    cam_state = torch.load(camfile, map_location='cpu', weights_only=True)
    assert cam_state['workflow_weight_identity']['kind'] == 'raw'
    cam.load_state_dict(cam_state['state_dict'], strict=True)
    del cam_state
    net = MODELS.build(cfg.model).eval()
    head = net.uncoupled_sonar_head
    assert sha(Path(inspect.getfile(type(head)))) == objective['head_code_sha256']
    assert head.loss_bbox.mode == 'square' and head.loss_bbox.loss_weight == 5 and not head.use_l1
    assert head.loss_obj.reduction == 'sum' and head.loss_obj.loss_weight == 1 and head.loss_obj.use_sigmoid
    assert not head.loss_obj._forward_hooks and not head.loss_obj._forward_pre_hooks
    check = trial/f'epoch_{epoch}.pth'
    checkpoint_sha = sha(check)
    ckpt = torch.load(check, map_location='cpu', weights_only=False)
    ident = ckpt['workflow_weight_identity']
    assert ident['verified_against_live_models'] and ckpt['meta']['iter'] == 262*epoch
    net.load_state_dict(identified_state(ckpt,'raw'), strict=True)
    del ckpt
    raw_sha = state_hash(net)
    if epoch == 200:
        end = read(trial/'complete.json')
        assert end['final_checkpoint_sha256'] == checkpoint_sha and raw_sha == end['live_raw_sha256'] == receipt['final_raw_sha256']
    prefix = (trial/'orders.jsonl').read_bytes().splitlines()[:epoch]
    order = [json.loads(x) for x in prefix]
    assert [v['epoch'] for v in order] == list(range(1,epoch+1)) and all(v['count']==2091 for v in order)
    mirror = SonarMirror(0)
    rank_rows, grad_batches, flips = [], [], []
    for offset in range(0,96,8):
        batch = pseudo_collate([ds[j] for j in index[offset:offset+8]])
        camera = batch.pop('teacher_batch')
        flips.extend(mirror.apply(batch,49))
        assert camera['sample_id'] == batch['sample_id'] == names[offset:offset+8]
        with torch.no_grad():
            teachers_rank = rank.capture(cam,camera,'camera')
            students_rank = rank.capture(net,batch,'sonar')
            rows = rank.summarize(teachers_rank,students_rank,batch['sample_id'])
            h, s, out = obj.forward(cam,camera,'camera')
            soft_targets = select_confident(h,out,s,minimum_objectness=.10)
        grads = obj.experiment(net,batch,soft_targets,{r['sample']:r for r in rows})
        assert 0 < grads['positives'] < grads['grids'] == 8*8400
        rank_rows.extend(rows)
        grad_batches.append(grads)
    assert [r['sample'] for r in rank_rows] == names
    assert sha(check) == checkpoint_sha
    file_sha = {name:sha(trial/name) for name in ('resolved_config.py','execution.json','objective.json','initial.json','contract.json')}
    node = trial/f'monitor_val_actual_raw_epoch{epoch:03d}'
    counts = read(node/'metrics.json')['counts']
    assert counts['images'] == counts['gt'] == 725
    program_sha = {name:sha(path) for name,path in {
        'rank_kd_runtime.py':Path(inspect.getfile(select_confident)), 'mirror_runtime.py':Path(inspect.getfile(SonarMirror)),
        'identified_state.py':Path(inspect.getfile(identified_state)), 'probe.py':HERE/'probe.py', 'protocol.md':HERE/'protocol.md',
        'strict_preflight.json':FORMAL/'preflight.json', **{k:LEGACY/k for k in EXPECTED}}.items()}
    header = dict(arm=f'{loss}-c-{seed}',epoch=epoch,attempt=trial.name,checkpoint_path=str(check),checkpoint_sha256=checkpoint_sha,
        raw_state_sha256=raw_sha,teacher_sha256=teacher_sha,source_sha256=program_sha,train_artifact_sha256=file_sha,
        freeze=contract,execution=execution,training_objective=objective,nonhooked_abs_derivatives_verified=True,
        original_weight_identity=ident,initial=read(trial/'initial.json')['student_sha256'],
        order_prefix_sha256=hashlib.sha256(b'\n'.join(prefix)+b'\n').hexdigest(),monitor_metrics_sha256=sha(node/'metrics.json'),
        member_schedule_sha256=hashlib.sha256(json.dumps(list(zip(names,flips))).encode()).hexdigest(),
        device='cpu',threads=torch.get_num_threads(),mirror_seed=0,mirror_epoch_index=49)
    summary = gather_counts(rank_rows,grad_batches)
    key = f'{loss}-c-{seed}-e{epoch:03d}-{trial.name}'
    evidence = HERE/(key+'.json.gz')
    save(evidence,dict(header=header,summary=summary,mirror=list(zip(names,flips)),rank_rows=rank_rows,batches=grad_batches))
    save(HERE/(key+'.summary.json'),dict(header=header,summary=summary,evidence_sha256=sha(evidence)))
    print('ready', key, 'ranks', summary['all']['positions'], 'wrong', summary['mislocalized_background']['positions'], flush=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    register_all_modules()
    assert {name:sha(LEGACY/name) for name in EXPECTED} == EXPECTED
    assert Path(rank.__file__).resolve() == LEGACY/'rank_localization.py'
    assert Path(obj.__file__).resolve() == LEGACY/'objectness_gradient.py'
    with (HERE/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            verified, errors = {}, {}
            for seed in (0,1):
                for epoch in (50,200):
                    for loss in OBJECTIVES:
                        arm = f'{loss}-c-{seed}'
                        pair = available(FORMAL/arm,epoch)
                        if not pair:
                            continue
                        trial, receipt = pair
                        key = f'{arm}-e{epoch:03d}-{trial.name}'
                        summary = HERE/(key+'.summary.json')
                        error = HERE/(key+'.error.json')
                        if not summary.exists() and not error.exists():
                            print('start', key, flush=True)
                            try:
                                diagnose(loss,seed,epoch,trial,receipt)
                            except Exception:
                                save(error,dict(key=key,trace=traceback.format_exc()))
                                print('error', key, traceback.format_exc(), flush=True)
                        if summary.exists():
                            verified[key] = dict(summary_sha256=sha(summary),accepted_attempt=bool(receipt))
                        elif error.exists():
                            errors[key] = read(error)
            save(HERE/'status.json',dict(verified=verified,errors=errors))
            if len(verified)==16 and all(v['accepted_attempt'] for v in verified.values()):
                break
            time.sleep(45)


if __name__ == '__main__':
    main()
