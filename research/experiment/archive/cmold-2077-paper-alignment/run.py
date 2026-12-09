"""Train one registered endpoint and evaluate live raw weights on the full Val725."""
import argparse
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import torch
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmdet.registry import MODELS

from common import *
from aodet.cuda_compat import install_nms_cpu_fallback
from aodet.torch_load_compat import trusted_torch_load
from camera_baseline_runtime import evaluate_val
from scene_baseline_runtime import identified_state, equal_state
from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
from sonar_2655_combinations_runtime import SonarMirror

class Evidence(Hook):
    priority = 'LOW'
    def __init__(self, out, source, members):
        self.out, self.source, self.members = out, source, set(members)
        self.order = hashlib.sha256()
        self.seen = set()

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if runner.iter == 0:
            import hashlib
            digest = hashlib.sha256()
            state = runner.model.state_dict()
            if self.source:
                original = torch.load(self.source,map_location='cpu',weights_only=True)['state_dict']
                assert equal_state(original,state)
            for k,v in state.items():
                digest.update(k.encode())
                digest.update(v.detach().cpu().contiguous().numpy().tobytes())
            save(self.out/'initial.json',dict(state_sha256=digest.hexdigest(),source_sha256=sha(self.source) if self.source else None,
                 keys=len(state),optimizer_states=len(runner.optim_wrapper.optimizer.state)))
            assert not runner.optim_wrapper.optimizer.state
        for sample,flip in zip(data_batch['sample_id'],data_batch['flip_applied'],strict=True):
            assert sample not in self.seen
            self.seen.add(sample)
            self.order.update(f'{sample}/{int(flip)}\n'.encode())

    def after_train_epoch(self, runner):
        assert self.seen == self.members and runner.iter == 260*(runner.epoch+1)
        with (self.out/'orders.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=runner.epoch+1,steps=runner.iter,sha256=self.order.hexdigest())),file=f)
        self.seen.clear()
        self.order = hashlib.sha256()

def val(model, side, out):
    spec = deepcopy(template('camera' if side=='camera' else 'a').train_dataloader)
    spec.dataset.ann_file = str(DATA[side]/f'{side}-val-dataset.json')
    spec.sampler = dict(type='DefaultSampler',shuffle=False)
    spec.update(num_workers=2,persistent_workers=False,drop_last=False)
    loader = Runner.build_dataloader(spec,seed=0)
    gt = DATA[side]/f'{side}-val-coco.json'
    ids = [i['id'] for i in read(gt)['images']]
    seen = []
    class Adapter:
        def eval(self):
            model.eval()
        def test_step(self,batch):
            result = model.test_step(batch)['camera' if side=='camera' else 'sonar_uncoupled']
            seen.extend(d.coco_image_id for d in result)
            return {'camera':result}
    install_nms_cpu_fallback()
    scores = evaluate_val(Adapter(),loader,gt,out)
    assert sorted(seen)==sorted(ids) and len(set(seen))==len(seen)==725
    save(out/'evaluated-ids.json',seen)
    return scores['pooled']

def recovery_checkpoint(path, out, arm):
    """Preserve interrupted attempts and replay only work after a complete checkpoint."""
    previous = sorted(d for d in path.glob('attempt-*') if d != out)
    candidates = sorted(((int(p.stem.split('_')[1]),p) for d in previous for p in d.glob('epoch_*.pth')),
                        reverse=True)
    for epoch, checkpoint in candidates:
        folder = checkpoint.parent
        try:
            saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
        except (RuntimeError, EOFError, OSError):
            continue
        assert saved['meta']['epoch']==epoch and saved['meta']['iter']==260*epoch
        assert saved['workflow_weight_identity']['verified_against_live_models'] and saved['optimizer']['state']
        logs = ['orders.jsonl']+(['kd.jsonl'] if arm=='c' else [])
        for name in logs:
            lines = (folder/name).read_bytes().splitlines(keepends=True)[:epoch]
            assert [json.loads(l)['epoch'] for l in lines]==list(range(1,epoch+1))
            (out/name).write_bytes(b''.join(lines))
        shutil.copyfile(folder/'initial.json',out/'initial.json')
        save(out/'recovery.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),epoch=epoch))
        # The final-evaluation path also works after a shutdown following the last epoch.
        (out/checkpoint.name).hardlink_to(checkpoint)
        return checkpoint
    return None

def train(arm,seed):
    worker_sha = sha(Path(__file__))
    inputs = read(ROOT/'inputs.json')
    assert sha(ROOT/'loader-audit.json')==inputs['audit_sha256']
    for s in DATA:
        assert sha(ROOT/'data'/f'{s}-train.json')==inputs['manifest_sha256'][s]
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert os.environ.get('CMOLD_GPU_MODEL','5090') in torch.cuda.get_device_name()
    student = arm in ('a','c')
    side = 'camera' if arm=='camera' else 'sonar'
    name = f'{arm}-{seed}' if student else arm
    path = ROOT/name
    path.mkdir(exist_ok=True)
    assert not (path/'complete.json').exists()
    out = path/f'attempt-{len(list(path.glob("attempt-*")))+1:02d}'
    out.mkdir()
    cfg = template(arm)
    cfg.work_dir = str(out)
    cfg.experiment_name = name
    cfg.randomness = dict(deterministic=True,seed=seed)
    cfg.env_cfg.cudnn_benchmark = False
    cfg.train_dataloader = train_spec(arm)
    epochs = 50 if arm=='finetune' else 200
    cfg.max_epochs = cfg.train_cfg.max_epochs = epochs
    cfg.default_hooks.checkpoint.update(interval=10,max_keep_ckpts=2,save_optimizer=True)
    cfg.default_hooks.logger.interval=260
    cfg.custom_hooks = [h for h in cfg.custom_hooks if h.type in ('FiniteCameraLossHook','EMAHook','SceneWeightIdentityHook')]
    cfg.custom_hooks.append(dict(type='SceneStratifiedLearningRateHook',total_updates=260*epochs))
    source = None
    if arm=='camera':
        sonar = template('a').model
        cfg.model.camera_backbone = deepcopy(sonar.sonar_backbone)
        cfg.model.camera_neck = deepcopy(sonar.sonar_neck)
        cfg.model.camera_head = deepcopy(sonar.uncoupled_sonar_head)
        assert cfg.model.uncoupled_sonar_head is None and cfg.model.fused_sonar_head is None
        assert cfg.model.loss_weights.camera == 1 and cfg.model.loss_weights.uncoupled_sonar == 0
    else:
        source = ROOT/'core.pth' if not student else Path(read(ROOT/'finetune/complete.json')['weights'])
        assert sha(source) == (CORE_SHA if not student else read(ROOT/'finetune/complete.json')['raw_sha256'])
        cfg.model.sonar_backbone.pop('init_cfg',None)
        cfg.model.sonar_neck.pop('init_cfg',None)
        cfg.load_from = str(source)
    recovery = recovery_checkpoint(path,out,arm) if os.environ.get('CMOLD_GPU_MODEL') else None
    cfg.resume = recovery is not None
    if recovery:
        cfg.load_from = str(recovery)
    cfg.known_deviations = dict(protocol=str(ROOT/'protocol.md'), members=2077, paper_teacher_size='unspecified',
         initialization=str(source) if source else 'COCO-S backbone/neck, new camera head',
         hard_loss='paper equations 20-23 with one-hot target' if student else 'native YOLOX')
    teacher_sha = None
    if arm=='c':
        tr = read(ROOT/'camera/complete.json')
        cfg.rank_kd = dict(teacher_checkpoint=tr['weights'],teacher_config=tr['config'],
                           temperature=2,objectness_weight=.5,classification_weight=.5,
                           minimum_objectness=.10,overall_weight=1.)
    cfg.dump(str(out/'config.py'))
    with trusted_torch_load():
        runner=Runner.from_cfg(cfg)
        assert len(runner.train_dataloader)==260 and cfg.train_dataloader.batch_size==8
        runner.register_hook(Evidence(out,source,inputs['members']))
        if arm=='finetune':
            net = MODELS.build(cfg.model)
            net.load_state_dict(torch.load(source,map_location='cpu',weights_only=True)['state_dict'],strict=True)
            val(net.cuda(),'sonar',out/'before-val')
            del net
        if student:
            from objective import PaperHard, PairedKD
            assert (ROOT/'fixed-batch.json').is_file()
            test = read(ROOT/'fixed-batch.json')
            assert test['objective_sha256']==sha(ROOT/'objective.py') and test['student_sha256']==sha(source)
            runner.register_hook(PaperHard())
            runner.register_hook(SonarMirror(seed))
            if arm=='c':
                teacher_sha = sha(Path(tr['weights']))
                assert teacher_sha==tr['raw_sha256']==test['teacher_sha256']
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    model=MODELS.build(Config.fromfile(tr['config'],import_custom_modules=False).model)
                    model.load_state_dict(torch.load(tr['weights'],map_location='cpu',weights_only=True)['state_dict'],strict=True)
                    model.cuda().eval().requires_grad_(False)
                kd=PairedKD(model,out)
                runner.register_hook(kd)
        runner.train()
        assert runner.iter==260*epochs and abs(runner.optim_wrapper.optimizer.param_groups[0]['lr']-.0000625)<1e-14
        ckpt=torch.load(out/f'epoch_{epochs}.pth',map_location='cpu',weights_only=False)
        state=identified_state(ckpt,'raw')
        assert equal_state(state,runner.model.state_dict())
        raw = out/'raw.pth'
        torch.save(dict(state_dict=state),raw)
        if arm=='c':
            assert equal_state(model.state_dict(),torch.load(tr['weights'],map_location='cpu',weights_only=True)['state_dict'])
        scores=val(runner.model,side,out/'val')
    save(path/'complete.json',dict(arm=arm,seed=seed,weights=str(raw),raw_sha256=sha(raw),config=str(out/'config.py'),
        config_sha256=sha(out/'config.py'),updates=260*epochs,epochs=epochs,teacher_sha256=teacher_sha,
        order_sha256=sha(out/'orders.jsonl'),initial=read(out/'initial.json'),inputs_sha256=sha(ROOT/'inputs.json'),
        predictions_sha256=sha(out/'val/predictions.json'),scores=scores,run_sha256=worker_sha,
        device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),cuda=torch.version.cuda))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['finetune','camera','a','c'])
    p.add_argument('seed',type=int,choices=range(5),default=0,nargs='?')
    a=p.parse_args()
    train(a.arm,a.seed)
