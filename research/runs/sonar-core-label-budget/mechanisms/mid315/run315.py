"""Use the parent detector, samplers and KD unchanged for the 315-label budget."""
import argparse
from collections import Counter
from math import ceil, isclose, isfinite
from pathlib import Path
from types import SimpleNamespace
import sys

from prepare import HERE, BASE, INPUTS, LOADER, ROOT, frozen, read, sha

sys.path.insert(0, str(BASE))
import stage1 as s1
import stage2 as s2
import verify_pair
import torch


def common(seed):
    proof = read(INPUTS/"freeze.json")
    manifest = read(HERE/"manifest.json")
    assert all(sha(BASE/k) == v for k,v in manifest["parent_recipe_sha256"].items())
    assert sha(s1.VAL_GT) == proof["val_gt_sha256"] == s1.VAL_SHA
    for role,h in proof["files"].items():
        assert sha(INPUTS/(role+".json")) == h
    train = s2.by_id(INPUTS/"train2091.json")
    core = s2.by_id(INPUTS/"core315.json")
    val = s2.by_id(INPUTS/"val725.json")
    assert len(core)==315 and len(train)==2091 and len(val)==725
    assert set(train).isdisjoint(val) and set(core) < set(train)
    references = [read(BASE/f"shared/seed-{seed}/budget-{n}/stage1/complete.json") for n in (210,420)]
    assert references[0]["initial_sha256"] == references[1]["initial_sha256"]
    return train,core,val,references[0]["initial_sha256"]


def config(seed, work):
    # Only epoch counters depend on core size. The learning-rate hook still runs for 550 updates.
    cfg = s1.build_cfg(s1.ARCHIVE/"core210/evidence/core210",work,LOADER/"core315.json",seed,210)
    epochs=ceil(550/ceil(315/8))
    cfg.max_epochs = cfg.train_cfg.max_epochs = cfg.default_hooks.checkpoint.interval = epochs
    assert epochs == 14 and cfg.train_cfg.max_updates == 550
    return cfg


def preflight():
    train,core,val,_ = common(0)
    work=HERE/"runtime/preflight"
    work.mkdir(parents=True,exist_ok=True)
    cfg=config(0,work)
    loader=s1.legacy.Runner.build_dataloader(cfg.train_dataloader,seed=0)
    observed=[]
    for batch in loader:
        for sid,ds in zip(batch["sample_id"],batch["data_samples_sonar"],strict=True):
            expected=core[sid]
            assert ds.gt_instances.labels.tolist()==[expected["category_id"]-1]
            x,y,w,h=expected["bbox"]
            sx,sy=ds.metainfo["scale_factor"]
            assert max(abs(a-b) for a,b in zip(ds.gt_instances.bboxes[0].tolist(),[x*sx,y*sy,(x+w)*sx,(y+h)*sy]))<.001
            observed.append(sid)
    assert len(observed)==len(set(observed))==315
    assert set(observed)==core.keys() and len(loader)==40
    surplus=sorted(train.keys()-core.keys())
    teacher_cfg=s2.Config.fromfile(str(s2.TEACHER/"config.py"),import_custom_modules=False)
    assert sha(s2.TEACHER/"raw.pth")==s2.TEACHER_SHA
    ds=s2.FrameDataset(train,core,cfg,teacher_cfg)
    sample=list(core)[:4]+surplus[:4]
    visit,mask,hard,camera=s2.keep_valid([ds[k] for k in sample])
    assert mask==[True]*4+[False]*4 and visit==sample and hard["sample_id"]==camera["sample_id"]==sample[:4]
    assert all(len(r.gt_instances)==0 for r in camera["data_samples_camera"])
    schedules={}
    for seed in range(3):
        pool=HERE/f"shared/seed-{seed}/budget-315"
        schedule=s2.make_schedule(core,surplus,seed)
        assert len(schedule)==550 and {sid for batch in schedule for sid in batch} == train.keys()
        assert all(set(batch[:4])<=core.keys() and all(s in train and s not in core for s in batch[4:]) for batch in schedule)
        frozen(pool/"schedule.json",schedule)
        plan=s1.planned_order(list(core),seed)
        assert len(plan)==550 and {k for batch in plan for k in batch}==core.keys()
        frozen(pool/"stage1-order-plan.json",plan)
        schedules[str(seed)]=dict(stage1=s2.signed(plan),stage2=s2.signed(schedule))
    frozen(INPUTS/"cpu-preflight.json",dict(core_rows_and_boxes_verified=315,legacy_loader_batches=40,
           classes={str(k):v for k,v in Counter(r["category_id"] for r in core.values()).items()}, training_pairs=len(train),
           unlabelled_pairs=len(surplus),val_rows=len(val), masked_input_examples=4,
           paired_rgb_ground_truth_boxes=0, teacher_sha256=s2.TEACHER_SHA, schedules=schedules,
           unselected_sonar_gt_consumed=False, test_content_read=False))


def train_core(seed):
    train,core,val,expected_initial=common(seed)
    shared=HERE/f"shared/seed-{seed}/budget-315"
    out=shared/"stage1"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").is_file():
        d=read(out/"complete.json")
        assert d["initial_sha256"]==expected_initial and d["weight_sha256"]==sha(out/"raw.pth")
        return
    work=HERE/f"runtime/seed-{seed}"
    work.mkdir(parents=True,exist_ok=True)
    assert sha(s1.CHECKPOINT)=="4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760"
    torch.set_num_threads(4)
    cfg=config(seed,work)
    cfg.dump(str(out/"config.py"))
    plan=read(shared/"stage1-order-plan.json")
    assert plan==s1.planned_order(list(core),seed)
    audit=s1.Audit(out,{sid:(r["bbox"],r["category_id"]) for sid,r in core.items()},plan)
    audit.expected_initial=expected_initial
    unused=[train[s] for s in sorted(train.keys()-core.keys())]
    expected_val=[r["image_id"] for r in val.values()]
    expected_u=[r["image_id"] for r in unused]
    with s1.legacy.trusted_torch_load():
        runner=s1.legacy.Runner.from_cfg(cfg)
        runner.register_hook(audit)
        runner.train()
        assert runner.iter==len(audit.actual)==550 and audit.actual==plan and audit.checked==core.keys()
        assert read(out/"initial.json")==expected_initial
        ck=torch.load(work/f"epoch_{cfg.max_epochs}.pth",map_location="cpu",weights_only=False)
        raw=s1.legacy.identified_state(ck,"raw")
        assert s1.legacy.equal_state(raw,runner.model.state_dict())
        torch.save(dict(state_dict=raw),out/"raw.pth")
        visits,pred=s1.get_candidates(runner.model,cfg,LOADER/"val725.json",expected_val)
        frozen(out/"evaluated-ids.json",visits)
        frozen(out/"predictions.json",pred)
        uvisits,candidates=s1.get_candidates(runner.model,cfg,LOADER/"unlabelled315.json",expected_u)
    assert len(uvisits)==1776 and visits==expected_val and uvisits==expected_u
    frozen(out/"unlabelled-ids.json",uvisits)
    frozen(out/"unlabelled-candidates.json",candidates)
    frozen(out/"order.json",audit.actual)
    pseudo=s1.select_pseudo(candidates,unused)
    frozen(out/"pseudo.json",pseudo)
    metrics=s1.evaluate(out)
    frozen(out/"complete.json",dict(seed=seed,budget=315,updates=550,initial_sha256=expected_initial,
           verified_same_initial_as_parent_budgets=[210,420],gt_sha256=s1.VAL_SHA,config_sha256=sha(out/"config.py"),
           predictions_sha256=sha(out/"predictions.json"),weight_sha256=sha(out/"raw.pth"),
           evaluated_ids_sha256=sha(out/"evaluated-ids.json"),train_order_sha256=sha(out/"order.json"),
           pseudo_sha256=sha(out/"pseudo.json"),n_pseudo=len(pseudo),n_unlabelled=len(uvisits),
           train_candidate_sha256=sha(out/"unlabelled-candidates.json"),val=metrics,
           test_content_read=False,hidden_sonar_labels_read=False))
    print(f"Core315 seed {seed} ready, {len(pseudo)}/1776 pseudo labels; Val725 AP50 {metrics['AP50']:.6f}",flush=True)


def student(seed,arm,probe):
    common(seed)
    base=HERE/f"seed-{seed}/budget-315"
    out=base/(f"preflight-{arm}" if probe else arm)
    if (out/"complete.json").is_file():
        info=read(out/"complete.json")
        assert info["updates"]==(0 if probe else 550)
        if not probe:
            assert sha(out/"raw.pth")==info["weight_sha256"] and sha(out/"predictions.json")==info["predictions_sha256"]
        return
    if not probe:
        first=read(base/"preflight-verified.json")
        assert first["passed"] and first["initial_sha256"]==sha(HERE/f"shared/seed-{seed}/budget-315/stage1/raw.pth")
    s2.run(SimpleNamespace(seed=seed,budget=315,arm=arm,preflight=probe,workers=2,teacher_dir=s2.TEACHER,run_root=HERE))


def verify_probe(seed):
    base=HERE/f"seed-{seed}/budget-315"
    a,c=[read(base/f"preflight-{arm}/complete.json") for arm in ("a","c")]
    assert a["updates"]==c["updates"]==0 and a["teacher_sha256"] is None and c["teacher_sha256"]==s2.TEACHER_SHA
    af,cf=a["first"],c["first"]
    for key in ("initial_sha256","visited","mask","sonar_targets"):
        assert af[key]==cf[key]
    assert af["hard"].keys()==cf["hard"].keys()
    assert all(isclose(v,cf["hard"][k],abs_tol=1e-6,rel_tol=1e-6) for k,v in af["hard"].items())
    assert set(cf["kd_gradient_norm"])=={"obj","cls"} and not af["kd_gradient_norm"]
    assert all(isfinite(v) and v>0 for v in cf["kd_gradient_norm"].values())
    frozen(base/"preflight-verified.json",dict(passed=True,seed=seed,budget=315,initial_sha256=af["initial_sha256"],
           first_visited=af["visited"],first_mask=af["mask"],hard_losses_a=af["hard"],hard_losses_c=cf["hard"],
           kd_gradient=cf["kd_gradient_norm"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","core","probe","check-probe","student","verify"))
    parser.add_argument("--seed",type=int,choices=(0,1,2),default=0)
    parser.add_argument("--arm",choices=("a","c"))
    args=parser.parse_args()
    if args.action=="preflight":
        preflight()
    elif args.action=="core":
        train_core(args.seed)
    elif args.action=="check-probe":
        verify_probe(args.seed)
    elif args.action=="verify":
        verify_pair.HERE=HERE
        verify_pair.verify(args.seed,315)
    else:
        assert args.arm is not None
        student(args.seed,args.arm,args.action=="probe")
