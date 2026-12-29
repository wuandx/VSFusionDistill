"""Replay the frozen RGBS2K Lite model against the existing per-target ledger."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'train'), str(ROOT/'eval')]
from dataset import PairedFrames, read, stack_inputs
from da_cmold_phase27 import DACMOLDLiteModel
from evaluate import reduce_raw, box_iou
from export import grid_rows, shuffled_donors
from run import file_hash, fusion_outputs, prepared_loader

HERE = ROOT/'mechanism'
RUNS = ROOT/'runs'
FREEZE = '7ff743d097e392084fdca5117b91afd44c9c4ac016142179fbbdfbbe7dce84ca'
CLASSES = np.arange(1, 11)
IDS = np.arange(8400)
ARMS = {'true':'fusion','shuffled':'shuffled'}


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n',encoding='utf-8')
    os.replace(temp,path)


def distribution(values):
    if not values:
        return {'n':0}
    return dict(n=len(values), mean=float(np.mean(values)), **dict(zip(('min','p05','median','p95','max'),
                map(float,np.quantile(values,[0,.05,.5,.95,1])))))


def integer_counts(values):
    a = np.asarray(values)
    return {'up':int((a>0).sum()), 'down':int((a<0).sum()), 'equal':int((a==0).sum())}


def class_logits(head):
    return torch.cat([level.permute(0,2,3,1).reshape(level.shape[0],-1,10) for level in head],dim=1)


def frame_evidence(out, i, camera_id, model):
    evid = out['cam_evid'][i]
    p = evid / evid.sum().clamp_min(1e-6)
    gate = float(out['gate'][i])
    conf = out['cam_conf'][i].tolist()
    beta = float(model.cls_gate.current_beta())
    fg = conf[0]>model.cls_gate.conf_thr and float(evid.sum())>1e-6
    w = float((model.cls_gate.current_beta()*out['gate'][i]*int(fg)).item())
    return dict(camera_image_id=camera_id,gate=gate,gate_vis=float(out['gate_vis'][i]),beta=beta,
                has_fg=fg,w=w,p_cam=p.tolist(),cam_evid=evid.tolist(),cam_conf=conf)


def score_choice(logits,obj):
    k=int(np.argmax(logits))
    sc=float(obj*expit(logits[k]))
    return dict(category_id=k+1,score=sc,passes=bool(sc>=.25))


def oracle(z,obj,true,w):
    zz=z-w
    zz[true]+=2*w
    choice=score_choice(zz,obj)
    return dict(w=w,**choice,correct=choice['category_id']==true+1,
                true_score=float(obj*expit(zz[true])))


def why(candidate, anns, arm, kept, raw, cached, frame):
    if candidate in kept:
        for a in anns:
            m=a[arm]
            if m and m['candidate_id']==candidate:
                return dict(status='assigned',annotation_id=a['annotation_id'])
        return dict(status='retained_unassigned')
    score=float(raw[candidate,4]*np.max(raw[candidate,5:]))
    if score<.25:
        return dict(status='below_threshold',score=score)
    if cached[0] is None:
        # The threshold/ordering are identical to reduce_raw(diagnostic=True), only
        # the 100-box cap is removed so the responsible suppressor can be recovered.
        scores=raw[:,4]*raw[:,5:].max(axis=1)
        keepable=np.flatnonzero((scores>=.25)&(raw[:,2]>0)&(raw[:,3]>0))
        order=keepable[np.lexsort((keepable,-scores[keepable]))]
        removed={}
        rank={}
        while len(order):
            winner=int(order[0]);rank[winner]=len(rank)+1
            rest=order[1:]
            overlap=box_iou(raw[winner:winner+1,:4],raw[rest,:4])[0]>.65
            for cid in rest[overlap]:
                removed[int(cid)]=winner
            order=rest[~overlap]
        cached[0]=(rank,removed)
    rank,removed=cached[0]
    if candidate in removed:
        return dict(status='nms_suppressed',suppressor_id=removed[candidate])
    if candidate in rank and rank[candidate]>100:
        return dict(status='beyond_100',rank=rank[candidate])
    raise ValueError((frame,candidate,score))


def light_camera(raw):
    retained=reduce_raw(IDS,raw,CLASSES,diagnostic=True)
    return [dict(candidate_id=int(i),bbox=raw[i,:4].tolist(),objectness=float(raw[i,4]),
                 class_scores=raw[i,5:].tolist()) for i,*_ in retained]


def seed_analysis(seed, frame_output, case_output, camera_output, camera_gt):
    folder=RUNS/f'seed-{seed}'
    exported=read(folder/'export/export.json')
    ledger=read(folder/'scores.json')
    assert ledger['manifest_sha256']==FREEZE
    records={r['image_id']:r for r in ledger['matched_gt_by_seed'][str(seed)]}
    cfg=SimpleNamespace(seed=seed,batch=4,workers=2)
    device=torch.device('cuda:0')
    model=DACMOLDLiteModel(num_classes=10).to(device).eval()
    weight=folder/'lite/raw.pth'
    assert file_hash(weight)==exported['lite_sha256']
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=False))
    ck=RUNS/'camera/raw.pth'
    assert file_hash(ck)==exported['frozen_camera_sha256']
    stored_cam=torch.load(ck,map_location='cpu',weights_only=False)
    assert all(torch.equal(v.cpu(),stored_cam[k]) for k,v in model.camera.state_dict().items())
    del stored_cam
    data=ROOT/'data'; imgs=ROOT/'images'
    ds=PairedFrames(data,imgs,'val','lite',seed,False)
    donors=shuffled_donors(ds.images['camera'])
    assert {int(k):v for k,v in exported['image_id_to_rgb_donor'].items()}==donors
    wrong=PairedFrames(data,imgs,'val','lite',seed,False,donors)
    max_error=defaultdict(float)
    frames={};cases=[]
    with ExitStack() as stack:
        archives={}
        for key,stem in [('baseline','a'),('true','b'),('shuffled','b-shuf')]:
            p=folder/f'export/{stem}.npz'
            assert file_hash(p)==exported['cache_sha256'][stem]
            archives[key]=stack.enter_context(np.load(p,allow_pickle=False))
        for batch,swapped in zip(prepared_loader(ds,cfg,0,False),prepared_loader(wrong,cfg,0,False)):
            outputs={'true':fusion_outputs(model,batch,device),'shuffled':fusion_outputs(model,swapped,device)}
            raw_head=outputs['true']['raw_head_outs']
            metas=[row['sonar_meta'] for row in batch]
            grids={'baseline':grid_rows(model.sonar.bbox_head,raw_head,metas)}
            logits=class_logits(raw_head[0]).cpu().numpy()
            for a,o in outputs.items():
                grids[a]=grid_rows(model.sonar.bbox_head,o['fused_outs'],metas)
            if seed==0:
                cam_heads=model.camera.forward_head(stack_inputs(batch,'camera',device))
                cameras=grid_rows(model.camera.bbox_head,cam_heads,[x['camera_meta'] for x in batch])
            for i,meta in enumerate(metas):
                iid=meta['image_id'];anns=records[iid]['gt']; raw={}
                for a,archive in archives.items():
                    raw[a]=archive[str(iid)]
                    error=float(np.max(np.abs(raw[a]-grids[a][i])))
                    max_error[a]=max(max_error[a],error)
                    if not np.array_equal(raw[a],grids[a][i]):
                        if not np.allclose(raw[a],grids[a][i],rtol=1e-6,atol=1e-6):
                            raise ValueError((a,iid,error,'forward differs from frozen raw candidates'))
                if seed==0:
                    camera_output[str(iid)]=light_camera(cameras[i])
                frame={'sample_id':meta['sample_id'],'shared_multiclass':ds.images['sonar'][iid]['shared_multiclass']}
                frames[str(iid)]=frame
                kept={};cache={}
                for a,o in outputs.items():
                    donor=iid if a=='true' else donors[iid]
                    e=frame_evidence(o,i,donor,model)
                    delta=e['w']*(2*np.asarray(e['p_cam'])-1)
                    fused_logits=class_logits(o['fused_outs'][0])[i].cpu().numpy()
                    log_error=float(np.max(np.abs(fused_logits-(logits[i]+delta))))
                    assert log_error<2e-5
                    max_error['formula_logits']=max(log_error,max_error['formula_logits'])
                    e['class_logit_delta']=delta.tolist()
                    e['class_delta_signs']=integer_counts(delta)
                    bscore=raw['baseline'][:,4]*raw['baseline'][:,5:].max(axis=1)
                    fscore=raw[a][:,4]*raw[a][:,5:].max(axis=1)
                    e['all_grid_best_score_change']=integer_counts(fscore-bscore)
                    frame[a]=e
                    kept[a]={b[0] for b in reduce_raw(IDS,raw[a],CLASSES,diagnostic=True)}
                    cache[a]=[None]
                for ann in anns:
                    base=ann['baseline']
                    entry=dict(image_id=iid,sample_id=meta['sample_id'],annotation_id=ann['annotation_id'],
                               category_id=ann['category_id'],baseline=base,final_matches={a:ann[k] for a,k in ARMS.items()})
                    cases.append(entry)
                    if base is None:
                        continue
                    candidate=base['candidate_id']; t=ann['category_id']-1
                    z=logits[i,candidate].astype(np.float64); obj=float(raw['baseline'][candidate,4])
                    last=z.copy();last[t]=-np.inf; comp=int(last.argmax())
                    assert z.argmax()+1==base['category_id']
                    req=float(z[comp]-z[t])
                    entry.update(candidate_id=candidate,original_logits=z.tolist(),objectness=obj,
                                 strongest_nontrue_class=comp+1,required_advantage=req,
                                 baseline_wrong=base['category_id']!=t+1,
                                 baseline_score=float(raw['baseline'][candidate,4]*raw['baseline'][candidate,5:].max()))
                    entry['oracle_current_w']=oracle(z,obj,t,frame['true']['w'])
                    entry['oracle_maximum_w']=oracle(z,obj,t,model.cls_gate.beta_max)
                    for a,k in ARMS.items():
                        e=frame[a];p=e['p_cam'];new=z+np.asarray(e['class_logit_delta'])
                        delta_p=p[t]-p[comp];weighted=2*e['w']*delta_p
                        fused_score=float(raw[a][candidate,4]*raw[a][candidate,5:].max())
                        choice=int(raw[a][candidate,5:].argmax())+1
                        assert choice==int(new.argmax())+1 and abs(fused_score-score_choice(new,obj)['score'])<1e-5
                        relevant=[x for x in camera_gt[e['camera_image_id']] if x['category_id']==t+1]
                        fixed=why(candidate,anns,k,kept[a],raw[a],cache[a],iid)
                        match=ann[k]
                        entry[a]=dict(p_true=p[t],p_competitor=p[comp],p_advantage=delta_p,
                            weighted_advantage=weighted,residual_vs_old_competitor=weighted-req,
                            actual_true_margin_vs_all=float(new[t]-max(np.delete(new,t))),
                            fixed_final_category=choice,fixed_final_score=fused_score,
                            fixed_passes=bool(fused_score>=.25),fixed_correct=choice==t+1,
                            score_change=fused_score-entry['baseline_score'],
                            true_camera_region_count=len(relevant),
                            correctly_localized_camera_regions=sum(bool(x['match'] and x['match']['category_id']==t+1) for x in relevant),
                            candidate_fate=fixed,final_gt_match='lost' if match is None else
                            ('same_candidate' if match['candidate_id']==candidate else 'changed_candidate'))
    assert len(frames)==92 and len(cases)==319
    frame_output[str(seed)]=frames;case_output[str(seed)]=cases
    return dict(lite_sha256=exported['lite_sha256'],b0_sha256=exported['b0_sha256'],
                camera_sha256=exported['frozen_camera_sha256'],scores_sha256=file_hash(folder/'scores.json'),
                cache=exported['cache_sha256'],max_absolute_errors=dict(max_error))


def counts(rows, arm):
    bad=[r for r in rows if r['baseline_wrong']]
    def select(keep):
        return dict(n=len(keep),same_grid_correct=sum(r[arm]['fixed_correct'] for r in keep),
                    same_grid_correct_and_pass=sum(r[arm]['fixed_correct'] and r[arm]['fixed_passes'] for r in keep),
                    allgt_actual_correct=sum(bool(r['final_matches'][arm] and r['final_matches'][arm]['category_id']==r['category_id']) for r in keep),
                    camera_present=sum(r[arm]['true_camera_region_count']>0 for r in keep),
                    camera_correct=sum(r[arm]['correctly_localized_camera_regions']>0 for r in keep),
                    positive_direction=sum(r[arm]['p_advantage']>0 for r in keep),
                    weighted_beats_old_competitor=sum(r[arm]['residual_vs_old_competitor']>0 for r in keep),
                    required_margin=distribution([r['required_advantage'] for r in keep]),
                    p_advantage=distribution([r[arm]['p_advantage'] for r in keep]),
                    weighted_advantage=distribution([r[arm]['weighted_advantage'] for r in keep]),
                    score_change=integer_counts([r[arm]['score_change'] for r in keep]),
                    candidate_fate=dict(Counter(r[arm]['candidate_fate']['status'] for r in keep)),
                    gt_match=dict(Counter(r[arm]['final_gt_match'] for r in keep)),
                    oracles={name:dict(correct=sum(r[name]['correct'] for r in keep),
                                  correct_and_pass=sum(r[name]['correct'] and r[name]['passes'] for r in keep))
                             for name in ['oracle_current_w','oracle_maximum_w']})
    return {'all_baseline_localized':select(rows),'baseline_wrong':select(bad)}


def summarize(frames,cases):
    seeds={}
    for seed,fs in frames.items():
        arm_groups={}
        for group,frameset in [('all',list(fs.values())),('shared_multiclass',[v for v in fs.values() if v['shared_multiclass']])]:
            iids={int(iid) for iid,f in fs.items() if group=='all' or f['shared_multiclass']}
            arm_groups[group]={}
            for arm in ARMS:
                rows=[f[arm] for f in frameset]
                evidence={k:distribution([r[k] for r in rows]) for k in ('gate','gate_vis','beta','w')}
                evidence.update(
                    gate_le05=sum(r['gate']<=.05 for r in rows),gate_ge95=sum(r['gate']>=.95 for r in rows),
                    gate_vis_le05=sum(r['gate_vis']<=.05 for r in rows),gate_vis_ge95=sum(r['gate_vis']>=.95 for r in rows),
                    has_fg=sum(r['has_fg'] for r in rows),all_classes_decreased=sum(r['class_delta_signs']['down']==10 for r in rows),
                    number_of_classes_raised=dict(Counter(r['class_delta_signs']['up'] for r in rows)),
                    all_grid_score_change={k:sum(r['all_grid_best_score_change'][k] for r in rows) for k in ('up','down','equal')})
                arm_groups[group][arm]={'frame_evidence':evidence,**counts(
                    [r for r in cases[seed] if r['image_id'] in iids and r['baseline']],arm)}
        seeds[seed]=arm_groups
    return seeds


@torch.inference_mode()
def main():
    assert file_hash(ROOT/'data/freeze.json')==FREEZE
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(0.25,device=0)
    cam_e=read(RUNS/'camera/frontend-errors.json')
    cam_gt={r['image_id']:r['gt'] for r in cam_e['per_frame']}
    frames={};cases={};camera={};sources={}
    for seed in range(3):
        sources[str(seed)]=seed_analysis(seed,frames,cases,camera,cam_gt)
        print('Finished replay',seed,sources[str(seed)]['max_absolute_errors'],flush=True)
        if seed==0:
            save(HERE/'stage3-camera.json',dict(frames=camera,camera_sha256=cam_e['raw_sha256'],
                 freeze_sha256=FREEZE,score_threshold=.25,nms_iou=.65,max_boxes=100,
                 class_ids=CLASSES.tolist(),bbox_format='xywh_original_camera_pixels'))
    common=dict(freeze_sha256=FREEZE,protocol_sha256=file_hash(HERE/'stage1-protocol.md'),
                code_sha256=file_hash(Path(__file__)),sources=sources,camera_ledger_sha256=file_hash(RUNS/'camera/frontend-errors.json'))
    save(HERE/'stage1-frames.json',{**common,'seeds':frames})
    save(HERE/'stage1-cases.json',{**common,'seeds':cases})
    save(HERE/'stage1-summary.json',{**common,'seeds':summarize(frames,cases)})


if __name__=='__main__':
    main()
