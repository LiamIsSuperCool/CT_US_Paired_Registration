"""Frozen-checkpoint full-CT descriptor retrieval diagnostic; no pose fitting."""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'src' / 'ctus').is_dir()), Path.cwd())
sys.path.insert(0, str(ROOT / 'src'))


def retrieve(us, ct, alpha, chunk=2048, k=50, cosine=False, dual=False, temperature=1., mutual=False):
    """Exact streaming retrieval. Scores are log confidence for dual, similarity otherwise."""
    u = us.float()
    if cosine: u = F.normalize(u, dim=-1)
    n, m = len(u), len(ct)
    k = min(k, m)
    vals = torch.full((n,k), -torch.inf, device=u.device)
    ids = torch.full((n,k), -1, dtype=torch.long, device=u.device)
    reverse = torch.empty(m, dtype=torch.long, device='cpu') if mutual else None
    row = torch.full((n,), float(alpha), device=u.device)
    for start in range(0,m,chunk):
        c = ct[start:start+chunk].to(u.device, dtype=torch.float32)
        if cosine: c = F.normalize(c, dim=-1)
        s = (u @ c.T) / temperature
        if mutual: reverse[start:start+len(c)] = s.argmax(0).cpu()
        if dual:
            row = torch.logaddexp(row, torch.logsumexp(s,1))
            s = 2*s - torch.logaddexp(torch.logsumexp(s,0), s.new_tensor(alpha))[None,:]
        v,i = s.topk(min(k,len(c)),dim=1)
        allv = torch.cat((vals,v),1); alli = torch.cat((ids,i+start),1)
        vals,p = allv.topk(k,dim=1); ids = alli.gather(1,p)
    if dual: vals -= row[:,None]
    ids, vals = ids.cpu().numpy(), vals.cpu().numpy()
    accepted = np.ones(n,dtype=bool) if not mutual else reverse.numpy()[ids[:,0]] == np.arange(n)
    sink = (float(alpha)-row.cpu().numpy()-np.log(n+1)) if dual else None
    return ids, vals, accepted, sink


def metrics(ids, scores, eligible, world, ref, anchors, limit=192):
    errors = np.linalg.norm(world[ids] - ref[:,None,:],axis=-1)
    chosen=[]; seen=set()
    for i in np.argsort(-scores[:,0],kind='stable'):
        if eligible[i] and ids[i,0] not in seen:
            seen.add(ids[i,0]); chosen.append(i)
            if len(chosen)==limit: break
    selected=np.zeros(len(ids),dtype=bool); selected[chosen]=True
    out={}
    for name,mask in [('all',anchors),('accepted',anchors & eligible),('selected',anchors & selected)]:
        e=errors[mask]; out[name+'_n']=int(len(e))
        out[name+'_median_mm']=float(np.median(e[:,0])) if len(e) else None
        for r in (5,10,20):
            for k in (1,5,10,50):
                out[f'{name}_recall{k}_{r}mm']=float((e[:,:k].min(1)<=r).mean()) if len(e) else None
        good=e<=10
        ranks=np.where(good.any(1),good.argmax(1)+1,0) if len(e) else np.array([])
        out[name+'_median_rank_hit_at_50']=float(np.median(ranks[ranks>0])) if (ranks>0).any() else None
    return out, errors, selected


def main():
    from ctus.evaluation.evaluate_markova import load_models, load_blind_us
    from ctus.evaluation.ct_sliding_window import load_native_ct_volume, infer_ct_descriptor_volume
    from ctus.models.markova.markova_run_utils import load_verified_splits, select_evaluation_samples, numpy_apply_affine, us_descriptor_metric_points
    from ctus.data.pair import load_registration_pair
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/native_registration/markova_pose_aware_v1/best.pt')
    p.add_argument('--samples-per-kidney',type=int,default=1)
    p.add_argument('--chunk-size',type=int,default=2048)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.samples_per_kidney<0 or a.chunk_size<1: p.error('Invalid sample count or chunk size')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()): raise FileExistsError('Choose an empty output directory')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generated=ROOT/'Data/Generated_US_2D'; trusted=ROOT/'Data/TRUSTED'
    splits,sha=load_verified_splits(generated,ROOT/'outputs/native_registration/patient_splits_seed42.json')
    records=select_evaluation_samples(splits['val'],a.samples_per_kidney)
    (um,cm,matcher),epoch=load_models(a.checkpoint,device,sha)
    alpha=float(matcher.sink_score.detach().cpu()); rows=[]
    methods=[('dot',{}),('cosine',{'cosine':True}),('dual',{'dual':True}),('cosine_dual_t01',{'cosine':True,'dual':True,'temperature':.1}),('dot_mutual',{'mutual':True}),('cosine_mutual',{'cosine':True,'mutual':True})]
    with torch.inference_mode(), (a.output/'per_anchor.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['sample','method','us_index','source_valid','kidney_center_mask','nearest_grid_mm','top1_ct_index','top1_error_mm','top5_min_mm','top10_min_mm','top50_min_mm','first_rank_within10_top50','score','sink_log','accepted','selected','us_norm','ct_norm'])
        for patient in sorted({r['patient_id'] for r in records}):
            native=load_native_ct_volume(trusted/'CT_DATA/CT_images'/f'{patient}_imgCT.nii.gz')
            out=infer_ct_descriptor_volume(native['ct'],native['ct_affine_ijk_to_world'],cm,sw_device=device)
            del native
            valid=out['valid_descriptor_centres_kji'].flatten(); global_ids=torch.where(valid)[0].numpy()
            ct=out['ct_descriptors'].flatten(2).transpose(1,2)[0,valid].contiguous()
            kji=np.column_stack(np.unravel_index(global_ids,out['descriptor_shape_kji']))
            world=numpy_apply_affine(out['ct_descriptor_to_world'],kji[:,::-1]); tree=cKDTree(world)
            cn=ct.norm(dim=1).numpy()
            for r in [r for r in records if r['patient_id']==patient]:
                path=generated/r['sample_path']; inp,shape,spacing,_=load_blind_us(path)
                feat=um(inp.to(device)); us=feat.flatten(2).transpose(1,2)[0]; un=us.norm(dim=1).cpu().numpy()
                local=us_descriptor_metric_points(feat.shape[-2:],shape,spacing)
                pair=load_registration_pair(path,trusted); ref=numpy_apply_affine(pair['reference_frame_to_ct_world'],local)
                nearest=tree.query(ref)[0]
                h,w=feat.shape[-2:]; vv,uu=np.meshgrid(np.arange(h)*8+3,np.arange(w)*8+3,indexing='ij')
                # Entire stride-8 cell must lie in source US volume; kidney mask is scoring only.
                source=pair['us_inside_volume'].reshape(h,8,w,8).all(axis=(1,3)).ravel()
                kidney=pair['us_mask_qc_only'][vv,uu].ravel()
                subsets=[('full',np.arange(len(us))),('valid_oracle',np.flatnonzero(source))]
                rng=np.random.default_rng(42)
                if source.sum()>256: subsets.append(('valid256_oracle',np.sort(rng.choice(np.flatnonzero(source),256,replace=False))))
                for subset,idx in subsets:
                    if not len(idx): continue
                    for name,kw in (methods if subset=='full' else [('dual',{'dual':True})]):
                        label=name+'_'+subset
                        ids,scores,eligible,sink=retrieve(us[idx],ct,alpha,chunk=a.chunk_size,**kw)
                        if label=='dual_full':
                            original=matcher.match_full_ct_chunked(feat,ct[None],chunk_size=a.chunk_size,topk=1,device=device)
                            agreement=float((original.ct_indices[:,0].numpy()==ids[:,0]).mean())
                            if not np.allclose(original.log_confidence[:,0].numpy(),scores[:,0],atol=1e-4,rtol=1e-5): raise AssertionError('Baseline score mismatch')
                        else: agreement=None
                        for group,mask in [('source_valid',source[idx]),('kidney_valid',source[idx]&kidney[idx]),('all_grid',np.ones(len(idx),bool))]:
                            met,err,selected=metrics(ids,scores,eligible,world,ref[idx],mask)
                            rows.append(dict(sample=r['sample_path'],patient=patient,kidney=r['kidney_id'],method=label,group=group,baseline_index_agreement=agreement,grid_median_mm=float(np.median(nearest[idx][mask])) if mask.any() else None,grid_within10=float((nearest[idx][mask]<=10).mean()) if mask.any() else None,us_norm_median=float(np.median(un[idx])),ct_norm_median=float(np.median(cn)),**met))
                            if group=='all_grid':
                                for j,i in enumerate(idx):
                                    e=err[j]; good=np.flatnonzero(e<=10)
                                    writer.writerow([r['sample_path'],label,i,int(source[i]),int(kidney[i]),nearest[i],global_ids[ids[j,0]],e[0],e[:5].min(),e[:10].min(),e[:50].min(),int(good[0]+1) if len(good) else '',scores[j,0],sink[j] if sink is not None else '',int(eligible[j]),int(selected[j]),un[i],cn[ids[j,0]]])
                print(f'{patient}: {r["sample_path"]}',flush=True)
            del ct,out,world,tree
    with (a.output/'per_sample.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for method,group in sorted({(r['method'],r['group']) for r in rows}):
        rr=[r for r in rows if r['method']==method and r['group']==group]
        result={'method':method,'group':group,'frames':len(rr)}
        for key in rr[0]:
            if key in ('sample','patient','kidney','method','group'): continue
            v=[r[key] for r in rr if r[key] is not None]
            if v: result[key]=float(np.mean(v)) # macro-average per frame, not pooled
        summary.append(result)
    (a.output/'summary.json').write_text(json.dumps({'checkpoint':str(a.checkpoint),'epoch':epoch,'sink_score':alpha,'aggregation':'mean of per-frame metrics; rank censored at 50; oracle subsets use source validity','results':summary},indent=2,allow_nan=False))

if __name__=='__main__': main()
