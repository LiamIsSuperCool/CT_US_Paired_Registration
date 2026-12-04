"""Frozen-model descriptor score audit, random retrieval and CT window consistency.
Place alongside evaluate_markova.py and evaluate_descriptor_matching.py.
No training or RANSAC; reference geometry is used only for diagnostic labels.
"""
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'src' / 'ctus').is_dir()), Path.cwd())
sys.path.insert(0, str(ROOT/'src'))


def audit_scores(us, ct, world, ref, alpha, chunk=2048):
    """Exact global scan; retain category statistics for each anchor.
    Dual scores are log confidence with both sink normalizers included.
    US population is unchanged, including when scoring kidney anchors.
    """
    u=us.float(); un=F.normalize(u,dim=-1); n=len(u)
    device=u.device
    ref_t=torch.as_tensor(ref,device=device,dtype=torch.float32)
    # Use relative coordinates for numerical accuracy in cdist.
    origin=ref_t[0].clone(); ref_t=ref_t-origin
    row=torch.full((n,),alpha,device=device)
    names=('positive','near','far')
    kinds=('dot','cosine','dual')
    stats={k:{g:{'max':torch.full((n,),-torch.inf,device=device), 'sum':torch.zeros(n,device=device), 'id':torch.full((n,),-1,dtype=torch.long,device=device)} for g in names} for k in kinds}
    counts={g:torch.zeros(n,dtype=torch.long,device=device) for g in names}
    for start in range(0,len(ct),chunk):
        c=ct[start:start+chunk].to(device,dtype=torch.float32)
        pos=torch.as_tensor(world[start:start+len(c)],device=device,dtype=torch.float32)-origin
        d=torch.cdist(ref_t,pos,compute_mode='donot_use_mm_for_euclid_dist')
        masks={'positive':d<=10,'near':(d>10)&(d<25),'far':d>=25}
        dot=u@c.T; cos=un@F.normalize(c,dim=-1).T
        row=torch.logaddexp(row,torch.logsumexp(dot,dim=1))
        dual=2*dot-torch.logaddexp(torch.logsumexp(dot,dim=0),dot.new_tensor(alpha))[None,:]
        for g,mask in masks.items():
            counts[g]+=mask.sum(1)
            for k,s in zip(kinds,(dot,cos,dual)):
                st=stats[k][g]; best,ix=s.masked_fill(~mask,-torch.inf).max(1)
                better=best>st['max']; st['id']=torch.where(better,ix+start,st['id']); st['max']=torch.maximum(st['max'],best)
                st['sum']+=s.masked_fill(~mask,0).sum(1)
    for g in names:
        for k in kinds:
            st=stats[k][g]; st['mean']=st['sum']/counts[g].clamp_min(1)
            if k=='dual': st['max']-=row; st['mean']-=row
    return stats,counts,row


def random_hit(m,p,k):
    """Uniform sampling without replacement; exact stable product."""
    if p<=0: return 0.
    k=min(k,m)
    if m-p<k: return 1.
    return float(-np.expm1(sum(np.log1p(-p/(m-i)) for i in range(k))))


def window_test(native,out,model,device,patient,max_windows):
    """Compare two independently encoded overlapping 96^3 windows to stitched values.
    Sample adjacent pairs from the actual inference lattice, no anatomy labels.
    Return individual same-location descriptors with norm/direction differences.
    """
    from ctus.evaluation.ct_sliding_window import DEFAULT_PADDING_NORMALIZED
    grid=out['sliding_window_grid']; roi=grid['roi_size_kji']; step=grid['step_kji']; nk,nj,ni=grid['windows_per_axis']
    pk,pj,pi=grid['padding_kji']; padded=F.pad(native['ct'],(0,pi,0,pj,0,pk),value=DEFAULT_PADDING_NORMALIZED)
    rng=np.random.default_rng(42); candidates=[]
    for axis in range(3):
        shape=[nk,nj,ni]; shape[axis]-=1
        if shape[axis]>0:
            for base in np.ndindex(*shape): candidates.append((base,axis))
    if not candidates: return []
    picks=rng.choice(len(candidates),min(max_windows,len(candidates)),replace=False)
    rows=[]; stitched=out['ct_descriptors'][0]; valid=out['valid_descriptor_centres_kji']
    for pair_id,pick in enumerate(picks):
        base,axis=candidates[pick]; a=np.array(base)*np.array(step); b=a.copy(); b[axis]+=step[axis]
        def enc(start):
            sl=tuple(slice(int(x),int(x+r)) for x,r in zip(start,roi))
            return model(padded[(slice(None),slice(None),*sl)].to(device))[0].cpu()
        fa,fb=enc(a),enc(b); lo=b//8; hi=np.minimum((a+roi)//8,np.array(stitched.shape[1:]));
        if np.any(hi<=lo): continue
        coords=np.array(list(np.ndindex(*tuple(hi-lo))))+lo
        coords=coords[valid[tuple(coords.T)].numpy()]
        if not len(coords): continue
        ia=coords-a//8; ib=coords-b//8
        va=fa[(slice(None),*tuple(ia.T))].T; vb=fb[(slice(None),*tuple(ib.T))].T; vs=stitched[(slice(None),*tuple(coords.T))].T
        ab=F.cosine_similarity(va,vb); ast=F.cosine_similarity(va,vs); bst=F.cosine_similarity(vb,vs)
        for j,coord in enumerate(coords):
            rows.append(dict(patient=patient,pair_id=pair_id,axis=axis,k=int(coord[0]),j=int(coord[1]),i=int(coord[2]),cosine_ab=float(ab[j]),cosine_a_stitched=float(ast[j]),cosine_b_stitched=float(bst[j]),l2_ab=float((va[j]-vb[j]).norm()),norm_a=float(va[j].norm()),norm_b=float(vb[j].norm()),norm_stitched=float(vs[j].norm())))
    return rows


def write_csv(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    from ctus.evaluation.evaluate_markova import load_models,load_blind_us
    from ctus.evaluation.ct_sliding_window import load_native_ct_volume,infer_ct_descriptor_volume
    from ctus.models.markova.markova_run_utils import load_verified_splits,select_evaluation_samples,numpy_apply_affine,us_descriptor_metric_points
    from ctus.data.pair import load_registration_pair
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/native_registration/markova_pose_aware_v1/best.pt'); p.add_argument('--samples-per-kidney',type=int,default=1); p.add_argument('--chunk-size',type=int,default=2048); p.add_argument('--window-pairs',type=int,default=12); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    if a.samples_per_kidney<0 or a.chunk_size<1 or a.window_pairs<0: p.error('Invalid arguments')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()): raise FileExistsError('Use a fresh output directory')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); generated=ROOT/'Data/Generated_US_2D'; trusted=ROOT/'Data/TRUSTED'
    splits,sha=load_verified_splits(generated,ROOT/'outputs/native_registration/patient_splits_seed42.json'); records=select_evaluation_samples(splits['val'],a.samples_per_kidney)
    (um,cm,matcher),epoch=load_models(a.checkpoint,device,sha); alpha=float(matcher.sink_score.detach().cpu()); rows=[]; windows=[]
    with torch.inference_mode():
        for patient in sorted({r['patient_id'] for r in records}):
            native=load_native_ct_volume(trusted/'CT_DATA/CT_images'/f'{patient}_imgCT.nii.gz'); out=infer_ct_descriptor_volume(native['ct'],native['ct_affine_ijk_to_world'],cm,sw_device=device)
            windows.extend(window_test(native,out,cm,device,patient,a.window_pairs)); del native
            valid=out['valid_descriptor_centres_kji'].flatten(); global_ids=torch.where(valid)[0].numpy(); ct=out['ct_descriptors'].flatten(2).transpose(1,2)[0,valid].contiguous(); kji=np.column_stack(np.unravel_index(global_ids,out['descriptor_shape_kji'])); world=numpy_apply_affine(out['ct_descriptor_to_world'],kji[:,::-1]); tree=cKDTree(world)
            for r in [r for r in records if r['patient_id']==patient]:
                path=generated/r['sample_path']; inp,shape,spacing,_=load_blind_us(path); feat=um(inp.to(device)); us=feat.flatten(2).transpose(1,2)[0]; local=us_descriptor_metric_points(feat.shape[-2:],shape,spacing); pair=load_registration_pair(path,trusted); ref=numpy_apply_affine(pair['reference_frame_to_ct_world'],local); nearest_dist,nearest_id=tree.query(ref)
                h,w=feat.shape[-2:]; vv,uu=np.meshgrid(np.arange(h)*8+3,np.arange(w)*8+3,indexing='ij'); source=pair['us_inside_volume'].reshape(h,8,w,8).all(axis=(1,3)).ravel(); kidney=pair['us_mask_qc_only'][vv,uu].ravel()
                stats,counts,row=audit_scores(us,ct,world,ref,alpha,a.chunk_size)
                nearest_ct=ct[nearest_id].to(device); nd=(us*nearest_ct).sum(1); nc=F.cosine_similarity(us,nearest_ct); # exact dual nearest score in chunks of anchors
                nearest_dual=[]
                for start in range(0,len(us),128):
                    s=us@nearest_ct[start:start+128].T; end=start+s.shape[1]; nearest_dual.extend((2*nd[start:end]-torch.logaddexp(torch.logsumexp(s,dim=0),s.new_tensor(alpha))-row[start:end]).cpu().tolist())
                nd=nd.cpu().numpy(); nc=nc.cpu().numpy(); norms=us.norm(dim=1).cpu().numpy(); cn=ct.norm(dim=1).numpy(); counts={g:v.cpu().numpy() for g,v in counts.items()}; stats={k:{g:{f:t.cpu().numpy() for f,t in st.items()} for g,st in gs.items()} for k,gs in stats.items()}
                for i in range(len(us)):
                    d=dict(sample=r['sample_path'],patient=patient,kidney=r['kidney_id'],us_index=i,source_valid=int(source[i]),kidney_center_mask=int(kidney[i]),nearest_grid_mm=float(nearest_dist[i]),ct_candidates=len(ct),us_norm=float(norms[i]),nearest_ct_norm=float(cn[nearest_id[i]]),nearest_dot=float(nd[i]),nearest_cosine=float(nc[i]),nearest_dual=float(nearest_dual[i]))
                    for g in counts: d[g+'_count']=int(counts[g][i])
                    for k in (1,5,10,50): d[f'random_recall{k}_10mm']=random_hit(len(ct),int(counts['positive'][i]),k)
                    for kind,groups in stats.items():
                        for g,st in groups.items():
                            idx=int(st['id'][i]); prefix=kind+'_'+g
                            d[prefix+'_max']=float(st['max'][i]) if idx>=0 else None; d[prefix+'_mean']=float(st['mean'][i]) if idx>=0 else None; d[prefix+'_ct_norm']=float(cn[idx]) if idx>=0 else None; d[prefix+'_error_mm']=float(np.linalg.norm(world[idx]-ref[i])) if idx>=0 else None; d[prefix+'_ct_index']=int(global_ids[idx]) if idx>=0 else None
                        pos=d[kind+'_positive_max']; wrong=[d[kind+'_'+g+'_max'] for g in ('near','far') if d[kind+'_'+g+'_max'] is not None]; d[kind+'_positive_minus_wrong']=pos-max(wrong) if pos is not None and wrong else None
                    rows.append(d)
                print(f'{patient}: {r["sample_path"]}',flush=True)
            del ct,out,world,tree
    write_csv(a.output/'per_anchor_scores.csv',rows); write_csv(a.output/'window_consistency.csv',windows)
    summary=[]
    for group,rr in [('all_grid',rows),('kidney_valid',[r for r in rows if r['source_valid'] and r['kidney_center_mask']])]:
        by={s:[r for r in rr if r['sample']==s] for s in sorted({r['sample'] for r in rr})}
        for kind in ('dot','cosine','dual'):
            item=dict(group=group,method=kind,frames=len(by),anchors=len(rr)); key=kind+'_positive_minus_wrong'
            def macro(fn):
                vals=[fn(rs) for rs in by.values()]; vals=[v for v in vals if v is not None]; return float(np.mean(vals)) if vals else None
            item['positive_win_rate']=macro(lambda rs: np.mean([r[key]>0 if r[key] is not None else False for r in rs])); item['median_positive_minus_wrong']=macro(lambda rs: np.median([r[key] for r in rs if r[key] is not None]) if any(r[key] is not None for r in rs) else None)
            for g in ('positive','near','far'):
                for field in ('max','mean','ct_norm'):
                    col=kind+'_'+g+'_'+field; item[g+'_'+field+'_median']=macro(lambda rs: np.median([r[col] for r in rs if r[col] is not None]) if any(r[col] is not None for r in rs) else None)
            for k in (1,5,10,50): item[f'random_recall{k}_10mm']=macro(lambda rs:np.mean([r[f'random_recall{k}_10mm'] for r in rs]))
            summary.append(item)
    window_summary={k:float(np.median([r[k] for r in windows])) for k in ('cosine_ab','cosine_a_stitched','cosine_b_stitched','l2_ab')} if windows else {}
    (a.output/'summary.json').write_text(json.dumps(dict(checkpoint=str(a.checkpoint),epoch=epoch,sink_score=alpha,aggregation='mean of per-frame statistics; window statistics pooled, no anatomical stratification',results=summary,window_count=len(windows),window_summary=window_summary),indent=2,allow_nan=False))
    print('Audit complete:',a.output,flush=True)

if __name__=='__main__': main()
