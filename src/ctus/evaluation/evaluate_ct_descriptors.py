"""Experiment 9C: frozen CT descriptor extraction ablation, no RANSAC/training.
Requires the earlier evaluate_descriptor_matching.py and evaluate_descriptor_scores.py
in the same evaluation directory. Reference geometry is used only for scoring
and the explicitly labelled local training-patch/window diagnostics.
"""
import argparse, csv, gc, json, math, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from evaluate_descriptor_matching import retrieve, metrics
from evaluate_descriptor_scores import audit_scores, write_csv
ROOT = next((p for p in Path(__file__).resolve().parents if (p/'src/ctus').is_dir()), Path.cwd())
sys.path.insert(0,str(ROOT/'src'))
CONFIGS = [('gaussian72',72,'gaussian'),('gaussian64',64,'gaussian'),('gaussian48',48,'gaussian'),('nearest72',72,'nearest'),('nearest64',64,'nearest')]


def padded_volume(native, grid, pad=-1.024):
    k,j,i=grid['padding_kji']
    return F.pad(native['ct'],(0,i,0,j,0,k),value=pad)


def encode_window(padded, start, model, device):
    sl=tuple(slice(int(s),int(s)+96) for s in start)
    return model(padded[(slice(None),slice(None),*sl)].to(device))[0].float().cpu()


def nearest_stitch(native, model, device, step):
    from ctus.evaluation.ct_sliding_window import aligned_sliding_shape, descriptor_affines, valid_descriptor_centres
    overlap=overlap_for_step(step)
    grid=aligned_sliding_shape(native['ct'].shape[-3:],(96,)*3,overlap,8)
    assert grid['step_kji']==(step,)*3
    padded=padded_volume(native,grid)
    shape=tuple(math.ceil(s/8) for s in native['ct'].shape[-3:])
    best=torch.full(shape,float('inf')); output=None
    q=torch.arange(12,dtype=torch.float32)-5.5
    cost=q[:,None,None]**2+q[None,:,None]**2+q[None,None,:]**2
    for base in product(*(range(n) for n in grid['windows_per_axis'])):
        start=np.array(base)*step; low=start//8; high=np.minimum(low+12,shape)
        if np.any(high<=low): continue
        feature=encode_window(padded,start,model,device)
        if output is None: output=torch.empty((feature.shape[0],*shape),dtype=torch.float32)
        dest=tuple(slice(int(a),int(b)) for a,b in zip(low,high)); src=tuple(slice(0,int(b-a)) for a,b in zip(low,high))
        d=cost[src]; old=best[dest]; take=d<old
        old[take]=d[take]; output[(slice(None),*dest)][:,take]=feature[(slice(None),*src)][:,take]
    if output is None or not torch.isfinite(best).all(): raise RuntimeError('Incomplete CT descriptor coverage')
    va,wa=descriptor_affines(native['ct_affine_ijk_to_world'],8)
    return dict(ct_descriptors=output[None],descriptor_shape_kji=shape,ct_descriptor_to_world=wa,ct_descriptor_to_native_voxel_ijk=va,valid_descriptor_centres_kji=valid_descriptor_centres(tuple(native['ct'].shape[-3:][::-1]),shape,8),sliding_window_grid=grid)


def overlap_for_step(step):
    # MONAI truncates 96*(1-overlap); avoid floating-point rounding below 64.
    overlap=1-step/96
    while int(96*(1-overlap))<step: overlap=float(np.nextafter(overlap,0.))
    assert int(96*(1-overlap))==step
    return overlap


def flatten(out):
    from ctus.models.markova.markova_run_utils import numpy_apply_affine
    valid=out['valid_descriptor_centres_kji'].flatten(); ids=torch.where(valid)[0].numpy()
    kji=np.column_stack(np.unravel_index(ids,out['descriptor_shape_kji']))
    world=numpy_apply_affine(out['ct_descriptor_to_world'],kji[:,::-1])
    ct=out['ct_descriptors'].flatten(2).transpose(1,2)[0,valid].contiguous()
    return ct,world,ids


def window_diagnostic(native,out,model,device,patient,config,kidney_world,count):
    from ctus.models.markova.markova_run_utils import numpy_apply_affine
    grid=out['sliding_window_grid']; step=np.array(grid['step_kji']); shape=np.array(out['descriptor_shape_kji']); valid=out['valid_descriptor_centres_kji']; stitched=out['ct_descriptors'][0]
    padded=padded_volume(native,grid); affine=out['ct_descriptor_to_world']; tree=cKDTree(kidney_world) if len(kidney_world) else None
    # Prioritize pairs whose overlap is close to reference-projected kidney US cells.
    candidates=[]
    for axis in range(3):
        dims=list(grid['windows_per_axis']); dims[axis]-=1
        for base in np.ndindex(*dims):
            a=np.array(base)*step; b=a.copy(); b[axis]+=step[axis]
            lo=b//8; hi=np.minimum((a+96)//8,shape)
            if np.any(hi<=lo): continue
            center=numpy_apply_affine(affine,((lo+hi-1)/2)[::-1]); dist=tree.query(center)[0] if tree else 0.
            candidates.append((float(dist),tuple(a),tuple(b),axis))
    candidates.sort(); rng=np.random.default_rng(42)
    # Fixed mix of nearest overlap centres and uniformly sampled remaining pairs.
    near=candidates[:min((count+1)//2,len(candidates))]; rest=candidates[len(near):]
    random=[rest[i] for i in rng.choice(len(rest),min(count-len(near),len(rest)),replace=False)] if rest else []
    rows=[]
    for pair_id,(_,a,b,axis) in enumerate(near+random):
        a=np.array(a); b=np.array(b); lo=b//8; hi=np.minimum((a+96)//8,shape)
        coords=np.array(list(np.ndindex(*tuple(hi-lo))))+lo; coords=coords[valid[tuple(coords.T)].numpy()]
        if not len(coords): continue
        fa=encode_window(padded,a,model,device); fb=encode_window(padded,b,model,device)
        va=fa[(slice(None),*tuple((coords-a//8).T))].T; vb=fb[(slice(None),*tuple((coords-b//8).T))].T; vs=stitched[(slice(None),*tuple(coords.T))].T
        dist=tree.query(numpy_apply_affine(affine,coords[:,::-1]))[0] if tree else np.full(len(coords),np.inf)
        ab=F.cosine_similarity(va,vb); ast=F.cosine_similarity(va,vs); bst=F.cosine_similarity(vb,vs)
        for i,c in enumerate(coords):
            rows.append(dict(patient=patient,config=config,pair_id=pair_id,selection='near' if pair_id<len(near) else 'random',axis=axis,k=int(c[0]),j=int(c[1]),i=int(c[2]),kidney_anchor_distance_mm=float(dist[i]) if np.isfinite(dist[i]) else None,cosine_ab=float(ab[i]),cosine_a_stitched=float(ast[i]),cosine_b_stitched=float(bst[i]),l2_ab=float((va[i]-vb[i]).norm())))
    return rows


def training_patch_diagnostic(item, dataset, index, model, device, ct, world, tree, config):
    from ctus.models.markova.markova_run_utils import numpy_apply_affine
    sample=dataset[index]; starts=sample['metadata']['ct_patch_starts_ijk'].numpy(); patches=sample['inputs']['ct']; affine=sample['metadata']['ct_affine'].numpy()
    # Compare only exact centres as same-location; keep offset comparisons separate.
    rows=[]; anchor_tree=cKDTree(item['ref'][item['kidney']]) if item['kidney'].any() else None
    for p,start in enumerate(starts):
        feat=model(patches[p:p+1].to(device))[0].cpu().flatten(1).T
        coords=np.array(list(np.ndindex(12,12,12)))[:,::-1]*8+3.5+start
        pw=numpy_apply_affine(affine,coords); offset,ids=tree.query(pw); other=ct[ids]
        cos=F.cosine_similarity(feat,other).numpy(); l2=(feat-other).norm(dim=1).numpy()
        kd=anchor_tree.query(pw)[0] if anchor_tree else np.full(len(pw),np.inf)
        for j in range(len(pw)):
            rows.append(dict(sample=item['sample'],patient=item['patient'],kidney=item['kidney_id'],config=config,patch=p,patch_start_i=int(start[0]),patch_start_j=int(start[1]),patch_start_k=int(start[2]),stride8_aligned=bool(np.all(start%8==0)),stride16_aligned=bool(np.all(start%16==0)),nearest_offset_mm=float(offset[j]),exact_location=bool(offset[j]<1e-5),kidney_anchor_distance_mm=float(kd[j]) if np.isfinite(kd[j]) else None,cosine=float(cos[j]),l2=float(l2[j])))
    return rows


def main():
    from ctus.evaluation.evaluate_markova import load_models,load_blind_us
    from ctus.evaluation.ct_sliding_window import load_native_ct_volume,infer_ct_descriptor_volume
    from ctus.models.markova.markova_run_utils import load_verified_splits,select_evaluation_samples,numpy_apply_affine,us_descriptor_metric_points
    from ctus.data.pair import load_registration_pair
    from ctus.data.paired_dataset import MultiPatchRegistrationDataset
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/native_registration/markova_pose_aware_v1/best.pt'); p.add_argument('--output',type=Path,required=True); p.add_argument('--samples-per-kidney',type=int,default=1); p.add_argument('--chunk-size',type=int,default=2048); p.add_argument('--window-pairs',type=int,default=12); p.add_argument('--configs',nargs='+',choices=[c[0] for c in CONFIGS],default=[c[0] for c in CONFIGS]); a=p.parse_args()
    if a.samples_per_kidney<0 or a.chunk_size<1 or a.window_pairs<0: p.error('Invalid arguments')
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()): raise FileExistsError('Choose a fresh output directory')
    torch.set_num_threads(min(8,torch.get_num_threads())); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); generated=ROOT/'Data/Generated_US_2D'; trusted=ROOT/'Data/TRUSTED'
    splits,sha=load_verified_splits(generated,ROOT/'outputs/native_registration/patient_splits_seed42.json'); records=select_evaluation_samples(splits['val'],a.samples_per_kidney)
    ds=MultiPatchRegistrationDataset(records,generated,trusted); (um,cm,matcher),epoch=load_models(a.checkpoint,device,sha); alpha=float(matcher.sink_score.detach().cpu()); rows=[]; windows=[]; patches=[]; timings=[]
    with torch.inference_mode():
        for patient in sorted({r['patient_id'] for r in records}):
            native=load_native_ct_volume(trusted/'CT_DATA/CT_images'/f'{patient}_imgCT.nii.gz'); items=[]
            for index,r in enumerate(records):
                if r['patient_id']!=patient: continue
                path=generated/r['sample_path']; inp,shape,spacing,_=load_blind_us(path); feat=um(inp.to(device)); us=feat.flatten(2).transpose(1,2)[0]; local=us_descriptor_metric_points(feat.shape[-2:],shape,spacing); pair=load_registration_pair(path,trusted); ref=numpy_apply_affine(pair['reference_frame_to_ct_world'],local)
                h,w=feat.shape[-2:]; vv,uu=np.meshgrid(np.arange(h)*8+3,np.arange(w)*8+3,indexing='ij'); source=pair['us_inside_volume'].reshape(h,8,w,8).all(axis=(1,3)).ravel(); kidney=source & pair['us_mask_qc_only'][vv,uu].ravel()
                items.append(dict(index=index,sample=r['sample_path'],patient=patient,kidney_id=r['kidney_id'],us=us,ref=ref,kidney=kidney,source=source))
            kidney_world=np.concatenate([x['ref'][x['kidney']] for x in items]); baseline_ids=None; baseline_world=None
            for config,step,blend in CONFIGS:
                if config not in a.configs: continue
                print(f'{patient} | {config}: extracting CT',flush=True); start=time.perf_counter()
                if device.type=='cuda': torch.cuda.synchronize()
                out=infer_ct_descriptor_volume(native['ct'],native['ct_affine_ijk_to_world'],cm,overlap=overlap_for_step(step),sw_device=device) if blend=='gaussian' else nearest_stitch(native,cm,device,step)
                if device.type=='cuda': torch.cuda.synchronize()
                elapsed=time.perf_counter()-start; assert out['sliding_window_grid']['step_kji']==(step,)*3
                ct,world,global_ids=flatten(out); tree=cKDTree(world)
                if baseline_ids is None: baseline_ids=global_ids.copy(); baseline_world=world.copy()
                else:
                    if not np.array_equal(global_ids,baseline_ids) or not np.allclose(world,baseline_world,atol=1e-8,rtol=0): raise AssertionError('Candidate grid changed across configurations')
                timings.append(dict(patient=patient,config=config,step=step,overlap=overlap_for_step(step),blend=blend,ct_candidates=len(ct),windows=out['sliding_window_grid']['window_count'],extraction_seconds=elapsed))
                for item in items:
                    us=item['us']; ref=item['ref']; ids,scores,eligible,_=retrieve(us,ct,alpha,chunk=a.chunk_size,dual=True); stats,counts,_=audit_scores(us,ct,world,ref,alpha,a.chunk_size); dual=stats['dual']; margin=(dual['positive']['max']-torch.maximum(dual['near']['max'],dual['far']['max'])).cpu().numpy()
                    nearest=tree.query(ref)[0]
                    for group,mask in [('all_grid',np.ones(len(us),bool)),('kidney_valid',item['kidney']),('source_valid',item['source'])]:
                        met,_,_=metrics(ids,scores,eligible,world,ref,mask); m=margin[mask]; m=m[np.isfinite(m)]
                        rows.append(dict(sample=item['sample'],patient=patient,kidney=item['kidney_id'],config=config,group=group,grid_median_mm=float(np.median(nearest[mask])) if mask.any() else None,median_margin=float(np.median(m)) if len(m) else None,**met))
                    patches.extend(training_patch_diagnostic(item,ds,item['index'],cm,device,ct,world,tree,config))
                    print(f'  {item["sample"]}: complete',flush=True)
                if a.window_pairs: windows.extend(window_diagnostic(native,out,cm,device,patient,config,kidney_world,a.window_pairs))
                del ct,world,tree,out; gc.collect()
                if device.type=='cuda': torch.cuda.empty_cache()
                # Save intermediate results in case the long ablation is interrupted.
                for filename,data in [('per_sample.csv',rows),('window_consistency.csv',windows),('training_patch_consistency.csv',patches),('extraction_times.csv',timings)]: write_csv(a.output/filename,data)
            del native,items; gc.collect()
    results=[]
    for config,group in sorted({(r['config'],r['group']) for r in rows}):
        rr=[r for r in rows if r['config']==config and r['group']==group]; result=dict(config=config,group=group,frames=len(rr))
        for k in rr[0]:
            if k in ('sample','patient','kidney','config','group'): continue
            v=[r[k] for r in rr if r[k] is not None]; result[k]=float(np.mean(v)) if v else None
        results.append(result)
    consistency=[]; training=[]
    for config in a.configs:
        for region in ('all','near_kidney'):
            rr=[r for r in windows if r['config']==config and (region=='all' or (r['kidney_anchor_distance_mm'] is not None and r['kidney_anchor_distance_mm']<=10))]
            consistency.append(dict(config=config,region=region,n=len(rr),**{k:float(np.median([r[k] for r in rr])) if rr else None for k in ('cosine_ab','cosine_a_stitched','cosine_b_stitched','l2_ab')}))
            for exact in (True,False):
                rr=[r for r in patches if r['config']==config and r['exact_location']==exact and (region=='all' or (r['kidney_anchor_distance_mm'] is not None and r['kidney_anchor_distance_mm']<=10))]
                training.append(dict(config=config,region=region,exact_location=exact,n=len(rr),**{k:float(np.median([r[k] for r in rr])) if rr else None for k in ('cosine','l2','nearest_offset_mm')}))
    summary=dict(checkpoint=str(a.checkpoint),epoch=epoch,aggregation='mean per-frame retrieval statistics; pooled consistency medians',results=results,window_consistency=consistency,training_patch_consistency=training,extraction_times=timings,notes=['All global matching uses the identical CT coordinate grid and full US population.','Training patch and kidney-near window diagnostics use reference geometry only offline.','Nonaligned training centres are compared to nearest inference centre, not identical locations.','Training patch comparison uses positive two-patch dataset, not negative crop.','Overlap pairs are a mixture of near-kidney and random pairs; counts differ by overlap.'])
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)); print('Complete:',a.output,flush=True)

if __name__=='__main__': main()
