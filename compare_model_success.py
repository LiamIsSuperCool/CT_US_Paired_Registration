"""Evaluate saved CT/US checkpoints on train and validation, then plot success.
Run from the repository or specify --root. Uses the existing evaluate_markova.py.
No pandas required. Matplotlib is optional (needed only for plotting).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

MODELS = [
    ('markova_baseline_v1', 'Baseline'),
    ('markova_two_patch_v1', 'Two patches'),
    ('markova_global_negatives_v1', 'Global negatives'),
    ('markova_hard_negatives_v1', 'Hard negatives'),
    ('markova_multiscale_context_v1', 'Multiscale context'),
    ('markova_pose_aware_v1', 'Pose-aware'),
]
THRESHOLDS = [(25, 25), (15, 20), (10, 10)]


def score(csv_path, split, expected_count):
    with csv_path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected_count or len({r['sample_path'] for r in rows}) != expected_count:
        raise ValueError(f'{csv_path}: expected {expected_count} unique rows, got {len(rows)}')
    counts = {f'{a}deg_{b}mm': 0 for a,b in THRESHOLDS}
    returned = 0
    for r in rows:
        if r['split'] != split:
            raise ValueError(f'Wrong split in {csv_path}')
        if r['pose_success'].strip().lower() not in ('true','false','1','0'):
            raise ValueError(f"Invalid pose_success: {r['pose_success']}")
        if r['pose_success'].strip().lower() in ('false','0'):
            continue
        returned += 1
        rot, center = float(r['rotation_error_deg']), float(r['center_error_mm'])
        if not all(math.isfinite(v) and v >= 0 for v in (rot, center)):
            raise ValueError(f'Invalid pose error for {r["sample_path"]}')
        for a,b in THRESHOLDS:
            counts[f'{a}deg_{b}mm'] += int(rot < a and center < b)
    result = dict(split=split, frames=len(rows), patients=len({r['patient_id'] for r in rows}),
                  kidneys=len({r['kidney_id'] for r in rows}), poses_returned=returned)
    for key, count in counts.items():
        result[f'success_{key}_count'] = count
        result[f'success_{key}_pct'] = 100 * count / len(rows)
    return result


def plot(rows, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib is not installed. CSV results are complete. Install matplotlib and rerun with --plot-only.')
        return
    lookup = {(r['model'],r['split']):r for r in rows}
    models = [(m,label) for m,label in MODELS if all((m,s) in lookup for s in ('train','val'))]
    if len(models) != len(MODELS):
        raise ValueError('Cannot plot a complete comparison: missing model/split results.')
    fig, ax = plt.subplots(figsize=(11,5.6))
    x = list(range(len(models))); w = 0.36
    for i, (split,label) in enumerate([('train','Training kidneys'),('val','Held-out kidneys (validation)')]):
        vals = [float(lookup[m,split]['success_25deg_25mm_pct']) for m,_ in models]
        bars = ax.bar([j+(i-.5)*w for j in x], vals, w, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in vals], padding=3, fontsize=10)
    ax.set_xticks(x, [label.replace(' ', '\n', 1) for _,label in models])
    ax.set_ylabel('Single frames within 25° and 25 mm (%)')
    ax.set_title('Global registration initialization on training and held-out kidneys')
    ax.set_ylim(0,110); ax.set_yticks(range(0,101,20))
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.15), ncol=2, frameon=False)
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(output/'model_success_25deg_25mm.png', dpi=300, bbox_inches='tight')
    fig.savefig(output/'model_success_25deg_25mm.svg', bbox_inches='tight')
    plt.close(fig)
    print('Saved PNG and SVG graphs in', output)


def find_root(path):
    path = path.resolve()
    for p in (path, *path.parents):
        if (p/'src/ctus/evaluation/evaluate_markova.py').is_file(): return p
    raise FileNotFoundError('Cannot locate repository. Pass --root with your repository path.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--checkpoint-name', choices=('best.pt','latest.pt'), default='best.pt')
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    root = find_root(args.root)
    base = root/'outputs/native_registration'
    output = (args.output or base/f'model_success_comparison_{args.checkpoint_name[:-3]}').resolve()
    output.mkdir(parents=True,exist_ok=True)
    csv_path = output/'model_success_rates.csv'
    if args.plot_only:
        with csv_path.open(newline='',encoding='utf-8-sig') as f: plot(list(csv.DictReader(f)),output)
        return
    evaluator = root/'src/ctus/evaluation/evaluate_markova.py'
    splits = json.loads((base/'patient_splits_seed42.json').read_text(encoding='utf-8-sig'))
    counts = splits['sample_counts']
    checkpoints = {m:base/m/args.checkpoint_name for m,_ in MODELS}
    missing = [str(v) for v in checkpoints.values() if not v.is_file()]
    if missing: raise FileNotFoundError('Missing checkpoints:\n'+'\n'.join(missing))
    rows=[]
    for model,label in MODELS:
        ckpt=checkpoints[model]
        ckpt_hash=hashlib.sha256(ckpt.read_bytes()).hexdigest()
        for split in ('train','val'):
            job=output/model/split
            settings={'checkpoint':str(ckpt),'checkpoint_sha256':ckpt_hash,
                      'evaluator_sha256':hashlib.sha256(evaluator.read_bytes()).hexdigest(),
                      'split_manifest_sha256':splits['manifest_sha256'], 'split':split,
                      'frames':counts[split], 'samples_per_kidney':0,'max_correspondences':192,
                      'filter_mode':'none','match_topk':1,'chunk_size':2048,
                      'ransac_iterations':2500,'ransac_threshold_mm':10.0,'seed':42}
            marker=job/'completed_settings.json'
            if marker.is_file() and json.loads(marker.read_text()) == settings:
                print(f'Reusing completed {model} | {split}',flush=True)
            else:
                # Preserve partial or stale outputs, never silently overwrite them.
                if job.exists():
                    n=1
                    while job.with_name(f'{split}_previous_{n}').exists(): n+=1
                    job.rename(job.with_name(f'{split}_previous_{n}'))
                job.parent.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,'-u',str(evaluator),'--checkpoint',str(ckpt),'--split',split,
                     '--samples-per-kidney','0','--max-correspondences','192','--filter-mode','none',
                     '--match-topk','1','--chunk-size','2048','--ransac-iterations','2500',
                     '--ransac-threshold-mm','10','--seed','42','--output',str(job)]
                print(f'Running {model} | {split} | {counts[split]} frames',flush=True)
                log_path=job.parent/f'{split}.log'
                with log_path.open('w',encoding='utf-8') as log:
                    proc=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          text=True,encoding='utf-8',errors='replace')
                    for line in proc.stdout:
                        log.write(line); log.flush()
                        if line.startswith(('CT ','Checkpoint epoch','Traceback','EVALUATION COMPLETE')):
                            print(line.rstrip(),flush=True)
                    rc=proc.wait()
                if rc: raise RuntimeError(f'Evaluator failed ({rc}). See {log_path}')
                # Check actual output before marking it reusable.
                score(job/'per_sample.csv',split,counts[split])
                marker.write_text(json.dumps(settings,indent=2),encoding='utf-8')
            metrics=score(job/'per_sample.csv',split,counts[split])
            summary=json.loads((job/'summary.json').read_text(encoding='utf-8'))
            row={'model':model,'label':label,'checkpoint':args.checkpoint_name,
                 'checkpoint_epoch':summary['checkpoint_epoch'],**metrics}
            rows.append(row)
            print(f"{label} | {split}: {row['success_25deg_25mm_count']}/{row['frames']} = {row['success_25deg_25mm_pct']:.2f}%",flush=True)
            with csv_path.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plot(rows,output)
    print('Results:',csv_path,flush=True)

if __name__=='__main__': main()
