"""Plan or execute the manuscript experiments in a fresh repository-local folder."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def commands(jobs):
    r='work/results'
    return [
        ['scripts/prepare_repository.py'],
        ['scripts/verify_and_plot_fourchamber_gpe_dataset.py','--data-dir',r+'/_runtime/data','--target-output','EDV,lv','--json-out',r+'/verification_report.json'],
        ['scripts/exp_revision_realdata.py','--data',r+'/_runtime/data/fourchamber','--out',r+'/revision_forward_cv','--target','EDV,lv','--invert-param','a,v','--quick','--skip-b','--jobs',str(jobs)],
        ['scripts/exp_revision_realdata.py','--data',r+'/_runtime/data/fourchamber','--out',r+'/inverse_82','--target','EDV,lv','--invert-param','a,v','--restarts','0','--skip-a','--jobs','1'],
        ['scripts/train_physics_informed_fourchamber_surrogate.py','--source',r+'/_runtime/data','--outdir',r+'/model3_fivefold','--mode','both','--all-folds','--folds','5','--epochs','300','--warmup-epochs','40','--ramp-epochs','80','--lambda-physics','0.10','--patience','60','--seed','7','--device','cpu'],
        [r+'/forward_review.py','--data',r+'/_runtime/data/fourchamber','--out',r+'/extended_forward','--repeats','3','--restarts','3','--jobs',str(jobs)],
        [r+'/audit_forward_review.py',r+'/extended_forward'],
        [r+'/reviewer_inverse/run_inverse_robustness.py'],
        [r+'/reviewer_revision/inverse_restart_check.py'],
        [r+'/risk_threshold/run_threshold_analysis.py'],
        [r+'/risk_threshold/audit_threshold_analysis.py'],
        [r+'/annulus_fd/run_annulus_fd.py','--draws','10','--inits','3','--epochs','800','--jobs',str(jobs),'--output',r+'/annulus_fd/paper'],
        [r+'/annulus_fd/verify_and_plot_results.py'],
        [r+'/extval/gp/run_logged.py','--jobs',str(jobs)],
        [r+'/extval/joint/corrected_joint.py','--stage','all'],
        [r+'/extval/domain/run_corrected_domain.py','--mode','all','--jobs',str(jobs)],
        [r+'/extval/audit_canonical.py'],
        [r+'/extval/gp/validate_artifacts.py'],
        [r+'/extval/joint/independent_audit.py'],
        [r+'/extval/domain/verify_corrected_domain.py'],
        [r+'/extval/independent_review.py'],
    ]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--out',type=Path,default=ROOT/'work/results/reproduction')
    parser.add_argument('--run',action='store_true',help='Execute the displayed plan; otherwise only print it.')
    args=parser.parse_args()
    assert 1<=args.jobs<=8
    target=args.out.resolve()
    assert target.is_relative_to((ROOT/'work/results').resolve()), 'Reproduction outputs must stay under work/results'
    plan=commands(args.jobs)
    print(json.dumps({'output_directory':str(target),'python':sys.executable,'commands':plan,'execute':args.run},indent=2))
    if not args.run:return
    if target.exists():raise SystemExit('Use a new --out directory; existing evidence is never overwritten.')
    target.mkdir(parents=True)
    files=[p for p in ROOT.rglob('*.py') if not any(q in ('_runtime','__pycache__','reproduction','.git') for q in p.relative_to(ROOT).parts)]
    for source in files:
        relative=source.relative_to(ROOT)
        if target.is_relative_to(source):continue
        destination=target/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    for source in (ROOT/'data/fourchamber').glob('*.csv'):
        destination=target/'data/fourchamber'/source.name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    shutil.copy2(ROOT/'data/fourchamber.tar.xz',target/'data/fourchamber.tar.xz')
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
    env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONUTF8']='1'
    logs=target/'work/results/command_logs';logs.mkdir(parents=True)
    ledger=logs/'commands.jsonl'
    for i,arguments in enumerate(plan):
        command=[sys.executable,'-B',*arguments];started=time.time()
        with (logs/f'{i:02}_{Path(arguments[0]).stem}.log').open('w',encoding='utf-8') as output:
            result=subprocess.run(command,cwd=target,env=env,stdout=output,stderr=subprocess.STDOUT)
        record={'index':i,'argv':command,'working_directory':'.','started_unix':started,'elapsed_seconds':time.time()-started,'exit_code':result.returncode}
        with ledger.open('a',encoding='utf-8') as output:output.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
