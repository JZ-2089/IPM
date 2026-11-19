"""Run each harmonized stage with explicit commands, exits and thread limits."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def append_history(records):
    """Append previously unseen commands without replacing an earlier audit trail."""
    target=HERE/'command_history.jsonl'
    existing=[json.loads(line) for line in target.read_text(encoding='utf-8').splitlines() if line.strip()] if target.exists() else []
    seen={(record.get('stage'),record.get('started_utc')) for record in existing}
    with target.open('a',encoding='utf-8') as output:
        for record in records:
            key=(record.get('stage'),record.get('started_utc'))
            if key not in seen:
                output.write(json.dumps(record)+'\n');seen.add(key)


def preserve_previous_run():
    target=HERE/'commands.json'
    if not target.exists():return
    records=json.loads(target.read_text(encoding='utf-8'))
    append_history(records)
    archive=HERE/'run_history'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive.mkdir(parents=True)
    shutil.copy2(target,archive/'commands.json')
    for name in ['fixed.log','cv.log','propagation.log','protocol.json','versions.json']:
        source=HERE/name
        if source.exists():shutil.copy2(source,archive/name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=2,help='Parallel output fits; BLAS threads remain one per process.')
    args=parser.parse_args()
    if args.jobs<1:parser.error('--jobs must be a positive integer')
    preserve_previous_run()
    env=os.environ.copy()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[name]='1'
    env['PYTHONUTF8']='1'
    temporary=HERE/'joblib_tmp';temporary.mkdir(exist_ok=True)
    env['JOBLIB_TEMP_FOLDER']=str(temporary)
    commands=[]
    for stage in ['fixed','cv','propagation']:
        command=[sys.executable,'-X','utf8',str(HERE/'run_harmonized_gp.py'),'--stage',stage,'--jobs',str(args.jobs),'--grid','400']
        started=time.perf_counter()
        record=dict(stage=stage,command=command,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    source_sha256=hashlib.sha256((HERE/'run_harmonized_gp.py').read_bytes()).hexdigest())
        env['GP_FIXED_FIT_COMMAND_SOURCE_SHA256']=record['source_sha256']
        env['GP_FIXED_FIT_COMMAND_STARTED_UTC']=record['started_utc']
        log=HERE/f'{stage}.log'
        print('START',stage,record['started_utc'],flush=True)
        with log.open('w',encoding='utf-8') as output:
            process=subprocess.Popen(command,cwd=HERE,env=env,text=True,encoding='utf-8',
                                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in process.stdout:
                output.write(line);output.flush()
                print(line,end='',flush=True)
            exit_code=process.wait()
        record.update(exit_code=exit_code,elapsed_seconds=time.perf_counter()-started,
                      completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        commands.append(record)
        append_history([record])
        (HERE/'commands.json').write_text(json.dumps(commands,indent=2)+'\n',encoding='utf-8')
        print('END',stage,'exit',exit_code,'seconds',record['elapsed_seconds'],flush=True)
        if exit_code:
            raise SystemExit(exit_code)


if __name__=='__main__':main()
