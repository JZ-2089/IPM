"""Retain the dense-grid check records after the completed propagation run."""
import datetime
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import run_harmonized_gp as m

HERE=Path(__file__).resolve().parent


def main():
    started=time.perf_counter()
    log=[]
    def emit(text):
        log.append(text);print(text,flush=True)
    bundle=joblib.load(HERE/'fixed_split_models.joblib')
    p,o,x,y=m.load_data(m.DEFAULT_DATA)
    m.validate_fixed_bundle(bundle,p,o,x,y)
    noise=np.load(HERE/'paired_observation_noise_standard_normals.npy')
    outputs=[];inverse=[];diagnostics=[]
    for prior in ['training_percentile','training_range']:
        for ci,case in enumerate(bundle['test_cases']):
            a,b,c=m.case_propagation(ci,int(case),bundle,prior,800,noise,
                draw_mode='convergence' if ci<8 else 'zero')
            outputs.append(a);inverse.append(b);diagnostics.append(c)
            if ci%20==0:emit(f'Dense export {prior} {ci+1}/82 {time.perf_counter()-started:.2f}s')
    output=pd.concat(outputs,ignore_index=True)
    inv=pd.concat(inverse,ignore_index=True)
    diag=pd.concat(diagnostics,ignore_index=True)
    output.to_csv(HERE/'grid800_checked_case_draw_output.csv.gz',index=False,compression='gzip')
    inv.to_csv(HERE/'grid800_checked_case_draw_inverse.csv.gz',index=False,compression='gzip')
    diag.to_csv(HERE/'mixture_quantile_diagnostics_800.csv',index=False)
    emit(f'Complete: {len(output)} output records, {len(inv)} inverse records; maxCDFresidual={diag.max_quantile_cdf_residual.max():.15g}')
    (HERE/'dense_export.log').write_text('\n'.join(log)+'\n',encoding='utf-8')
    record=dict(stage='export_dense_check_records',command=[sys.executable,'-X','utf8',str(Path(__file__).resolve())],
        exit_code=0,elapsed_seconds=time.perf_counter()-started,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_refits=0)
    (HERE/'additional_commands.json').write_text(json.dumps([
        dict(stage='first_record_validator',command=[sys.executable,'-X','utf8',str(HERE/'validate_artifacts.py')],
             exit_code=1,reason='Optional dense-grid diagnostic CSV had not yet been retained; no scientific fit failure.'),record],indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
