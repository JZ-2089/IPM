"""Independently check deposited records; no model is fitted by this script."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'work/results'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_repository import ensure_data


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify_manifest():
    path=ROOT/'MANIFEST.sha256'
    assert path.exists(), 'The full release asset and its manifest are required'
    rows=[line.split('  ',1) for line in path.read_text(encoding='utf-8').splitlines() if line]
    for expected,name in rows:
        p=ROOT/name
        assert p.is_file() and digest(p)==expected, f'Manifest mismatch: {name}'
    return {'files':len(rows),'all_sha256_match':True}


def data_check():
    p=pd.read_csv(ROOT/'data/fourchamber/parameters.csv')
    o=pd.read_csv(ROOT/'data/fourchamber/outputs.csv')
    assert p.shape==(407,45) and o.shape==(407,20)
    assert np.isfinite(p.to_numpy(float)).all() and np.isfinite(o.to_numpy(float)).all()
    return p,o,{'samples':407,'inputs':45,'outputs':20,'finite_numeric_cells':True,'row_alignment':'Released paired CSV order; no biological identifier column is supplied.'}


def forward():
    f=RESULTS/'extended_forward'
    ranks=pd.read_csv(f/'mi_ranks_by_fold.csv')
    assert len(ranks)==15*45 and ranks['unit'].nunique()==15
    assert not ranks.duplicated(['unit','input']).any()
    a=pd.read_csv(f/'cv_by_fold.csv')
    assert a['unit'].nunique()==15 and len(a)==15*25
    hypers=pd.read_csv(f/'gp_hyperparameters.csv')
    assert len(hypers)>0
    x=pd.read_csv(RESULTS/'extval/gp/oof_predictions.csv')
    assert len(x)==407*20*3 and not x.duplicated(['repeat','case_id','output']).any()
    assert x.output.nunique()==20 and x.case_id.nunique()==407
    stored=pd.read_csv(RESULTS/'extval/gp/cv_fold_metrics.csv').set_index(['repeat','fold','output'])
    maximum=0.
    for key,g in x.groupby(['repeat','fold','output']):
        e=g.y_pred.to_numpy()-g.y_true.to_numpy()
        vals={'rmse':np.sqrt(np.mean(e*e)),'mae':np.mean(abs(e)),'r2':1-np.sum(e*e)/np.sum((g.y_true-g.y_true.mean())**2)}
        for metric,value in vals.items():maximum=max(maximum,abs(float(value)-stored.loc[key,metric]))
    assert maximum<1e-10
    return {'outer_folds':15,'mi_records':len(ranks),'twenty_output_predictions':len(x),'maximum_recomputed_metric_error':maximum}


def model3():
    f=RESULTS/'model3_fivefold'
    n=0;seen=[];loss=0.
    for fold in range(5):
        a=pd.read_csv(f/'baseline'/f'fold_{fold}'/'test_predictions.csv')
        b=pd.read_csv(f/'physics'/f'fold_{fold}'/'test_predictions.csv')
        cols=[c for c in a if c.startswith('predicted::')]
        assert len(cols)==20 and a.row_index.tolist()==b.row_index.tolist()
        assert np.array_equal(a[cols].to_numpy(),b[cols].to_numpy())
        n+=a[cols].size;seen+=a.row_index.tolist()
        h=pd.read_csv(f/'physics'/f'fold_{fold}'/'training_history.csv')
        loss=max(loss,float(h[['train_physics_loss','validation_physics_loss']].to_numpy().max()))
    assert n==8140 and len(set(seen))==407 and loss==0.
    metrics=pd.read_csv(f/'fold_summary.csv')
    assert len(metrics)==10 and (metrics[[c for c in metrics if c.endswith('_violation_rate')]].to_numpy()==0).all()
    return {'scalar_predictions_compared':n,'unique_cases':407,'baseline_physics_identical':True,'maximum_physics_loss':loss,'all_implemented_constraint_violation_rates':0.}


def annulus():
    f=RESULTS/'annulus_fd/paper'
    fits=pd.read_csv(f/'fit_metrics.csv');draws=pd.read_csv(f/'draw_metrics.csv')
    assert draws.draw.nunique()==10 and len(fits)==120
    neural=fits[fits.model.isin(['data_bc','smoothness','equilibrium'])]
    assert neural.groupby(['draw','model']).size().eq(3).all()
    return {'independent_observation_draws':10,'initializations_per_neural_variant':3,'evaluated_fields':len(fits)}


def joint(p):
    folder=RESULTS/'extval/joint'
    meta=json.loads((folder/'fit_metadata.json').read_text())
    expected=set(meta['test_source_rows']);assert len(expected)==82
    output=[]
    for directory in sorted(folder.glob('evaluation_*')):
        path=directory/'case_draw_results.csv.gz'
        if not path.exists():continue
        cases=pd.read_csv(path)
        assert len(cases)==82*6*321 and cases.case.nunique()==82
        assert set(cases.case)==expected and not cases.duplicated(['strategy','noise_frac','draw','case']).any()
        assert cases.groupby(['strategy','noise_frac','draw']).size().eq(82).all()
        assert np.array_equal(cases.truth_av.to_numpy(),p.loc[cases.case,'a,v'].to_numpy())
        for parameter in ['av','loading']:
            keep=cases[parameter+'_mean'].notna()
            z=cases.loc[keep]
            assert np.isfinite(z[[parameter+'_mean',parameter+'_lower95',parameter+'_upper95']]).all().all()
            assert (z[parameter+'_lower95']<=z[parameter+'_upper95']).all()
            actual=(z[parameter+'_lower95']<=z['truth_'+parameter])&(z['truth_'+parameter]<=z[parameter+'_upper95'])
            assert np.array_equal(actual,z[parameter+'_coverage95'])
        output.append({'evaluation':directory.name,'case_draw_strategy_rows':len(cases),'cases':82})
    assert len(output)==4
    return output


def propagation():
    f=RESULTS/'extval/gp'
    n=0
    for chunk in pd.read_csv(f/'propagation_case_draw_output.csv.gz',chunksize=100000):
        assert np.isfinite(chunk[['y_true','y_pred','y_std','lower95','upper95']]).all().all()
        assert (chunk.lower95<=chunk.upper95).all()
        assert np.array_equal(chunk.covered95,(chunk.lower95<=chunk.y_true)&(chunk.y_true<=chunk.upper95))
        n+=len(chunk)
    b=pd.read_csv(f/'propagation_case_draw_inverse.csv.gz')
    assert n==82*321*20*2 and len(b)==82*321*2 and b.case_id.nunique()==82
    return {'output_case_draw_rows':n,'inverse_case_draw_rows':len(b),'cases':82,'conditioning_output':'EDV,lv; excluded from primary macro19 result'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Also scan every compressed joint and propagation case/draw record.')
    parser.add_argument('--skip-manifest',action='store_true',help='For a regenerated working copy with deliberately changed outputs.')
    args=parser.parse_args();start=time.perf_counter()
    if not (RESULTS/'extval/gp/oof_predictions.csv').exists():
        raise SystemExit('The readable main branch is a source/small-table subset. Download and extract the complete v10-data-code release asset before saved-result verification.')
    ensure_data()
    report={'status':'PASS','model_fits_run':0}
    if not args.skip_manifest:report['manifest']=verify_manifest()
    p,o,report['dataset']=data_check()
    report.update(forward=forward(),model3=model3(),annulus=annulus())
    inverse=pd.read_csv(RESULTS/'reviewer_inverse/inverse_robustness_by_case.csv')
    assert inverse['case'].nunique()==82
    report['original_inverse_unique_cases']=82
    if args.full:report.update(joint=joint(p),propagation=propagation())
    report['elapsed_seconds']=time.perf_counter()-start
    out=RESULTS/'repository_validation';out.mkdir(exist_ok=True)
    (out/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
