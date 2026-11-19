"""Independent post-run checks, using saved records rather than run summaries."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.special import ndtr, logsumexp
from sklearn.covariance import LedoitWolf
import joblib

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parent
P=pd.read_csv(RESULTS/'_runtime/data/fourchamber/parameters.csv')
Y=pd.read_csv(RESULTS/'_runtime/data/fourchamber/outputs.csv')
X=P.to_numpy(float)

def score(truth,pred,low,high):
    error=pred-truth
    return dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                r2=float(1-np.sum(error**2)/np.sum((truth-truth.mean())**2)),
                coverage95=float(np.mean((low<=truth)&(truth<=high))),mean_width95=float(np.mean(high-low)))

def forward():
    folder=HERE/'gp'
    a=pd.read_csv(folder/'oof_predictions.csv')
    assert len(a)==24420 and not a.duplicated(['repeat','fold','case_id','output']).any()
    assert a.case_id.nunique()==407 and a.output.nunique()==20
    assert np.isfinite(a[['y_true','y_pred','y_std','train_y_sd']]).all().all()
    assert (a.y_std>0).all()
    for (repeat,output),g in a.groupby(['repeat','output']):
        assert sorted(g.case_id)==list(range(407))
        np.testing.assert_array_equal(g.y_true.to_numpy(),Y.loc[g.case_id,output].to_numpy())
    splits=json.loads((folder/'splits.json').read_text())['folds']
    for s in splits:
        tr,te=s['train_cases'],s['test_cases']
        assert not set(tr)&set(te) and sorted(tr+te)==list(range(407))
        g=a[(a.repeat==s['repeat'])&(a.fold==s['fold'])]
        assert set(g.case_id)==set(te)
        for output,h in g.groupby('output'):
            np.testing.assert_allclose(h.train_y_sd,Y.loc[tr,output].std(ddof=0),rtol=1e-13)
    saved=pd.read_csv(folder/'cv_fold_metrics.csv').set_index(['repeat','fold','output'])
    max_diff=0.
    for key,g in a.groupby(['repeat','fold','output']):
        expected=score(g.y_true.to_numpy(),g.y_pred.to_numpy(),g.y_pred.to_numpy()-1.959963984540054*g.y_std.to_numpy(),g.y_pred.to_numpy()+1.959963984540054*g.y_std.to_numpy())
        for k,v in expected.items():
            max_diff=max(max_diff,abs(v-saved.loc[key,k]))
            assert np.isclose(v,saved.loc[key,k],rtol=1e-10,atol=1e-10)
    old=pd.read_csv(RESULTS/'extended_forward/held_out_predictions.csv')
    old=old[(old.k==45)&old.model.str.startswith('GP-iso')]
    new=a[a.output=='EDV,lv'].merge(old,left_on=['repeat','fold','case_id'],right_on=['rep','fold','case'])
    assert len(new)==1221
    mean_delta=float(abs(new.y_pred-new['mean']).max())
    sd_delta=float(abs(new.y_std-new.sd).max())
    assert mean_delta<1e-3 and sd_delta<1e-3
    return dict(status='PASS',records=len(a),fold_output_metric_groups=len(saved),
                maximum_metric_difference=max_diff,v5_full45_isotropic_comparison_rows=len(new),
                max_v5_mean_difference_mL=mean_delta,max_v5_sd_difference_mL=sd_delta)

def density_quantiles(axis,mass):
    cell=np.empty(len(axis))
    cell[0]=(axis[1]-axis[0])/2;cell[-1]=(axis[-1]-axis[-2])/2
    cell[1:-1]=(axis[2:]-axis[:-2])/2
    density=mass/cell
    cumulative=cumulative_trapezoid(density,axis,initial=0)
    out=[]
    for q in (.025,.975):
        target=q*cumulative[-1]
        index=min(max(int(np.searchsorted(cumulative,target)-1),0),len(axis)-2)
        h=axis[index+1]-axis[index]
        p=density[index];s=(density[index+1]-p)/h
        residual=target-cumulative[index]
        root=brentq(lambda z:p*z+.5*s*z*z-residual,0,h,xtol=1e-14)
        out.append(axis[index]+root)
    return out

def joint():
    folder=HERE/'joint'
    meta=json.loads((folder/'fit_metadata.json').read_text())
    tr,te=meta['train_source_rows'],meta['test_source_rows']
    canonical=pd.read_csv(RESULTS/'reviewer_inverse/inverse_robustness_by_case.csv')
    assert set(te)==set(canonical['case']) and len(tr)==325 and len(te)==82
    assert not set(tr)&set(te)
    for split in meta['inner_splits']:
        itr=split['train_source_rows'];iva=split['validation_source_rows']
        assert not set(itr)&set(iva) and set(itr+iva)==set(tr)
        assert not set(itr+iva)&set(te)
        np.testing.assert_allclose(split['scaler_mean'],X[itr].mean(axis=0),rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(split['scaler_scale'],X[itr].std(axis=0),rtol=1e-13,atol=1e-13)
    oof=pd.read_csv(folder/'nested_oof_residuals.csv')
    assert len(oof)==325*8 and set(oof['case'])==set(tr)
    r=oof.pivot(index='case',columns='output',values='residual')[meta['output_names']].to_numpy()
    standardized=(r-r.mean(axis=0))/r.std(axis=0,ddof=1)
    cov=LedoitWolf().fit(standardized).covariance_
    corr=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
    saved_corr=pd.read_csv(folder/'residual_correlation.csv',index_col=0).to_numpy()
    corr_delta=float(np.max(abs(corr-saved_corr)))
    assert corr_delta<1e-12
    candidates=[p for p in folder.glob('evaluation_training_range_*') if (p/'completed.json').exists()]
    folder=max(candidates,key=lambda p:int(p.name.rsplit('_',1)[1]))
    primary_grid=int(folder.name.rsplit('_',1)[1])
    a=pd.read_csv(folder/'case_draw_results.csv')
    assert len(a)==82*6*321 and not a.duplicated(['case','strategy','noise_frac','draw']).any()
    assert set(a['case'])==set(te)
    for n in ('av','loading'):
        g=a[a[n+'_mean'].notna()]
        assert np.isfinite(g[[n+'_mean',n+'_lower95',n+'_upper95']]).all().all()
        assert (g[n+'_lower95']<=g[n+'_upper95']).all()
        np.testing.assert_allclose(g[n+'_width95'],g[n+'_upper95']-g[n+'_lower95'],rtol=1e-12)
        expected=(g[n+'_lower95']<=g['truth_'+n])&(g['truth_'+n]<=g[n+'_upper95'])
        assert np.array_equal(expected.to_numpy(),g[n+'_coverage95'].to_numpy(dtype=bool))
    saved=pd.read_csv(folder/'condition_summary.csv').set_index(['strategy','noise_frac'])
    max_metric=0.
    for key,g in a.groupby(['strategy','noise_frac']):
        assert g['case'].nunique()==82
        for n in ('av','loading'):
            h=g[g[n+'_mean'].notna()]
            if h.empty:continue
            values={n+'_mae_mean':np.mean(abs(h[n+'_mean']-h['truth_'+n])),
                    n+'_coverage95_mean':h[n+'_coverage95'].astype(bool).mean(),
                    n+'_mean_width95_mean':h[n+'_width95'].mean()}
            for k,v in values.items():
                max_metric=max(max_metric,abs(v-saved.loc[key,k]))
                assert np.isclose(v,saved.loc[key,k],rtol=1e-12,atol=1e-12)
    endpoint_delta=mean_delta=0.
    with np.load(folder/'zero_noise_posterior_masses.npz') as z:
        posterior_cases=z['cases'];strategies=z['joint_strategies']
        posterior_mass=z['joint'];axis_av=z['av_axis'];axis_load=z['load_axis']
        for i,case in enumerate(posterior_cases):
            for si,strategy in enumerate(strategies):
                mass=posterior_mass[i,si]
                assert abs(mass.sum()-1)<1e-10
                row=a[(a['case']==case)&(a.strategy==strategy)&(a.noise_frac==0)].iloc[0]
                for name,axis,marginal in [('av',axis_av,mass.sum(axis=1)),('loading',axis_load,mass.sum(axis=0))]:
                    bounds=density_quantiles(axis,marginal)
                    endpoint_delta=max(endpoint_delta,float(max(abs(np.asarray(bounds)-[row[name+'_lower95'],row[name+'_upper95']]))))
                    mean_delta=max(mean_delta,float(abs(marginal@axis-row[name+'_mean'])))
    assert endpoint_delta<1e-10 and mean_delta<1e-10
    # Draws are averaged WITHIN each case before resampling the82 independent rows.
    # These intervals condition on this fixed training set and its estimated R.
    rng=np.random.default_rng(49137)
    indices=rng.integers(0,82,size=(5000,82))
    bootstrap=[]
    for nf,g in a.groupby('noise_frac'):
        g=g.copy();g['av_absolute_error']=abs(g.av_mean-g.truth_av)
        averaged=g.groupby(['case','strategy'])[['av_absolute_error','av_width95']].mean()
        reference=averaged.xs('EDV uncertain loading',level='strategy').sort_index()
        for strategy in ('LV4 independent','LV4 correlation-aware','BiV8 independent','BiV8 correlation-aware'):
            candidate=averaged.xs(strategy,level='strategy').sort_index()
            assert candidate.index.equals(reference.index) and len(candidate)==82
            row=dict(noise_frac=float(nf),strategy=strategy,reference='EDV uncertain loading',
                     independent_cases=82,noise_draws_per_case=1 if nf==0 else 64,
                     paired_case_bootstrap_replicates=5000,grid=primary_grid)
            for name,column in [('mae','av_absolute_error'),('interval_width','av_width95')]:
                r=reference[column].to_numpy();c=candidate[column].to_numpy()
                ratios=1-c[indices].mean(axis=1)/r[indices].mean(axis=1)
                row[name+'_reduction_fraction']=float(1-c.mean()/r.mean())
                row[name+'_reduction_case_ci025']=float(np.quantile(ratios,.025))
                row[name+'_reduction_case_ci975']=float(np.quantile(ratios,.975))
            bootstrap.append(row)
    pd.DataFrame(bootstrap).to_csv(HERE/'paired_case_bootstrap_joint.csv',index=False)
    return dict(status='PASS',records=len(a),primary_training_range_grid=primary_grid,inner_scaler_checks=5,residual_correlation_difference=corr_delta,
                max_summary_metric_difference=max_metric,independent_zero_noise_marginals=82*5*2,
                max_marginal_endpoint_difference=endpoint_delta,max_marginal_mean_difference=mean_delta,
                fixed_test_cases_identical_to_v5=True,paired_bootstrap_cases=82,paired_bootstrap_replicates=5000,
                bootstrap_scope='Resample82cases after within-case noise averaging; conditional on fixed training fit, estimated residual correlation, and empirical priors.')

def propagation():
    folder=HERE/'gp'
    a=pd.read_csv(folder/'propagation_case_draw_output.csv.gz')
    b=pd.read_csv(folder/'propagation_case_draw_inverse.csv.gz')
    bundle=joblib.load(folder/'fixed_split_models.joblib')
    assert len(a)==82*321*20*2 and len(b)==82*321*2
    assert not a.duplicated(['prior','case_id','noise_frac','draw','output']).any()
    assert not b.duplicated(['prior','case_id','noise_frac','draw']).any()
    assert np.isfinite(a[['y_true','y_pred','y_std','lower95','upper95']]).all().all()
    assert (a.lower95<=a.upper95).all()
    assert np.array_equal(a.covered95.to_numpy(),((a.lower95<=a.y_true)&(a.y_true<=a.upper95)).to_numpy())
    for output,g in a.groupby('output'):
        np.testing.assert_allclose(g.y_true,Y.loc[g.case_id,output],rtol=0,atol=1e-12)
    tr=bundle['train_cases'];te=bundle['test_cases'];j=list(P.columns).index('a,v')
    assert set(b.case_id)==set(te)
    canonical=pd.read_csv(RESULTS/'reviewer_inverse/inverse_robustness_by_case.csv')
    assert set(te)==set(canonical['case'])
    for prior,g in b.groupby('prior'):
        limits=np.quantile(X[tr,j],[.01,.99]) if prior=='training_percentile' else [X[tr,j].min(),X[tr,j].max()]
        np.testing.assert_allclose(g.prior_low,limits[0],atol=1e-14)
        np.testing.assert_allclose(g.prior_high,limits[1],atol=1e-14)
    # Independent direct CDF roots for two cases, both priors and two noise levels.
    maximum_quantile_delta=0.
    checks=0
    for case in te[:2]:
        for prior in ('training_percentile','training_range'):
            bounds=np.quantile(X[tr,j],[.01,.99]) if prior=='training_percentile' else [X[tr,j].min(),X[tr,j].max()]
            grid=np.linspace(*bounds,400)
            query=np.tile(X[case],(400,1));query[:,j]=grid
            query=bundle['scaler'].transform(query)
            edvmu,edvsd=bundle['models']['EDV,lv'].predict(query,return_std=True)
            for nf,draw in [(0.,0),(.05,7)]:
                inv=b[(b.case_id==case)&(b.prior==prior)&(b.noise_frac==nf)&(b.draw==draw)].iloc[0]
                var=edvsd**2+inv.observation_sd**2
                logw=-.5*((inv.observed_edv-edvmu)**2/var+np.log(2*np.pi*var))
                quad=np.ones(400);quad[[0,-1]]=.5
                logw+=np.log(quad);weights=np.exp(logw-logsumexp(logw))
                for output in ['ESV,lv','pMax,rv']:
                    mu,sd=bundle['models'][output].predict(query,return_std=True)
                    saved=a[(a.case_id==case)&(a.prior==prior)&(a.noise_frac==nf)&(a.draw==draw)&(a.output==output)].iloc[0]
                    for probability,key in [(.025,'lower95'),(.975,'upper95')]:
                        value=brentq(lambda z:np.sum(weights*ndtr((z-mu)/sd))-probability,float(min(mu-10*sd)),float(max(mu+10*sd)),xtol=1e-11)
                        maximum_quantile_delta=max(maximum_quantile_delta,abs(value-saved[key]));checks+=1
    assert maximum_quantile_delta<1e-5
    return dict(status='PASS',output_rows=len(a),inverse_rows=len(b),unique_cases=82,
                all_cases_retained_for_both_priors=True,independent_mixture_quantile_checks=checks,
                max_mixture_quantile_difference=maximum_quantile_delta,fixed_test_cases_identical_to_v5=True)

if __name__=='__main__':
    result={}
    for key,function in [('forward',forward),('joint',joint),('propagation',propagation)]:
        result[key]=function()
        print(key,json.dumps(result[key]),flush=True)
    (HERE/'independent_validation.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
