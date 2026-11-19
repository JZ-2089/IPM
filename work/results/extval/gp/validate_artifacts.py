"""Recompute exported metrics and audit case counts without refitting models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'_runtime/data/fourchamber'


def score(y,pred,lo=None,hi=None):
    y=np.asarray(y,float);pred=np.asarray(pred,float);error=pred-y
    row=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
             r2=float(1-np.sum(error**2)/np.sum((y-y.mean())**2)))
    if lo is not None:
        lo=np.asarray(lo);hi=np.asarray(hi)
        row.update(coverage95=float(np.mean((lo<=y)&(y<=hi))),mean_width95=float(np.mean(hi-lo)))
    return row


def main():
    p=pd.read_csv(DATA/'parameters.csv');o=pd.read_csv(DATA/'outputs.csv')
    oof=pd.read_csv(HERE/'oof_predictions.csv')
    assert len(oof)==24420 and not oof.duplicated(['repeat','case_id','output']).any()
    assert np.isfinite(oof[['y_true','y_pred','y_std','train_y_sd']].to_numpy()).all()
    expected_folds={}
    for repeat,seed in enumerate([42,43,44]):
        expected=np.zeros(407,int)
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(p)):
            expected[te]=fold
            group=oof[(oof['repeat']==repeat)&(oof.fold==fold)]
            assert set(group.case_id)==set(te) and group.case_id.nunique()==len(te)
            for name,output in group.groupby('output'):
                np.testing.assert_allclose(output.train_y_sd,np.std(o.iloc[tr][name]),atol=1e-12,rtol=0)
        expected_folds[repeat]=expected
    for (repeat,name),g in oof.groupby(['repeat','output']):
        assert set(g.case_id)==set(range(407))
        assert np.array_equal(g.fold,expected_folds[repeat][g.case_id])
        assert np.array_equal(g.y_true,o.loc[g.case_id,name])
    stored=pd.read_csv(HERE/'cv_fold_metrics.csv').set_index(['repeat','fold','output'])
    differences=[]
    for (repeat,fold,name),g in oof.groupby(['repeat','fold','output']):
        z=1.959963984540054
        row=score(g.y_true,g.y_pred,g.y_pred-z*g.y_std,g.y_pred+z*g.y_std)
        for key,value in row.items():differences.append(abs(value-stored.loc[(repeat,fold,name),key]))
    assert max(differences)<1e-10
    cv_summary=pd.read_csv(HERE/'cv_output_summary.csv')
    pooled=pd.read_csv(HERE/'cv_pooled_per_repeat.csv')
    cases=pd.read_csv(HERE/'propagation_case_draw_output.csv.gz')
    inverse=pd.read_csv(HERE/'propagation_case_draw_inverse.csv.gz')
    assert len(cases)==1052880 and len(inverse)==52644
    assert not cases.duplicated(['prior','case_id','noise_frac','draw','output']).any()
    assert not inverse.duplicated(['prior','case_id','noise_frac','draw']).any()
    assert np.isfinite(cases[['y_true','y_pred','y_std','lower95','upper95','train_y_sd']].to_numpy()).all()
    assert (cases.lower95<=cases.upper95).all()
    assert np.array_equal(cases.covered95,(cases.lower95<=cases.y_true)&(cases.y_true<=cases.upper95))
    zero_edv=cases[(cases.output=='EDV,lv')&(cases.noise_frac==0)]
    assert np.array_equal(zero_edv.y_pred,zero_edv.y_true)
    assert np.array_equal(zero_edv.lower95,zero_edv.y_true)
    assert np.array_equal(zero_edv.upper95,zero_edv.y_true)
    assert (zero_edv.y_std==0).all()
    for name,g in cases.groupby('output'):
        assert np.array_equal(g.y_true,o.loc[g.case_id,name])
    assert np.array_equal(inverse.truth_av,p.loc[inverse.case_id,'a,v'])
    assert np.array_equal(inverse.covered95_av,(inverse.lower95_av<=inverse.truth_av)&(inverse.truth_av<=inverse.upper95_av))
    split=json.loads((HERE/'fixed_split.json').read_text())
    tr=np.asarray(split['train_cases']);te=np.asarray(split['test_cases'])
    train_av=p.loc[tr,'a,v'].to_numpy();train_edv_sd=float(np.std(o.loc[tr,'EDV,lv']))
    noise=np.load(HERE/'paired_observation_noise_standard_normals.npy')
    np.testing.assert_array_equal(noise,np.random.default_rng(11).standard_normal((64,82)))
    case_position={case:i for i,case in enumerate(te)}
    for prior,g in inverse.groupby('prior'):
        limits=np.percentile(train_av,[1,99]) if prior=='training_percentile' else [train_av.min(),train_av.max()]
        np.testing.assert_allclose(g.prior_low,limits[0],atol=1e-14,rtol=0)
        np.testing.assert_allclose(g.prior_high,limits[1],atol=1e-14,rtol=0)
        assert set(g.case_id)==set(te)
        expected_outside=(g.truth_av<limits[0])|(g.truth_av>limits[1])
        assert np.array_equal(g.truth_outside_prior,expected_outside)
        np.testing.assert_allclose(g.observation_sd,g.noise_frac*train_edv_sd,atol=1e-13,rtol=0)
        normal=np.array([0. if level==0 else noise[draw,case_position[case]]
                         for case,draw,level in zip(g.case_id,g.draw,g.noise_frac)])
        expected_observation=o.loc[g.case_id,'EDV,lv'].to_numpy()+g.noise_frac.to_numpy()*train_edv_sd*normal
        np.testing.assert_allclose(g.observed_edv,expected_observation,atol=1e-12,rtol=0)
        assert (g.lower95_av>=limits[0]-1e-12).all() and (g.upper95_av<=limits[1]+1e-12).all()
    for (prior,nf,draw),g in inverse.groupby(['prior','noise_frac','draw']):
        assert len(g)==82 and g.case_id.is_unique
    prop_stored=pd.read_csv(HERE/'propagation_output_metrics_by_draw.csv').set_index(['prior','noise_frac','draw','output'])
    prop_differences=[]
    for keys,g in cases.groupby(['prior','noise_frac','draw','output']):
        for metric,value in score(g.y_true,g.y_pred,g.lower95,g.upper95).items():
            prop_differences.append(abs(value-prop_stored.loc[keys,metric]))
    assert max(prop_differences)<1e-10
    inverse_by_draw=pd.read_csv(HERE/'propagation_inverse_metrics_by_draw.csv')
    inverse_stored=inverse_by_draw.set_index(['prior','noise_frac','draw'])
    inverse_differences=[]
    for keys,g in inverse.groupby(['prior','noise_frac','draw']):
        row=score(g.truth_av,g.posterior_mean_av,g.lower95_av,g.upper95_av)
        row.pop('r2')
        row.update(edge_mode_rate=float(g.posterior_mode_at_edge.mean()),truths_outside_prior=int(g.truth_outside_prior.sum()))
        for metric,value in row.items():inverse_differences.append(abs(value-inverse_stored.loc[keys,metric]))
    assert max(inverse_differences)<1e-10
    inverse_summary=[]
    for (prior,nf),g in inverse_by_draw.groupby(['prior','noise_frac'],sort=False):
        row=dict(prior=prior,noise_frac=float(nf),n_cases=82,n_draws=len(g),
                 truths_outside_prior=int(g.truths_outside_prior.iloc[0]))
        for metric in ['mae','rmse','coverage95','mean_width95','edge_mode_rate']:
            for label,func in [('draw_mean',np.mean),('draw_p05',lambda x:np.quantile(x,.05)),('draw_p95',lambda x:np.quantile(x,.95))]:
                row[metric+'_'+label]=float(func(g[metric]))
        inverse_summary.append(row)
    pd.DataFrame(inverse_summary).to_csv(HERE/'propagation_inverse_summary.csv',index=False)
    # Resample distinct cases, preserving the same case draw across both priors.
    case_resamples=np.random.default_rng(191119).integers(0,len(te),size=(2000,len(te)))
    inverse_bootstrap=[]
    for prior,g in inverse[inverse.noise_frac==0].groupby('prior',sort=False):
        g=g.set_index('case_id').loc[np.sort(te)]
        error=g.posterior_mean_av.to_numpy()-g.truth_av.to_numpy()
        arrays=dict(mae=np.mean(abs(error)[case_resamples],axis=1),
            rmse=np.sqrt(np.mean((error*error)[case_resamples],axis=1)),
            coverage95=np.mean(g.covered95_av.to_numpy()[case_resamples],axis=1),
            mean_width95=np.mean((g.upper95_av-g.lower95_av).to_numpy()[case_resamples],axis=1),
            edge_mode_rate=np.mean(g.posterior_mode_at_edge.to_numpy()[case_resamples],axis=1))
        for metric,values in arrays.items():
            inverse_bootstrap.append(dict(prior=prior,metric=metric,bootstrap_cases=82,bootstrap_replicates=2000,
                bootstrap_seed=191119,case_bootstrap_p025=float(np.quantile(values,.025)),
                case_bootstrap_p975=float(np.quantile(values,.975))))
    pd.DataFrame(inverse_bootstrap).to_csv(HERE/'propagation_inverse_zero_noise_case_bootstrap.csv',index=False)
    convergence=pd.read_csv(HERE/'grid_400_vs_800.csv')
    assert len(convergence)==164
    dense=pd.read_csv(HERE/'grid800_checked_case_draw_output.csv.gz')
    dense_inverse=pd.read_csv(HERE/'grid800_checked_case_draw_inverse.csv.gz')
    assert len(dense)==8080 and len(dense_inverse)==404
    joined=dense.merge(cases,on=['prior','case_id','noise_frac','draw','output'],suffixes=('_800','_400'),validate='one_to_one')
    assert len(joined)==len(dense)
    normalized_interval_difference=float(np.max(np.maximum(abs(joined.lower95_800-joined.lower95_400),abs(joined.upper95_800-joined.upper95_400))/joined.train_y_sd_400))
    np.testing.assert_allclose(normalized_interval_difference,convergence.max_interval_endpoint_difference_in_train_sd.max(),atol=1e-12,rtol=0)
    assert np.sum(joined.covered95_800!=joined.covered95_400)==convergence.coverage_decision_changes.sum()
    joined_inverse=dense_inverse.merge(inverse,on=['prior','case_id','noise_frac','draw'],suffixes=('_800','_400'),validate='one_to_one')
    assert len(joined_inverse)==len(dense_inverse)
    assert np.sum(joined_inverse.covered95_av_800!=joined_inverse.covered95_av_400)==convergence.av_coverage_decision_changes.sum()
    assert np.sum(joined_inverse.posterior_mode_at_edge_800!=joined_inverse.posterior_mode_at_edge_400)==convergence.density_edge_mode_changes.sum()
    diag400=pd.read_csv(HERE/'mixture_quantile_diagnostics.csv')
    diag800=pd.read_csv(HERE/'mixture_quantile_diagnostics_800.csv')
    assert diag400.max_quantile_cdf_residual.max()<=1.01e-10
    assert diag800.max_quantile_cdf_residual.max()<=1.01e-10
    commands=json.loads((HERE/'commands.json').read_text())
    assert len(commands)==3 and all(command['exit_code']==0 for command in commands)
    report=dict(status='PASS_EXPORTED_RECORD_CHECKS',cv_rows=len(oof),cv_cases=407,cv_outputs=20,
        cv_metric_max_abs_error=max(differences),cv_macro_mean_of_fold_r2=float(cv_summary.r2_fold_mean.mean()),
        cv_macro_mean_of_fold_coverage95=float(cv_summary.coverage95_fold_mean.mean()),
        cv_macro_mean_of_repeat_pooled_r2=float(pooled.r2.mean()),
        cv_warning_count=len(pd.read_csv(HERE/'cv_warnings.csv')),fixed_warning_count=len(pd.read_csv(HERE/'fixed_split_warnings.csv')),
        propagation_rows=len(cases),inverse_rows=len(inverse),distinct_fixed_cases=82,
        propagation_metric_max_abs_error=max(prop_differences),observed_zero_noise_edv_exact_reconstruction=True,
        inverse_metric_max_abs_error=max(inverse_differences),training_only_prior_and_paired_noise_verified=True,
        retained_dense_grid_output_rows=len(dense),retained_dense_grid_inverse_rows=len(dense_inverse),
        mixture_cdf_residual_max_400=float(diag400.max_quantile_cdf_residual.max()),
        mixture_cdf_residual_max_800=float(diag800.max_quantile_cdf_residual.max()),
        grid_convergence=dict(max_predictive_mean_difference=float(convergence.max_predictive_mean_difference.max()),
            max_predictive_interval_difference_in_train_sd=float(convergence.max_interval_endpoint_difference_in_train_sd.max()),
            coverage_decision_changes=int(convergence.coverage_decision_changes.sum()),
            max_av_mean_difference=float(convergence.max_av_mean_difference.max()),
            max_av_interval_endpoint_difference=float(convergence.max_av_interval_endpoint_difference.max()),
            av_coverage_decision_changes=int(convergence.av_coverage_decision_changes.sum()),
            density_edge_mode_changes=int(convergence.density_edge_mode_changes.sum())),
        command_exit_codes={command['stage']:command['exit_code'] for command in commands})
    (HERE/'record_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
