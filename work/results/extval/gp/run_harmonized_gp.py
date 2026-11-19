"""Harmonized independent cardiac GP bank and conditional posterior propagation.

All artifacts are written below this file's directory. case_id is the zero-based
row index in the source CSVs. This is a bank of independent scalar GPs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logsumexp, ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
DEFAULT_DATA = RESULTS / '_runtime/data/fourchamber'
SEEDS = [42, 43, 44]
NOISE = [0.0, 0.02, 0.05, 0.10, 0.25, 0.50]
Z95 = 1.959963984540054


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def make_gp():
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e5), nu=2.5
    ) + WhiteKernel(0.01, (1e-8, 10.0))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-10,
                                    n_restarts_optimizer=3, random_state=0)


def load_data(directory):
    p = pd.read_csv(directory / 'parameters.csv')
    o = pd.read_csv(directory / 'outputs.csv')
    assert p.shape == (407, 45) and o.shape == (407, 20)
    x, y = p.to_numpy(float), o.to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert list(p.columns).count('a,v') == list(o.columns).count('EDV,lv') == 1
    return p, o, x, y


def fit_gp(z, y):
    gp = make_gp()
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        gp.fit(z, y)
    elapsed = time.perf_counter() - started
    messages = [{'category': w.category.__name__, 'message': str(w.message)} for w in recorded]
    return gp, elapsed, messages


def fit_record(gp, output, elapsed, **labels):
    return dict(output=output, elapsed_seconds=elapsed, kernel=str(gp.kernel_),
                constant=float(gp.kernel_.k1.k1.constant_value),
                length_scale=float(gp.kernel_.k1.k2.length_scale),
                white_noise_variance=float(gp.kernel_.k2.noise_level),
                log_marginal_likelihood=float(gp.log_marginal_likelihood_value_),
                alpha=float(gp.alpha), optimizer_starts=4, optimizer_random_state=0, **labels)


def metrics(y, pred, sd=None, low=None, high=None):
    y, pred = np.asarray(y), np.asarray(pred)
    error = pred - y
    denominator = float(np.sum((y-y.mean())**2))
    result = dict(n_cases=len(y), rmse=float(np.sqrt(np.mean(error**2))),
                  mae=float(np.mean(abs(error))),
                  r2=float(1-np.sum(error**2)/denominator))
    if sd is not None:
        low, high = pred - Z95*sd, pred + Z95*sd
    if low is not None:
        result.update(coverage95=float(np.mean((low <= y) & (y <= high))),
                      mean_width95=float(np.mean(high-low)))
    return result


def validate_fixed_bundle(bundle, p, o, x, y):
    """Validate trusted local fit cache against data, split and fit configuration."""
    order=np.random.default_rng(7).permutation(len(x));expected_te,expected_tr=order[:82],order[82:]
    assert np.array_equal(bundle['X'],x) and np.array_equal(bundle['Y'],y)
    assert bundle['parameter_columns']==list(p.columns) and bundle['output_columns']==list(o.columns)
    assert np.array_equal(bundle['train_cases'],expected_tr) and np.array_equal(bundle['test_cases'],expected_te)
    assert bundle['seed']==7 and set(bundle['models'])==set(o.columns)
    expected_scaler=StandardScaler().fit(x[expected_tr])
    scaler=bundle['scaler']
    np.testing.assert_allclose(scaler.mean_,expected_scaler.mean_,atol=0,rtol=0)
    np.testing.assert_allclose(scaler.scale_,expected_scaler.scale_,atol=0,rtol=0)
    normalized=expected_scaler.transform(x[expected_tr])
    expected=make_gp()
    model_checks=[]
    for j,name in enumerate(o.columns):
        gp=bundle['models'][name]
        for attr in ['alpha','normalize_y','n_restarts_optimizer','random_state','optimizer']:
            assert getattr(gp,attr)==getattr(expected,attr),(name,attr)
        assert gp.kernel==expected.kernel
        np.testing.assert_allclose(gp.X_train_,normalized,atol=0,rtol=0)
        target=y[expected_tr,j]
        np.testing.assert_allclose(gp._y_train_mean,target.mean(),atol=0,rtol=0)
        np.testing.assert_allclose(gp._y_train_std,target.std(),atol=0,rtol=0)
        np.testing.assert_allclose(gp.y_train_,(target-target.mean())/target.std(),atol=0,rtol=0)
        model_checks.append(dict(output=name,matched_training_inputs=True,matched_training_targets=True,
                                  matched_initial_fit_configuration=True))
    command_source_hash=None
    if (HERE/'commands.json').exists():
        records=json.loads((HERE/'commands.json').read_text(encoding='utf-8'))
        command_source_hash=next((record['source_sha256'] for record in records if record['stage']=='fixed'),None)
    model_hash=hashlib.sha256((HERE/'fixed_split_models.joblib').read_bytes()).hexdigest()
    provenance_path=HERE/'fixed_fit_provenance.json'
    provenance=json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path.exists() else None
    if provenance is None or provenance.get('model_bundle_sha256')!=model_hash:
        provenance=dict(model_bundle_sha256=model_hash,
            fixed_fit_source_sha256=os.getenv('GP_FIXED_FIT_COMMAND_SOURCE_SHA256') or command_source_hash,
            fixed_fit_command_started_utc=os.getenv('GP_FIXED_FIT_COMMAND_STARTED_UTC'),
            adoption_note='Validated exact fitted training arrays and initial fit configuration against current data.')
        write_json(provenance_path,provenance)
    metadata=dict(status='PASS',split_seed=7,train_cases=expected_tr.tolist(),test_cases=expected_te.tolist(),
        parameter_columns=list(p.columns),output_columns=list(o.columns),
        input_array_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        output_array_sha256=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
        raw_source_hashes=json.loads((HERE/'protocol.json').read_text())['source_hashes'],
        fit_configuration=dict(initial_kernel=str(expected.kernel),alpha=expected.alpha,normalize_y=expected.normalize_y,
            n_restarts_optimizer=expected.n_restarts_optimizer,random_state=expected.random_state,optimizer=expected.optimizer),
        fixed_fit_source_sha256_from_original_command=provenance['fixed_fit_source_sha256'],
        model_bundle_sha256=model_hash,model_checks=model_checks)
    write_json(HERE/'fixed_split_cache_validation.json',metadata)
    return metadata


def fixed_split(p, o, x, y):
    target = HERE / 'fixed_split_models.joblib'
    if target.exists():
        validate_fixed_bundle(joblib.load(target),p,o,x,y)
        print('Fixed split cache validated:', target, flush=True)
        return
    order = np.random.default_rng(7).permutation(len(x))
    te, tr = order[:82], order[82:]
    scaler = StandardScaler().fit(x[tr])
    ztr = scaler.transform(x[tr])
    models, records, warning_rows = {}, [], []
    for j, name in enumerate(o.columns):
        gp, elapsed, messages = fit_gp(ztr, y[tr, j])
        models[name] = gp
        records.append(fit_record(gp, name, elapsed, split='seed7_fixed'))
        warning_rows.extend(dict(output=name, split='seed7_fixed', **m) for m in messages)
        pd.DataFrame(records).to_csv(HERE / 'fixed_split_hyperparameters.csv', index=False)
        print('Fixed fit', j+1, name, round(elapsed, 3), 's', 'warnings', len(messages), flush=True)
    bundle = dict(models=models, scaler=scaler, train_cases=tr, test_cases=te,
                  parameter_columns=list(p.columns), output_columns=list(o.columns),
                  X=x, Y=y, case_id_note='zero-based original CSV row index', seed=7)
    temporary = HERE / 'fixed_split_models.joblib.tmp'
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(target)
    validate_fixed_bundle(bundle,p,o,x,y)
    pd.DataFrame(warning_rows, columns=['output','split','category','message']).to_csv(
        HERE / 'fixed_split_warnings.csv', index=False)
    write_json(HERE / 'fixed_split.json', dict(seed=7, n_train=325, n_test=82,
               train_cases=tr.tolist(), test_cases=te.tolist(), parameter_columns=list(p.columns),
               output_columns=list(o.columns), source='np.random.default_rng(7).permutation(407)'))


def fit_cv_output(j, name, x, y):
    worker = HERE / 'cv_outputs' / f'output_{j:02d}'
    worker.mkdir(parents=True, exist_ok=True)
    rows, fits, warning_rows, fold_scores = [], [], [], []
    for repeat, seed in enumerate(SEEDS):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(x)):
            scaler = StandardScaler().fit(x[tr])
            gp, elapsed, messages = fit_gp(scaler.transform(x[tr]), y[tr, j])
            pred, sd = gp.predict(scaler.transform(x[te]), return_std=True)
            scale = float(np.std(y[tr, j], ddof=0))
            rows.extend(dict(repeat=repeat, seed=seed, fold=fold, case_id=int(case), output=name,
                             y_true=float(truth), y_pred=float(mu), y_std=float(s), train_y_sd=scale)
                        for case, truth, mu, s in zip(te, y[te, j], pred, sd))
            fits.append(fit_record(gp, name, elapsed, repeat=repeat, seed=seed, fold=fold,
                                   train_y_mean=float(y[tr,j].mean()), train_y_sd=scale))
            warning_rows.extend(dict(output=name, repeat=repeat, seed=seed, fold=fold, **m) for m in messages)
            fold_scores.append(dict(output=name, repeat=repeat, seed=seed, fold=fold,
                                    **metrics(y[te,j], pred, sd)))
    pd.DataFrame(rows).to_csv(worker / 'oof.csv', index=False)
    pd.DataFrame(fits).to_csv(worker / 'fits.csv', index=False)
    pd.DataFrame(fold_scores).to_csv(worker / 'metrics.csv', index=False)
    pd.DataFrame(warning_rows, columns=['output','repeat','seed','fold','category','message']).to_csv(
        worker / 'warnings.csv', index=False)
    return j, name, sum(row['elapsed_seconds'] for row in fits), len(warning_rows)


def cross_validate(p, o, x, y, jobs):
    started = time.perf_counter()
    splits = []
    for repeat, seed in enumerate(SEEDS):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(x)):
            splits.append(dict(repeat=repeat, seed=seed, fold=fold, train_cases=tr.tolist(),
                               test_cases=te.tolist()))
    write_json(HERE/'splits.json', dict(case_id='zero-based original CSV row', folds=splits))
    results = Parallel(n_jobs=jobs, verbose=10)(delayed(fit_cv_output)(j, name, x, y)
                                              for j, name in enumerate(o.columns))
    for item in results:
        print('CV output completed', item, flush=True)
    worker_paths = [HERE/'cv_outputs'/f'output_{j:02d}' for j in range(20)]
    frames = {}
    for filename, outname in [('oof.csv','oof_predictions.csv'), ('fits.csv','cv_hyperparameters.csv'),
                               ('metrics.csv','cv_fold_metrics.csv'), ('warnings.csv','cv_warnings.csv')]:
        frames[outname] = pd.concat([pd.read_csv(path/filename) for path in worker_paths], ignore_index=True)
        frames[outname].to_csv(HERE/outname, index=False)
    all_rows = frames['oof_predictions.csv']
    assert len(all_rows) == 24420
    summary, pooled = [], []
    for name, group in frames['cv_fold_metrics.csv'].groupby('output', sort=False):
        row = dict(output=name, outer_folds=15)
        for column in ('rmse','mae','r2','coverage95','mean_width95'):
            row[column+'_fold_mean'] = float(group[column].mean())
            row[column+'_fold_sd'] = float(group[column].std(ddof=1))
        summary.append(row)
    for (repeat, name), group in all_rows.groupby(['repeat','output'], sort=False):
        pooled.append(dict(repeat=int(repeat), seed=SEEDS[int(repeat)], output=name,
                           **metrics(group.y_true.to_numpy(), group.y_pred.to_numpy(), group.y_std.to_numpy())))
    pd.DataFrame(summary).to_csv(HERE/'cv_output_summary.csv', index=False)
    pd.DataFrame(pooled).to_csv(HERE/'cv_pooled_per_repeat.csv', index=False)
    write_json(HERE/'cv_completion.json', dict(status='COMPLETE', output_models=20,
               fitted_gps=300, optimizer_starts_per_fit=4, rows=len(all_rows), distinct_cases=407,
               folds=15, jobs=jobs, elapsed_seconds=time.perf_counter()-started,
               warning_count=len(frames['cv_warnings.csv'])))


def prior_bounds(x, tr, target_index, kind):
    training_values = x[np.asarray(tr), target_index]
    if kind == 'training_percentile':
        return np.quantile(training_values, [.01, .99])
    if kind == 'training_range':
        return np.array([training_values.min(), training_values.max()])
    raise ValueError(kind)


def parameter_posterior(mu, sd, observation, noise_sd, grid):
    variance = sd[None,:]**2 + np.asarray(noise_sd)[:,None]**2
    log_like = -.5*((np.asarray(observation)[:,None]-mu[None,:])**2/variance + np.log(2*np.pi*variance))
    quadrature = np.ones(len(grid)); quadrature[[0,-1]] = .5
    log_weight = log_like + np.log(quadrature)
    return np.exp(log_weight-logsumexp(log_weight,axis=1)[:,None])


def discrete_quantiles(grid, weights, probabilities=(.025,.975)):
    """Invert the integral of the piecewise-linear posterior density.

    The incoming weights contain trapezoidal endpoint factors. Removing those
    factors recovers nodal density; integrating that density avoids a half-cell
    offset at every quantile (including a uniform density).
    """
    spacing=np.diff(grid)
    assert np.max(abs(spacing-spacing[0]))<1e-12
    h=float(spacing[0]);qweights=np.ones(len(grid));qweights[[0,-1]]=.5
    density=weights/(qweights[None,:]*h)
    areas=.5*(density[:,:-1]+density[:,1:])*h
    cumulative=np.column_stack([np.zeros(len(weights)),np.cumsum(areas,axis=1)])
    np.testing.assert_allclose(cumulative[:,-1],1.,rtol=0,atol=1e-10)
    answers=[];row=np.arange(len(weights))
    for probability in probabilities:
        index=np.clip(np.sum(cumulative<probability,axis=1),1,len(grid)-1)
        left=index-1;needed=probability-cumulative[row,left]
        f0=density[row,left];f1=density[row,index];slope=(f1-f0)/h
        discriminant=np.maximum(f0*f0+2*slope*needed,0.)
        denominator=f0+np.sqrt(discriminant)
        displacement=np.divide(2*needed,denominator,out=np.zeros_like(needed),where=denominator>0)
        answers.append(grid[left]+np.clip(displacement,0.,h))
    return np.column_stack(answers)


def mixture_quantiles(mu, sd, weights, probabilities=(.025,.975), cdf_grid=257, tolerance=1e-10):
    """Invert a Gaussian-mixture CDF using interpolation and safeguarded Newton.

    The interpolated grid only initializes brackets. Final probabilities are
    evaluated directly against all Gaussian components and normalized weights.
    """
    mu, sd, weights = np.asarray(mu,float), np.asarray(sd,float), np.asarray(weights,float)
    assert (sd > 0).all() and np.isfinite(sd).all()
    assert np.max(abs(weights.sum(axis=1)-1)) < 1e-10
    left, right = float(np.min(mu-9*sd)), float(np.max(mu+9*sd))
    grid = np.linspace(left,right,cdf_grid)
    cdf = weights @ ndtr((grid[:,None]-mu[None,:])/sd[None,:]).T
    result, max_residual, max_iterations = [], 0.0, 0
    for probability in probabilities:
        index = np.clip(np.sum(cdf < probability,axis=1),1,cdf_grid-1)
        low, high = grid[index-1].copy(), grid[index].copy()
        row = np.arange(len(weights))
        f0, f1 = cdf[row,index-1], cdf[row,index]
        value = low+(high-low)*(probability-f0)/np.maximum(f1-f0,1e-300)
        active = np.ones(len(weights),bool)
        residual = np.full(len(weights),np.inf)
        for iteration in range(50):
            selected = np.flatnonzero(active)
            if not len(selected):
                break
            z = (value[selected,None]-mu[None,:])/sd[None,:]
            probability_at_value = np.sum(weights[selected]*ndtr(z),axis=1)
            error = probability_at_value-probability
            residual[selected] = abs(error)
            done = abs(error) <= tolerance
            active[selected[done]] = False
            selected, z, error = selected[~done], z[~done], error[~done]
            if not len(selected):
                max_iterations = max(max_iterations,iteration+1)
                break
            below = error < 0
            low[selected[below]] = value[selected[below]]
            high[selected[~below]] = value[selected[~below]]
            density = np.sum(weights[selected]*np.exp(-.5*z*z)/(math.sqrt(2*math.pi)*sd[None,:]),axis=1)
            candidate = value[selected]-error/np.maximum(density,1e-300)
            invalid = (candidate<=low[selected]) | (candidate>=high[selected]) | ~np.isfinite(candidate)
            candidate[invalid] = .5*(low[selected[invalid]]+high[selected[invalid]])
            value[selected] = candidate
            max_iterations = max(max_iterations,iteration+1)
        assert residual.max() <= tolerance*1.01, residual.max()
        max_residual = max(max_residual,float(residual.max()))
        result.append(value)
    return np.column_stack(result), max_residual, max_iterations


def draw_labels():
    # One zero-noise control and 64 paired draws at every positive level.
    levels = [0.0] + [level for level in NOISE[1:] for _ in range(64)]
    draws = [0] + [draw for _ in NOISE[1:] for draw in range(64)]
    return np.asarray(levels), np.asarray(draws)


def rowwise_mixture_quantiles(mu, sd, weights, probabilities=(.025,.975), tolerance=1e-10):
    """Direct CDF inversion when each row has different component parameters."""
    assert mu.shape == sd.shape == weights.shape and (sd>0).all()
    mean=np.sum(weights*mu,axis=1)
    variance=np.sum(weights*(sd*sd+(mu-mean[:,None])**2),axis=1)
    root_sd=np.sqrt(variance)
    endpoints=[];max_residual=0.;max_iterations=0
    for probability,zscore in zip(probabilities,[-Z95,Z95]):
        low=np.min(mu-9*sd,axis=1);high=np.max(mu+9*sd,axis=1)
        value=np.clip(mean+zscore*root_sd,low,high)
        residual=np.full(len(weights),np.inf);active=np.ones(len(weights),bool)
        for iteration in range(60):
            indices=np.flatnonzero(active)
            if not len(indices):break
            z=(value[indices,None]-mu[indices])/sd[indices]
            error=np.sum(weights[indices]*ndtr(z),axis=1)-probability
            residual[indices]=abs(error)
            done=abs(error)<=tolerance;active[indices[done]]=False
            indices,z,error=indices[~done],z[~done],error[~done]
            max_iterations=max(max_iterations,iteration+1)
            if not len(indices):break
            below=error<0
            low[indices[below]]=value[indices[below]];high[indices[~below]]=value[indices[~below]]
            density=np.sum(weights[indices]*np.exp(-.5*z*z)/(math.sqrt(2*math.pi)*sd[indices]),axis=1)
            candidate=value[indices]-error/np.maximum(density,1e-300)
            bad=(candidate<=low[indices])|(candidate>=high[indices])|~np.isfinite(candidate)
            candidate[bad]=.5*(low[indices[bad]]+high[indices[bad]])
            value[indices]=candidate
        assert residual.max()<=tolerance*1.01,residual.max()
        max_residual=max(max_residual,float(residual.max()));endpoints.append(value)
    return np.column_stack(endpoints),max_residual,max_iterations


def case_propagation(ci, case, bundle, kind, points, noise_draws, draw_mode='all'):
    x, y, tr = bundle['X'], bundle['Y'], bundle['train_cases']
    columns, outputs, scaler = bundle['parameter_columns'], bundle['output_columns'], bundle['scaler']
    j, edv = columns.index('a,v'), outputs.index('EDV,lv')
    bounds = prior_bounds(x,tr,j,kind)
    grid = np.linspace(*bounds,points)
    query = np.tile(x[case],(points,1)); query[:,j] = grid
    query = scaler.transform(query)
    predictions = [bundle['models'][name].predict(query,return_std=True) for name in outputs]
    means, deviations = [np.array(values) for values in zip(*predictions)]
    levels, draws = draw_labels()
    training_edv_sd = float(np.std(y[tr,edv]))
    noise_sd = levels*training_edv_sd
    normal = np.array([0.0] + [noise_draws[draw,ci] for _ in NOISE[1:] for draw in range(64)])
    if draw_mode != 'all':
        selected=(levels==0) if draw_mode=='zero' else ((levels==0)|np.isin(draws,[0,1,63]))
        levels,draws,noise_sd,normal=levels[selected],draws[selected],noise_sd[selected],normal[selected]
    observation = y[case,edv] + noise_sd*normal
    weights = parameter_posterior(means[edv],deviations[edv],observation,noise_sd,grid)
    av_mean = weights @ grid
    av_bounds = discrete_quantiles(grid,weights)
    inverse_rows = pd.DataFrame(dict(prior=kind,case_id=int(case),draw=draws,noise_frac=levels,
        observed_edv=observation,observation_sd=noise_sd,truth_av=y[case,edv]*0+x[case,j],
        posterior_mean_av=av_mean,lower95_av=av_bounds[:,0],upper95_av=av_bounds[:,1],
        prior_low=bounds[0],prior_high=bounds[1],truth_outside_prior=(x[case,j]<bounds[0])|(x[case,j]>bounds[1]),
        posterior_mode_at_edge=np.isin(np.argmax(weights/np.r_[.5,np.ones(points-2),.5][None,:],axis=1),[0,points-1])))
    inverse_rows['covered95_av'] = (inverse_rows.lower95_av<=x[case,j]) & (x[case,j]<=inverse_rows.upper95_av)
    output_rows=[]
    diagnostics=[]
    for oi,name in enumerate(outputs):
        mu,sd = means[oi],deviations[oi]
        if oi == edv:
            # Gaussian update for the already observed channel, excluded from predictive aggregates.
            variance = sd[None,:]**2
            gain = variance/(variance+noise_sd[:,None]**2)
            updated_mu = mu[None,:]+gain*(observation[:,None]-mu[None,:])
            updated_variance = variance*noise_sd[:,None]**2/(variance+noise_sd[:,None]**2)
            updated_mu[0]=observation[0];updated_variance[0]=0.
            pm=np.sum(weights*updated_mu,axis=1)
            pv=np.sum(weights*(updated_variance+(updated_mu-pm[:,None])**2),axis=1)
            pm[0]=observation[0];pv[0]=0.
            bounds_out=np.zeros((len(weights),2))
            bounds_out[0]=observation[0]
            residual=0.0
            iterations=0
            if len(weights)>1:
                interval,residual,iterations=rowwise_mixture_quantiles(updated_mu[1:],np.sqrt(updated_variance[1:]),weights[1:])
                bounds_out[1:]=interval
        else:
            pm=weights@mu
            pv=np.maximum(weights@(sd*sd+mu*mu)-pm*pm,0.0)
            bounds_out,residual,iterations=mixture_quantiles(mu,sd,weights)
        diagnostics.append(dict(prior=kind,case_id=int(case),output=name,grid_points=points,
                                max_quantile_cdf_residual=residual,max_quantile_iterations=iterations))
        oracle_mean,oracle_sd=bundle['models'][name].predict(scaler.transform(x[case:case+1]),return_std=True)
        output_rows.append(pd.DataFrame(dict(prior=kind,case_id=int(case),noise_frac=levels,draw=draws,
            output=name,observed_channel=oi==edv,y_true=y[case,oi],y_pred=pm,y_std=np.sqrt(pv),
            lower95=bounds_out[:,0],upper95=bounds_out[:,1],
            covered95=(bounds_out[:,0]<=y[case,oi])&(y[case,oi]<=bounds_out[:,1]),
            oracle_mean=oracle_mean[0],oracle_sd=oracle_sd[0],train_y_sd=float(np.std(y[tr,oi])))))
    return pd.concat(output_rows,ignore_index=True),inverse_rows,pd.DataFrame(diagnostics)


def regression_checks(bundle):
    x,tr=bundle['X'],bundle['train_cases'];j=bundle['parameter_columns'].index('a,v')
    te=bundle['test_cases']
    checks={}
    for prior in ('training_percentile','training_range'):
        before=prior_bounds(x,tr,j,prior)
        perturbed=x.copy();perturbed[te,j]=np.linspace(-1e6,1e6,len(te))
        after=prior_bounds(perturbed,tr,j,prior)
        assert np.array_equal(before,after)
        checks[prior+'_holdout_perturbation_invariant']=True
    # A one-component Gaussian must return its analytic quantiles.
    w=np.ones((4,1));mu=np.array([7.]);sd=np.array([2.])
    bounds,residual,_=mixture_quantiles(mu,sd,w)
    np.testing.assert_allclose(bounds,np.tile([7-2*Z95,7+2*Z95],(4,1)),atol=1e-8,rtol=0)
    single_error=float(np.max(abs(bounds-np.tile([7-2*Z95,7+2*Z95],(4,1)))))
    # Symmetric, separated components require bimodal quantiles, not moment-Gaussian bounds.
    mu=np.array([-5.,5.]);sd=np.array([.2,.2]);w=np.full((1,2),.5)
    bounds,residual2,_=mixture_quantiles(mu,sd,w)
    np.testing.assert_allclose(bounds[0],[-5-.2*1.6448536269514722,5+.2*1.6448536269514722],atol=1e-8)
    parameter_grid=np.linspace(0.,1.,400);quadrature=np.ones(400);quadrature[[0,-1]]=.5
    uniform=quadrature[None,:]/quadrature.sum()
    uniform_quantiles=discrete_quantiles(parameter_grid,uniform)
    np.testing.assert_allclose(uniform_quantiles,[[.025,.975]],rtol=0,atol=1e-13)
    endpoint_density=np.exp(20*parameter_grid);endpoint_mass=quadrature*endpoint_density;endpoint_mass/=endpoint_mass.sum()
    assert np.argmax(endpoint_mass/quadrature)==399 and np.argmax(endpoint_mass)!=399
    checks.update(single_gaussian_quantile_error=single_error,
                  bimodal_quantile_error=float(np.max(abs(bounds[0]-[-5-.2*1.6448536269514722,5+.2*1.6448536269514722]))),
                  bimodal_cdf_residual=residual2, mixture_quantile_cdf_tolerance=1e-10,
                  uniform_parameter_quantiles=uniform_quantiles.tolist(),endpoint_density_mode_detected=True,
                  cases_outside_prior_retained=True)
    write_json(HERE/'regression_checks.json',checks)


def summarize_propagation(cases,inverse):
    draw_scores=[]
    for (prior,nf,draw,name),g in cases.groupby(['prior','noise_frac','draw','output'],sort=False):
        draw_scores.append(dict(prior=prior,noise_frac=float(nf),draw=int(draw),output=name,
            observed_channel=bool(g.observed_channel.iloc[0]),
            **metrics(g.y_true.to_numpy(),g.y_pred.to_numpy(),low=g.lower95.to_numpy(),high=g.upper95.to_numpy())))
    scores=pd.DataFrame(draw_scores)
    scores.to_csv(HERE/'propagation_output_metrics_by_draw.csv',index=False)
    rows=[]
    for (prior,nf,name),g in scores.groupby(['prior','noise_frac','output'],sort=False):
        row=dict(prior=prior,noise_frac=float(nf),output=name,n_draws=len(g),observed_channel=bool(g.observed_channel.iloc[0]))
        for metric in ('rmse','mae','r2','coverage95','mean_width95'):
            values=g[metric].to_numpy()
            row[metric+'_draw_mean']=float(values.mean())
            row[metric+'_draw_p05']=float(np.quantile(values,.05))
            row[metric+'_draw_p95']=float(np.quantile(values,.95))
        rows.append(row)
    pd.DataFrame(rows).to_csv(HERE/'propagation_output_summary.csv',index=False)
    macro=scores[~scores.observed_channel].groupby(['prior','noise_frac','draw'],sort=False)[
        ['r2','coverage95']].mean().reset_index()
    macro['n_unobserved_outputs']=19
    macro.to_csv(HERE/'propagation_macro19_by_draw.csv',index=False)
    macro_summary=[]
    for (prior,nf),g in macro.groupby(['prior','noise_frac'],sort=False):
        row=dict(prior=prior,noise_frac=float(nf),n_draws=len(g),n_cases=82,n_unobserved_outputs=19)
        for metric in ('r2','coverage95'):
            row[metric+'_draw_mean']=float(g[metric].mean())
            row[metric+'_draw_p05']=float(g[metric].quantile(.05))
            row[metric+'_draw_p95']=float(g[metric].quantile(.95))
        macro_summary.append(row)
    pd.DataFrame(macro_summary).to_csv(HERE/'propagation_macro19_summary.csv',index=False)
    inverse_scores=[]
    for (prior,nf,draw),g in inverse.groupby(['prior','noise_frac','draw'],sort=False):
        row=metrics(g.truth_av.to_numpy(),g.posterior_mean_av.to_numpy(),low=g.lower95_av.to_numpy(),high=g.upper95_av.to_numpy())
        inverse_scores.append(dict(prior=prior,noise_frac=float(nf),draw=int(draw),edge_mode_rate=float(g.posterior_mode_at_edge.mean()),
                                   truths_outside_prior=int(g.truth_outside_prior.sum()),**row))
    pd.DataFrame(inverse_scores).to_csv(HERE/'propagation_inverse_metrics_by_draw.csv',index=False)
    # Paired case bootstrap: sample case IDs jointly across all outputs, never 20x82 rows independently.
    boot=np.random.default_rng(191119).integers(0,82,size=(2000,82))
    bootstrap_rows=[];output_bootstrap_rows=[]
    for prior,g in cases[cases.noise_frac==0].groupby('prior',sort=False):
        ids=sorted(g.case_id.unique());names=[n for n in g.output.unique() if n!='EDV,lv']
        truth=np.column_stack([g[g.output==name].set_index('case_id').loc[ids,'y_true'] for name in names])
        pred=np.column_stack([g[g.output==name].set_index('case_id').loc[ids,'y_pred'] for name in names])
        covered=np.column_stack([g[g.output==name].set_index('case_id').loc[ids,'covered95'] for name in names])
        resampled_truth, resampled_pred=truth[boot],pred[boot]
        rss=np.sum((resampled_pred-resampled_truth)**2,axis=1)
        tss=np.sum((resampled_truth-resampled_truth.mean(axis=1,keepdims=True))**2,axis=1)
        r2=1-rss/tss;coverage=covered[boot].mean(axis=1)
        for name,values in [('macro19_r2',r2.mean(axis=1)),('macro19_coverage95',coverage.mean(axis=1))]:
            bootstrap_rows.append(dict(prior=prior,metric=name,bootstrap_cases=82,bootstrap_replicates=2000,
                case_bootstrap_p025=float(np.quantile(values,.025)),case_bootstrap_p975=float(np.quantile(values,.975))))
        for j,name in enumerate(names):
            for metric,values in [('r2',r2[:,j]),('coverage95',coverage[:,j])]:
                output_bootstrap_rows.append(dict(prior=prior,output=name,metric=metric,bootstrap_cases=82,
                    bootstrap_replicates=2000,case_bootstrap_p025=float(np.quantile(values,.025)),
                    case_bootstrap_p975=float(np.quantile(values,.975))))
    pd.DataFrame(bootstrap_rows).to_csv(HERE/'propagation_zero_noise_case_bootstrap.csv',index=False)
    pd.DataFrame(output_bootstrap_rows).to_csv(HERE/'propagation_output_zero_noise_case_bootstrap.csv',index=False)


def propagation(points,jobs,p=None,o=None,x=None,y=None):
    bundle=joblib.load(HERE/'fixed_split_models.joblib')
    if p is None:p,o,x,y=load_data(DEFAULT_DATA)
    validate_fixed_bundle(bundle,p,o,x,y)
    regression_checks(bundle)
    noise_draws=np.random.default_rng(11).standard_normal((64,82))
    np.save(HERE/'paired_observation_noise_standard_normals.npy',noise_draws)
    output_frames,inverse_frames,diagnostics=[],[],[]
    started=time.perf_counter()
    cache_key=hashlib.sha256((Path(__file__).read_bytes()+str(points).encode()+
                             hashlib.sha256((HERE/'fixed_split_models.joblib').read_bytes()).digest())).hexdigest()[:12]
    cache=HERE/'propagation_cases'/f'grid{points}_{cache_key}';cache.mkdir(parents=True,exist_ok=True)
    for prior in ('training_percentile','training_range'):
        for ci,case in enumerate(bundle['test_cases']):
            target=cache/f'{prior}_case_{int(case):03d}.joblib'
            if target.exists():
                result=joblib.load(target)
            else:
                result=case_propagation(ci,int(case),bundle,prior,points,noise_draws)
                joblib.dump(result,target,compress=3)
            output_frames.append(result[0]);inverse_frames.append(result[1]);diagnostics.append(result[2])
            if ci%10==0:
                print('Propagation',prior,ci+1,'/82',round(time.perf_counter()-started,1),'s',flush=True)
    cases=pd.concat(output_frames,ignore_index=True);inverse=pd.concat(inverse_frames,ignore_index=True)
    pd.concat(diagnostics,ignore_index=True).to_csv(HERE/'mixture_quantile_diagnostics.csv',index=False)
    cases.to_csv(HERE/'propagation_case_draw_output.csv.gz',index=False,compression='gzip')
    inverse.to_csv(HERE/'propagation_case_draw_inverse.csv.gz',index=False,compression='gzip')
    summarize_propagation(cases,inverse)
    # Grid convergence: every case at zero noise; 8 prespecified cases x 3 positive-noise draws at every level.
    convergence=[];dense_outputs=[];dense_inverse=[];dense_diagnostics=[]
    labels,draws=draw_labels()
    selected_draws=(draws==0) | np.isin(draws,[1,63])
    for prior in ('training_percentile','training_range'):
        for ci,case in enumerate(bundle['test_cases']):
            ref=cases[(cases.prior==prior)&(cases.case_id==case)]
            big,big_inverse,big_diagnostics=case_propagation(ci,int(case),bundle,prior,800,noise_draws,
                                                           draw_mode='convergence' if ci<8 else 'zero')
            dense_outputs.append(big);dense_inverse.append(big_inverse);dense_diagnostics.append(big_diagnostics)
            joined=big.merge(ref,on=['prior','case_id','noise_frac','draw','output'],suffixes=('_800','_400'))
            ref_inverse=inverse[(inverse.prior==prior)&(inverse.case_id==case)]
            joined_inverse=big_inverse.merge(ref_inverse,on=['prior','case_id','noise_frac','draw'],suffixes=('_800','_400'))
            row=dict(prior=prior,case_id=int(case),compared_rows=len(joined),
                max_predictive_mean_difference=float(abs(joined.y_pred_800-joined.y_pred_400).max()),
                max_interval_endpoint_difference=float(np.maximum(abs(joined.lower95_800-joined.lower95_400),abs(joined.upper95_800-joined.upper95_400)).max()),
                max_interval_endpoint_difference_in_train_sd=float((np.maximum(abs(joined.lower95_800-joined.lower95_400),abs(joined.upper95_800-joined.upper95_400))/joined.train_y_sd_400).max()),
                coverage_decision_changes=int(np.sum(joined.covered95_800!=joined.covered95_400)),
                max_av_mean_difference=float(abs(joined_inverse.posterior_mean_av_800-joined_inverse.posterior_mean_av_400).max()),
                max_av_interval_endpoint_difference=float(np.maximum(abs(joined_inverse.lower95_av_800-joined_inverse.lower95_av_400),
                                                                       abs(joined_inverse.upper95_av_800-joined_inverse.upper95_av_400)).max()),
                av_coverage_decision_changes=int(np.sum(joined_inverse.covered95_av_800!=joined_inverse.covered95_av_400)),
                density_edge_mode_changes=int(np.sum(joined_inverse.posterior_mode_at_edge_800!=joined_inverse.posterior_mode_at_edge_400)))
            convergence.append(row)
            if ci%20==0:
                print('Grid convergence',prior,ci+1,'/82',flush=True)
    pd.DataFrame(convergence).to_csv(HERE/'grid_400_vs_800.csv',index=False)
    pd.concat(dense_outputs,ignore_index=True).to_csv(HERE/'grid800_checked_case_draw_output.csv.gz',index=False,compression='gzip')
    pd.concat(dense_inverse,ignore_index=True).to_csv(HERE/'grid800_checked_case_draw_inverse.csv.gz',index=False,compression='gzip')
    pd.concat(dense_diagnostics,ignore_index=True).to_csv(HERE/'mixture_quantile_diagnostics_800.csv',index=False)
    write_json(HERE/'propagation_completion.json',dict(status='COMPLETE',grid_points=points,
        prior_primary='training_percentile',prior_sensitivity='training_range',noise_fractions=NOISE,
        positive_noise_draws=64,noise_seed=11,distinct_cases=82,outputs=20,unobserved_primary_outputs=19,
        rows=len(cases),inverse_rows=len(inverse),elapsed_seconds=time.perf_counter()-started,
        parameter_quadrature='trapezoidal half-weight endpoints; uniform prior density',
        parameter_intervals='exact integration and inversion of piecewise-linear nodal posterior density',
        parameter_mode='argmax nodal density after removing trapezoidal quadrature factors',
        output_intervals='direct Gaussian-mixture CDF inversion; interpolation + safeguarded Newton; CDF residual <=1e-10',
        observed_edv='Gaussian-conditioned observation reconstruction, excluded from predictive aggregates',
        positive_noise_summary='5th–95th draw percentiles over the same82cases; descriptive noise variation',
        bootstrap='2000 paired case resamples at zero noise; all19outputs resampled jointly',bootstrap_seed=191119,
        other_inputs='44 remaining simulator parameters fixed at known test values',
        uncertainty_exclusions=['cross-output GP error covariance','other input uncertainty','clinical model discrepancy','anatomical variation']))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['fixed','cv','propagation','all'],default='all')
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--grid',type=int,default=400)
    args=parser.parse_args()
    if args.jobs<1:parser.error('--jobs must be a positive integer')
    if args.grid!=400:parser.error('The prespecified primary grid is 400; the convergence check uses 800 internally.')
    p,o,x,y=load_data(args.data)
    versions={'python':platform.python_version()}
    for name in ['numpy','pandas','scipy','scikit-learn','joblib']:
        versions[name]=importlib.metadata.version(name)
    write_json(HERE/'versions.json',versions)
    write_json(HERE/'protocol.json',dict(case_id='zero-based original CSV row0–406',fold='zero-based0–4',
        repeat='zero-based0–2',outer_seeds=SEEDS,cv_folds_per_repeat=5,output_models='20 independent scalar GPs',
        kernel='Constant(1,[1e-3,1e3])*Matern(1,[1e-2,1e5],nu2.5)+White(.01,[1e-8,10])',
        normalize_y=True,alpha=1e-10,n_restarts_optimizer=3,optimizer_random_state=0,
        train_y_sd='population SD(ddof0), training rows only',preprocessing='StandardScaler fit training rows only',
        fixed_split_seed=7,n_train=325,n_test=82,source_hashes={name:hashlib.sha256((args.data/name).read_bytes()).hexdigest()
        for name in ['parameters.csv','outputs.csv']},noise_seed=11,positive_noise_draws=64,noise_fractions=NOISE,
        grid=args.grid,quadrature='trapezoidal endpoint half weights',jobs=args.jobs,
        thread_environment={name:os.getenv(name) for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}))
    if args.stage in ['fixed','all']:fixed_split(p,o,x,y)
    if args.stage in ['cv','all']:cross_validate(p,o,x,y,args.jobs)
    if args.stage in ['propagation','all']:propagation(args.grid,args.jobs,p,o,x,y)


if __name__=='__main__':
    main()
