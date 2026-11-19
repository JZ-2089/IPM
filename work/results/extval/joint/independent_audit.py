"""Independent checks of the corrected joint experiment and its exported metrics."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.stats import multivariate_normal
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

import corrected_joint as implementation

HERE = Path(__file__).resolve().parent


def save(value, name):
    (HERE/name).write_text(json.dumps(value, indent=2)+"\n",encoding="utf-8")


def independent_quantile(axis, normalized_density, q):
    cdf = cumulative_trapezoid(normalized_density, axis, initial=0)
    cdf /= cdf[-1]
    def objective(value):
        index = min(np.searchsorted(axis,value,side="right")-1,len(axis)-2)
        index = max(index,0)
        length = value-axis[index]
        slope = (normalized_density[index+1]-normalized_density[index])/(axis[index+1]-axis[index])
        return cdf[index] + normalized_density[index]*length + .5*slope*length*length-q
    return brentq(objective,axis[0],axis[-1],xtol=1e-13)


def main():
    P,O,X,Y,train,test = implementation.data()
    fit = json.loads((HERE/"fit_metadata.json").read_text())
    fits = pd.read_csv(HERE/"gp_fits.csv")
    assert len(fits)==48 and fits.optimizer_starts.eq(4).all()
    assert fits.stage.value_counts().to_dict()=={"inner_oof":40,"outer":8}
    assert fit["train_source_rows"]==train.tolist() and fit["test_source_rows"]==test.tolist()
    oof = pd.read_csv(HERE/"nested_oof_residuals.csv")
    assert len(oof)==325*8
    for inner in fit["inner_splits"]:
        tr,va = inner["train_source_rows"],inner["validation_source_rows"]
        assert set(tr).isdisjoint(va) and set(tr+va)==set(train)
        assert set(tr+va).isdisjoint(test)
        actual=StandardScaler().fit(X[tr])
        assert np.max(np.abs(actual.mean_-inner["scaler_mean"]))<1e-12
        assert np.max(np.abs(actual.scale_-inner["scaler_scale"]))<1e-12
    residual=oof.pivot(index="case",columns="output",values="residual")[implementation.OUTPUTS].to_numpy()
    standardized=(residual-residual.mean(axis=0))/residual.std(axis=0,ddof=1)
    cov=LedoitWolf().fit(standardized).covariance_
    corr=cov/np.sqrt(np.outer(np.diag(cov),np.diag(cov)))
    recorded=pd.read_csv(HERE/"residual_correlation.csv",index_col=0).to_numpy()
    corr_error=float(np.max(np.abs(corr-recorded)))
    assert corr_error<1e-12

    # Independent scipy distribution check, plus invariance to output-unit conversion.
    rng=np.random.default_rng(4701)
    sd=np.exp(rng.normal(size=(7,3)))
    R=np.array([[1,.5,-.2],[.5,1,.1],[-.2,.1,1]])
    noise=np.array([.1,.3,.5]);mu=rng.normal(size=(7,3));obs=rng.normal(size=(4,3))
    actual=implementation.likelihood(obs,mu,sd,noise,R)
    expected=np.column_stack([multivariate_normal.logpdf(obs,mean=mu[g],cov=np.diag(sd[g])@R@np.diag(sd[g])+np.diag(noise**2)) for g in range(7)])
    likelihood_error=float(np.max(np.abs(actual-expected)))
    assert likelihood_error<1e-11
    unit=np.array([1000,.001,5.])
    scaled=implementation.likelihood(obs*unit,mu*unit,sd*unit,noise*unit,R)
    likelihood_unit_error=float(np.max(np.abs(scaled-actual+np.log(unit).sum())))
    assert likelihood_unit_error<1e-10
    axis=np.linspace(0,1,61)
    triangular=implementation.marginal_stats(axis,(2*axis)[None,:])
    triangular_error=max(abs(triangular["lower95"][0]-np.sqrt(.025)),abs(triangular["upper95"][0]-np.sqrt(.975)))
    assert triangular_error<1e-12
    numerical={"status":"PASS","nested_fits":48,"nested_oof_records":len(oof),
               "outer_holdout_ids_disjoint":True,"inner_scaler_recomputed_from_training_only":True,
               "independent_residual_correlation_max_abs_error":corr_error,
               "scipy_logpdf_max_abs_error":likelihood_error,
               "output_unit_loglikelihood_invariance_max_abs_error":likelihood_unit_error,
               "triangular_density_quantile_max_abs_error":triangular_error}
    common=HERE.parent/"gp/fixed_split_models.joblib"
    if common.exists():
        bundle=joblib.load(common)
        kernel_error=max(float(np.max(np.abs(np.asarray(theta)-bundle["models"][name].kernel_.theta))) for name,theta in zip(fit["output_names"],fit["outer_theta"]))
        assert kernel_error<1e-12
        assert fit["train_source_rows"]==list(bundle["train_cases"])
        assert fit["test_source_rows"]==list(bundle["test_cases"])
        numerical["common_gp_branch_max_abs_kernel_theta_difference"]=kernel_error
    save(numerical,"independent_numerics_audit.json")

    completed=[];metric_errors=[];posterior_checks=[]
    for directory in sorted(HERE.glob("evaluation_*")):
        if not (directory/"completed.json").exists():
            continue
        config=json.loads((directory/"completed.json").read_text())
        cases=pd.read_csv(directory/"case_draw_results.csv")
        metrics=pd.read_csv(directory/"metrics_by_draw.csv").set_index(["strategy","noise_frac","draw"])
        assert len(cases)==82*6*321 and not cases.duplicated(["strategy","noise_frac","draw","case"]).any()
        assert set(cases.case)==set(test)
        error_max=0.
        for (strategy,nf,draw),block in cases.groupby(["strategy","noise_frac","draw"],sort=False):
            assert len(block)==82
            assert (nf==0 and draw==0) or (nf>0 and 0<=draw<64)
            for parameter in ("av","loading"):
                if block[parameter+"_mean"].isna().all():continue
                e=block[parameter+"_mean"].to_numpy()-block["truth_"+parameter].to_numpy()
                lower,upper=block[parameter+"_lower95"].to_numpy(),block[parameter+"_upper95"].to_numpy()
                covered=(lower<=block["truth_"+parameter]) & (block["truth_"+parameter]<=upper)
                estimates={"mae":np.mean(np.abs(e)),"bias":np.mean(e),"rmse":np.sqrt(np.mean(e*e)),
                           "coverage95":covered.mean(),"mean_width95":np.mean(upper-lower)}
                for suffix,value in estimates.items():
                    expected=metrics.loc[(strategy,nf,draw),parameter+"_"+suffix]
                    error_max=max(error_max,abs(float(value)-float(expected)))
        assert error_max<1e-12
        completed.append(directory.name)
        metric_errors.append({"evaluation":directory.name,"rows":len(cases),"metrics_max_abs_error":error_max})

        # Rebuild three zero-noise corrected full-BiV posteriors from query caches independently.
        with np.load(HERE/f"queries_{config['prior']}_{config['grid']}.npz") as query:
            av,loading=query["av_axis"],query["load_axis"]
            for local in (0,30,81):
                m,s=query["mu"][local],query["sd"][local]
                covariance=s[:,:,None]*recorded[None,:,:]*s[:,None,:]
                residual_y=Y[test[local]][None,:]-m
                solution=np.linalg.solve(covariance,residual_y[...,None])[...,0]
                quadratic=np.sum(residual_y*solution,axis=1)
                log_like=-.5*(quadratic+np.linalg.slogdet(covariance)[1]+8*np.log(2*np.pi))
                density=np.exp(log_like-log_like.max()).reshape(len(av),len(loading))
                normalizer=np.trapezoid(np.trapezoid(density,loading,axis=1),av)
                density/=normalizer
                av_density=np.trapezoid(density,loading,axis=1)
                load_density=np.trapezoid(density,av,axis=0)
                exported=cases[cases.strategy.eq("BiV8 correlation-aware") & cases.noise_frac.eq(0) & cases.case.eq(test[local])].iloc[0]
                differences=[]
                for parameter,axis1,values in (("av",av,av_density),("loading",loading,load_density)):
                    for suffix,value in (("mean",np.trapezoid(axis1*values,axis1)),
                                         ("lower95",independent_quantile(axis1,values,.025)),
                                         ("upper95",independent_quantile(axis1,values,.975))):
                        differences.append(abs(float(exported[parameter+"_"+suffix])-float(value)))
                maximum=max(differences)
                assert maximum<1e-10
                posterior_checks.append({"evaluation":directory.name,"case":int(test[local]),"strategy":"BiV8 correlation-aware",
                                         "max_abs_marginal_statistic_error":maximum})
    pd.DataFrame(metric_errors).to_csv(HERE/"independent_metric_audit.csv",index=False)
    pd.DataFrame(posterior_checks).to_csv(HERE/"independent_posterior_audit.csv",index=False)
    report={"status":"PASS","completed_evaluations":completed,"metrics_checks":metric_errors,
            "posterior_checks":len(posterior_checks),"numerical_checks":numerical}
    save(report,"independent_audit.json")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
