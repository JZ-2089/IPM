"""Prespecified primary4-start fits are retained;8-start sensitivity on warnings."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
def main():
    started=time.perf_counter()
    folder=HERE/'gp'
    X=pd.read_csv(HERE.parent/'_runtime/data/fourchamber/parameters.csv').to_numpy(float)
    Y=pd.read_csv(HERE.parent/'_runtime/data/fourchamber/outputs.csv')
    splits=json.loads((folder/'splits.json').read_text())['folds']
    events=pd.read_csv(folder/'cv_warnings.csv')
    predictions=pd.read_csv(folder/'oof_predictions.csv')
    rows=[];caught_rows=[];new_predictions=[]
    for _,key in events[['repeat','fold','output']].drop_duplicates().iterrows():
        split=next(s for s in splits if s['repeat']==key['repeat'] and s['fold']==key['fold'])
        tr,te=split['train_cases'],split['test_cases']
        scaler=StandardScaler().fit(X[tr])
        kernel=ConstantKernel(1.,(1e-3,1e3))*Matern(1.,(1e-2,1e5),nu=2.5)+WhiteKernel(.01,(1e-8,10))
        model=GaussianProcessRegressor(kernel=kernel,alpha=1e-10,normalize_y=True,n_restarts_optimizer=7,random_state=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(scaler.transform(X[tr]),Y.loc[tr,key['output']])
        for warning in caught:
            caught_rows.append(dict(repeat=int(key['repeat']),fold=int(key['fold']),output=key['output'],
                                    category=warning.category.__name__,message=str(warning.message)))
        mu,sd=model.predict(scaler.transform(X[te]),return_std=True)
        old=predictions[(predictions.repeat==key['repeat'])&(predictions.fold==key['fold'])&(predictions.output==key['output'])].set_index('case_id').loc[te]
        old_lml=pd.read_csv(folder/'cv_hyperparameters.csv')
        old_lml=old_lml[(old_lml.repeat==key['repeat'])&(old_lml.fold==key['fold'])&(old_lml.output==key['output'])].iloc[0]
        truth=Y.loc[te,key['output']].to_numpy()
        scale=float(Y.loc[tr,key['output']].std(ddof=0))
        record=dict(repeat=int(key['repeat']),fold=int(key['fold']),output=key['output'],
                    primary_optimizer_starts=4,sensitivity_optimizer_starts=8,
                    primary_log_marginal_likelihood=float(old_lml.log_marginal_likelihood),
                    sensitivity_log_marginal_likelihood=float(model.log_marginal_likelihood_value_),
                    lml_improvement=float(model.log_marginal_likelihood_value_-old_lml.log_marginal_likelihood),
                    max_mean_change_physical=float(max(abs(mu-old.y_pred.to_numpy()))),
                    max_mean_change_training_sd=float(max(abs(mu-old.y_pred.to_numpy()))/scale),
                    max_sd_change_training_sd=float(max(abs(sd-old.y_std.to_numpy()))/scale),
                    primary_rmse=float(np.sqrt(np.mean((old.y_pred.to_numpy()-truth)**2))),
                    sensitivity_rmse=float(np.sqrt(np.mean((mu-truth)**2))),
                    coverage_decision_changes=int(np.sum((abs(truth-mu)<=1.959963984540054*sd)!=(abs(truth-old.y_pred.to_numpy())<=1.959963984540054*old.y_std.to_numpy()))),
                    sensitivity_warnings=len(caught),kernel=str(model.kernel_),
                    sensitivity_theta=model.kernel_.theta.tolist())
        rows.append(record)
        for case,y,m,s in zip(te,truth,mu,sd):
            new_predictions.append(dict(repeat=int(key['repeat']),fold=int(key['fold']),output=key['output'],case_id=case,y_true=y,y_pred=m,y_std=s))
        print(record['output'],record['repeat'],record['fold'],'LMLgain',record['lml_improvement'],'maxDelta/SD',record['max_mean_change_training_sd'],flush=True)
    pd.DataFrame(new_predictions).to_csv(HERE/'optimizer_sensitivity_predictions.csv',index=False)
    pd.DataFrame(caught_rows,columns=['repeat','fold','output','category','message']).to_csv(HERE/'optimizer_sensitivity_warnings.csv',index=False)
    result=dict(status='COMPLETE_SENSITIVITY_AUDIT',primary_fits_replaced=False,
                scope='Only primary fits that emitted optimizer warnings; sensitivity analysis, not a replacement CV estimate.',
                primary_warning_messages=len(events),sensitivity_fits=len(rows),results=rows,
                elapsed_seconds=time.perf_counter()-started)
    (HERE/'optimization_sensitivity.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')

if __name__=='__main__': main()
