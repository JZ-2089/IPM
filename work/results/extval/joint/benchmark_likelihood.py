"""Check an algebraically equivalent batched likelihood acceleration."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import json,time
import numpy as np
import pandas as pd
import corrected_joint as joint


def fast_likelihood(obs,mu,sd,noise_sd,corr):
    d=len(noise_sd)
    if np.array_equal(corr,np.eye(d)):
        variance=sd**2+noise_sd**2
        center=obs.mean(axis=0)
        yc=obs-center
        mc=mu-center
        inverse=1/variance
        quadratic=(mc*mc*inverse).sum(axis=1)[None,:]-2*yc@(mc*inverse).T+(yc*yc)@inverse.T
        logdet=np.log(variance).sum(axis=1)
    else:
        covariance=joint.covariance(sd,noise_sd,corr)
        sign,logdet=np.linalg.slogdet(covariance)
        assert np.all(sign>0)
        inverse=np.linalg.inv(covariance)
        center=obs.mean(axis=0)
        yc,mc=obs-center,mu-center
        inverse_mu=np.einsum('gij,gj->gi',inverse,mc,optimize=True)
        i,j=np.triu_indices(d)
        features=yc[:,i]*yc[:,j]*np.where(i==j,1.,2.)
        quadratic=(mc*inverse_mu).sum(axis=1)[None,:]-2*yc@inverse_mu.T+features@inverse[:,i,j].T
    return -.5*(quadratic+logdet[None,:]+d*np.log(2*np.pi))


def main():
    _,_,X,Y,tr,te=joint.data()
    q=np.load(joint.HERE/'queries_training_range_121.npz')
    mu,sd=q['mu'][0],q['sd'][0]
    corr=pd.read_csv(joint.HERE/'residual_correlation.csv',index_col=0).to_numpy()
    z=np.load(joint.HERE/'observation_noise_standard_normals.npz')['z'][:,0,:]
    noise=.05*Y[tr].std(axis=0)
    obs=Y[te[0]][None,:]+noise[None,:]*z
    rows=[]
    for name,R in [('independent',np.eye(8)),('correlated',corr)]:
        times=[]
        for fn in (joint.likelihood,fast_likelihood):
            t=time.perf_counter()
            for _ in range(3):value=fn(obs,mu,sd,noise,R)
            times.append((time.perf_counter()-t)/3)
            if fn==joint.likelihood:old=value
        err=float(np.max(np.abs(value-old)))
        assert err<1e-10
        rows.append({'mode':name,'original_seconds':times[0],'accelerated_seconds':times[1],'speed_ratio':times[0]/times[1],'max_abs_loglikelihood_difference':err})
    joint.save_json(joint.HERE/'likelihood_acceleration_check.json',rows)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
