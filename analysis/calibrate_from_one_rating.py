"""Separate feedback budget: one observed window per call, later windows only."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from evaluate_passive_models import PRIVATE, RESULT, design, CONTEXT


def context(frame, tr, te,columns=CONTEXT):
    x=design(frame,columns,tr)
    return Ridge(alpha=.03*len(tr)).fit(x[tr],frame.suppression.iloc[tr]).predict(x[te])


def run():
    f=pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").reset_index(drop=True)
    f["phase_sq"]=f.phase**2
    f["sequence_interaction"]=f.order*f.later
    f["minutes"]=f.elapsed/60
    f["minutes_sq"]=f.minutes**2
    clock_cols=["later","order","sequence_interaction","minutes","minutes_sq"]
    y=f.suppression.to_numpy()
    records=[]
    for pid,test in f.groupby("worker"):
        te=test.index.to_numpy()
        tr=f.index[f.worker!=pid].to_numpy()
        baseline=np.empty(len(f))
        baseline[te]=context(f,tr,te)
        clock=context(f,tr,np.arange(len(f)),clock_cols)
        for other,validation in f.iloc[tr].groupby("worker"):
            inner=tr[f.worker.iloc[tr].to_numpy()!=other]
            baseline[validation.index]=context(f,inner,validation.index.to_numpy())
        for when in [25,55]:
            # First valid window centered at or after the requested elapsed time.
            sample=f.loc[f.elapsed>=when].copy()
            anchor=sample.groupby(["worker","later"]).elapsed.transform("min")
            index=sample.loc[sample.elapsed==anchor].set_index(["worker","later"]).index
            locations=pd.Series(sample.loc[sample.elapsed==anchor].index,index=index)
            future=sample.loc[sample.elapsed>anchor]
            idx=future.index.to_numpy()
            first=locations.reindex(pd.MultiIndex.from_frame(future[["worker","later"]])).to_numpy()
            lag=(f.elapsed.to_numpy()[idx]-f.elapsed.to_numpy()[first])/60
            offset=y[first]-baseline[first]
            # Coefficient can decay smoothly with time; both terms learned on other workers.
            features=np.column_stack([offset,offset*np.exp(-lag)])
            train=f.worker.to_numpy()[idx]!=pid
            fit=Ridge(alpha=.1*train.sum(),fit_intercept=False).fit(features[train],(y[idx]-baseline[idx])[train])
            fixed=Ridge(alpha=.1*train.sum(),fit_intercept=False).fit(offset[train,None],(y[idx]-baseline[idx])[train])
            mask=~train
            methods={"Context alone":baseline[idx],"Repeat check-in":y[first],"Full offset":baseline[idx]+offset,
                     "Clock alone":clock[idx],"Clock plus full offset":clock[idx]+y[first]-clock[first],
                     "Learned constant":baseline[idx]+fixed.predict(offset[:,None]),
                     "Time-dependent offset":baseline[idx]+fit.predict(features)}
            for model,values in methods.items():
                err=np.clip(values[mask],1,20)-y[idx[mask]]
                records.append(dict(worker=pid,window_center_s=when,model=model,windows=len(err),
                                    mae=np.mean(abs(err)),rmse=np.sqrt(np.mean(err**2)),bias=np.mean(err)))
    scores=pd.DataFrame(records)
    scores.to_csv(PRIVATE/"checkin_workers.csv",index=False)
    summary=scores.groupby(["window_center_s","model"])[["mae","rmse","bias"]].mean()
    summary.to_csv(RESULT/"checkin_metrics.csv")
    comparisons=[];rng=np.random.default_rng(2401)
    for when,g in scores.groupby("window_center_s"):
        wide=g.pivot(index="worker",columns="model",values="mae")
        for ref in ["Context alone","Repeat check-in","Full offset","Learned constant","Clock plus full offset"]:
            delta=wide["Time-dependent offset"]-wide[ref]
            lo,hi=np.quantile(rng.choice(delta,(5000,len(delta))).mean(axis=1),[.025,.975])
            comparisons.append(dict(window_center_s=when,reference=ref,delta_mae=delta.mean(),low=lo,high=hi,
                                    workers_improved=(delta<0).sum(),workers=len(delta)))
    pd.DataFrame(comparisons).to_csv(RESULT/"checkin_intervals.csv",index=False)
    print(summary.round(3).to_string())


if __name__=="__main__":
    run()

