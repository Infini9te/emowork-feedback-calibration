"""Same future windows and same simple clock model; vary source of feedback."""
import numpy as np
import pandas as pd
from calibrate_from_one_rating import context
from evaluate_passive_models import PRIVATE,RESULT


def run():
    f=pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").reset_index(drop=True)
    f["sequence_interaction"]=f.order*f.later
    f["minutes"]=f.elapsed/60
    f["minutes_sq"]=f.minutes**2
    cols=["later","order","sequence_interaction","minutes","minutes_sq"]
    rows=[]
    for pid,g in f.groupby("worker"):
        idx=g.index.to_numpy()
        g=g.copy()
        g["clock"]=context(f,f.index[f.worker!=pid],idx,cols)
        for when in (25,55):
            prior=g[(g.later==0)&(g.elapsed>=when)].iloc[0]
            current=g[(g.later==1)&(g.elapsed>=when)].iloc[0]
            for horizon in (65,125):
                future=g[(g.later==1)&(g.elapsed>=horizon)&(g.elapsed>current.elapsed)]
                if future.empty:
                    continue
                for method,offset in [("No rating",0),("Earlier call",prior.suppression-prior.clock),
                                      ("Current call",current.suppression-current.clock)]:
                    pred=(future.clock+offset).clip(1,20)
                    rows.append(dict(worker=pid,when=when,horizon=horizon,method=method,windows=len(future),
                                     mae=abs(pred-future.suppression).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(PRIVATE/"transfer_workers.csv",index=False)
    summary=df.groupby(["when","horizon","method"]).agg(mae=("mae","mean"),workers=("worker","nunique"),windows=("windows","sum"))
    summary.to_csv(RESULT/"transfer_metrics.csv")
    ci=[];rng=np.random.default_rng(2401)
    for (when,horizon),g in df.groupby(["when","horizon"]):
        wide=g.pivot(index="worker",columns="method",values="mae")
        for other in ("No rating","Earlier call"):
            delta=wide["Current call"]-wide[other]
            lo,hi=np.quantile(rng.choice(delta,(5000,len(delta))).mean(axis=1),[.025,.975])
            ci.append(dict(when=when,horizon=horizon,comparison=other,delta=delta.mean(),low=lo,high=hi))
    pd.DataFrame(ci).to_csv(RESULT/"transfer_intervals.csv",index=False)
    print(summary.round(3).to_string())


if __name__=="__main__":
    run()

