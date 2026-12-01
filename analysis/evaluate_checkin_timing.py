"""Equal-horizon tests of feedback timing, budgets and rating-conditioned trajectories."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from calibrate_from_one_rating import context
from evaluate_passive_models import PRIVATE, RESULT, design

KEYS=["worker","later"]
ANCHORS=[15,25,35,45,55]
CLOCK=["order","later","interaction","minutes","minutes2"]


def transition(anchor, elapsed, now):
    # Zero at the observed window. Saturating terms allow bounded changes over time.
    lag=(elapsed-now)/60
    basis=np.array([1-np.exp(-lag),1-np.exp(-lag/3)])
    return np.r_[basis,basis*(anchor-10)/10]


def run():
    f=pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").copy()
    f["interaction"]=f.order*f.later
    f["minutes"]=f.elapsed/60
    f["minutes2"]=f.minutes**2
    groups={k:g.set_index("elapsed",drop=False) for k,g in f.groupby(KEYS)}
    assert all(set(ANCHORS)<=set(g.index) for g in groups.values())
    rows=[];choices=[]
    for pid in f.worker.unique():
        train=f.index[f.worker!=pid].to_numpy()
        clock=context(f,train,f.index.to_numpy(),CLOCK)
        f["clock"]=clock
        # Candidate switch targets are built exclusively from other workers' calls.
        tx=[];ty=[];features=[];targets=[]; loss25=[];loss55=[]
        for (worker,_),g0 in f[f.worker!=pid].groupby(KEYS):
            g=g0.set_index("elapsed");later=g[g.index>=65]
            losses={}
            for a in ANCHORS:
                point=g.loc[a]
                estimate=later.clock+point.suppression-point.clock
                losses[a]=abs(estimate.clip(1,20)-later.suppression).mean()
                xx=np.stack([transition(point.suppression,t,a) for t in later.index])
                tx.extend(xx);ty.extend(later.suppression-point.suppression)
            features.append(early(g));targets.append(losses[25]-losses[55])
            loss25.append(losses[25]);loss55.append(losses[55])
        model=Ridge(alpha=len(tx)*.002,fit_intercept=False).fit(tx,ty)
        F=np.array(features);mu=F.mean(0);sd=np.maximum(F.std(0),1e-6)
        policy=Ridge(alpha=len(F)).fit((F-mu)/sd,targets)
        for (_,position),g0 in f[f.worker==pid].groupby(KEYS):
            g=g0.set_index("elapsed"); adaptive=55 if policy.predict(((early(g)-mu)/sd)[None,:])[0]>0 else 25
            bestfixed=55 if np.mean(loss55)<np.mean(loss25) else 25
            choices.append(dict(worker=pid,later=position,adaptive=adaptive,training_fixed=bestfixed))
            residual=g.suppression-g.clock
            for horizon in (65,95,125):
                fut=g[g.index>=horizon]
                if fut.empty:continue
                predictions={"Clock":fut.clock,"Adaptive 25 or 55":fut.clock+residual[adaptive],
                             "Training-selected fixed":fut.clock+residual[bestfixed],
                             "Two-rating average":fut.clock+residual.loc[[25,55]].mean(),
                             "Repeat 55":np.full(len(fut),g.loc[55,"suppression"])}
                for a in ANCHORS:
                    predictions[f"Offset {a}"]=fut.clock+residual[a]
                a=55;anchor=g.loc[a,"suppression"]
                predictions["Conditioned change 55"]=anchor+model.predict(np.stack([transition(anchor,t,a) for t in fut.index]))
                for name,p in predictions.items():
                    e=np.clip(np.asarray(p),1,20)-fut.suppression.to_numpy()
                    rows.append(dict(worker=pid,later=position,horizon=horizon,model=name,n=len(e),
                                     sae=sum(abs(e)),sse=sum(e**2),se=sum(e)))
    scores=pd.DataFrame(rows).groupby(["worker","horizon","model"],as_index=False)[["sae","sse","se","n"]].sum()
    scores["mae"]=scores.sae/scores.n;scores["rmse"]=np.sqrt(scores.sse/scores.n);scores["bias"]=scores.se/scores.n
    scores.to_csv(PRIVATE/"extended_worker_scores.csv",index=False)
    scores.groupby(["horizon","model"]).agg(mae=("mae","mean"),rmse=("rmse","mean"),bias=("bias","mean"),workers=("worker","size"),windows=("n","sum")).to_csv(RESULT/"timing_budget.csv")
    pd.DataFrame(choices).groupby(["adaptive","training_fixed"]).size().rename("calls").to_csv(RESULT/"timing_choices.csv")
    ci=[];rng=np.random.default_rng(2401)
    for horizon,g in scores.groupby("horizon"):
        w=g.pivot(index="worker",columns="model",values="mae")
        for name in w.columns:
            delta=w[name]-w["Offset 55"];lo,hi=np.quantile(rng.choice(delta,(5000,len(delta))).mean(1),[.025,.975])
            ci.append(dict(horizon=horizon,comparison=name,reference="Offset 55",difference=delta.mean(),low=lo,high=hi,workers_better=(delta<0).sum()))
    pd.DataFrame(ci).to_csv(RESULT/"timing_intervals.csv",index=False)


def early(g):
    a=g.loc[g.index<=25]
    return np.array([a.order.iloc[0],a.later.iloc[0],a.wfraction.mean(),a.cfraction.mean(),a.HR.mean(),a.eda.mean()])


if __name__=="__main__":
    run()

