"""Test which replay question helps estimate subsequent suppression (one answer per call)."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from evaluate_passive_models import PRIVATE, RESULT

def main():
    f = pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").reset_index(drop=True)
    pid = f.worker.to_numpy()
    people = np.unique(pid)
    minutes = f.elapsed.to_numpy()/60
    x = np.column_stack([f.later, f.order, f.order*f.later, minutes, minutes**2])
    y = f[["suppression","stress"]].to_numpy()
    @lru_cache(None)
    def residual(excluded):
        train = ~np.isin(pid, excluded)
        z = (x-x[train].mean(0))/x[train].std(0)
        pred = Ridge(alpha=.03*train.sum()).fit(z[train],y[train]).predict(z)
        return y-pred
    rows = []
    for person in people:
        out = residual((person,))
        for start in (65,125):
            anchors,targets = [],[]
            for donor in people[people!=person]:
                r = residual(tuple(sorted((person,donor))))
                for call in (0,1):
                    group = (pid==donor)&(f.later==call)
                    anchors.append(r[group&(f.elapsed==55)].reshape(2))
                    targets.append(np.median(r[group&(f.elapsed>=start),0]))
            answers = np.asarray(anchors)
            targets = np.asarray(targets)
            for call in (0,1):
                group = (pid==person)&(f.later==call)
                anchor = out[group&(f.elapsed==55)].reshape(2)
                test = group&(f.elapsed>=start)
                base = y[test,0]-out[test,0]
                models = {"Clock":0., "Original exact offset":anchor[0]}
                for col,source in enumerate(["Suppression","Stress"]):
                    v = answers[:,col]
                    # The same two decoders are fit separately for each source.
                    slope = Ridge(alpha=.03*len(v)).fit(v.reshape(-1,1),targets)
                    models[source+" exact"] = slope.predict([[anchor[col]]])[0]
                    cutoff = np.median(v)
                    branch = (v>=cutoff)==(anchor[col]>=cutoff)
                    models[source+" binary"] = np.median(targets[branch])
                for model,offset in models.items():
                    err = np.clip(base+offset,1,20)-y[test,0]
                    rows.append((person,start,model,len(err),np.abs(err).sum(),np.square(err).sum()))
    df = pd.DataFrame(rows,columns=["worker","start","model","n","abs","sq"])
    scores = df.groupby(["worker","start","model"],as_index=False)[["n","abs","sq"]].sum()
    scores["mae"] = scores["abs"]/scores.n
    scores["rmse"] = np.sqrt(scores.sq/scores.n)
    scores.to_csv(PRIVATE/"rating_specificity_workers.csv",index=False)
    summary = scores.groupby(["start","model"]).agg(mae=("mae","mean"),rmse=("rmse","mean"),workers=("worker","nunique"),windows=("n","sum"))
    summary.to_csv(RESULT/"rating_specificity.csv")
    pairs = []
    rng = np.random.default_rng(2026)
    for start,g in scores.groupby("start"):
        wide = g.pivot(index="worker",columns="model",values="mae")
        for fmt in ("exact","binary"):
            d = wide["Stress "+fmt]-wide["Suppression "+fmt]
            lo,hi = np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
            pairs.append((start,fmt,d.mean(),lo,hi,(d>0).sum()))
    intervals = pd.DataFrame(pairs,columns=["start","format","stress_minus_suppression","low","high","workers_favoring_suppression"])
    intervals.to_csv(RESULT/"rating_specificity_intervals.csv",index=False)
    assert abs(summary.loc[(65,"Original exact offset"),"mae"]-3.19320848)<1e-5
    print(summary.round(3));print(intervals.round(3).to_string(index=False))
if __name__=="__main__":
    main()


