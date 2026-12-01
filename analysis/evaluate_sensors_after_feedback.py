"""Test contemporaneous physiology after one exact rating using matched future windows."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from evaluate_passive_models import PRIVATE, RESULT, design
from calibrate_from_one_rating import context

def run():
    keys = ["worker", "later"]
    f = pd.read_csv(PRIVATE / "windows_10s.csv").query("valid").merge(
        pd.read_csv(PRIVATE / "extra_signals.csv"), on=keys + ["elapsed"], validate="one_to_one")
    f["minutes"] = f.elapsed / 60
    f["minutes2"] = f.minutes ** 2
    f["interaction"] = f.order * f.later
    clock = ["order", "later", "interaction", "minutes", "minutes2"]
    groups = {"Heart rate and skin conductance":["HR","eda"], "EEG":["theta","alpha","beta"]}
    signals = groups["Heart rate and skin conductance"] + groups["EEG"]
    anchor = f[f.elapsed == 55].set_index(keys)
    future = f[f.elapsed >= 65].copy().reset_index(drop=True)
    for col in signals:
        future[col] = future[col].to_numpy() - anchor[col].reindex(pd.MultiIndex.from_frame(future[keys])).to_numpy()
    rows = []
    for worker, test in future.groupby("worker"):
        tr = f.index[f.worker != worker]
        base = context(f, tr, f.index, clock)
        pred = f.assign(b=base)
        offsets = pred[pred.elapsed==55].set_index(keys).eval("suppression-b")
        later = pred[pred.elapsed>=65].copy()
        later["estimate"] = later.b.to_numpy()+offsets.reindex(pd.MultiIndex.from_frame(later[keys])).to_numpy()
        est = later.estimate.to_numpy()
        train = future.index[future.worker != worker]
        for name, cols in {"Rating and timing":[], **groups,"Both sensor groups":signals}.items():
            prediction = est[test.index].copy()
            if cols:
                x = design(future, cols, train)
                correction = Ridge(alpha=.03*len(train),fit_intercept=False).fit(
                    x[train],future.suppression.iloc[train]-est[train])
                prediction += correction.predict(x[test.index])
            mae = abs(np.clip(prediction,1,20)-test.suppression).mean()
            rows.append(dict(worker=worker,model=name,mae=mae,windows=len(test)))
    scores = pd.DataFrame(rows)
    wide = scores.pivot(index="worker",columns="model",values="mae")
    rng = np.random.default_rng(2401)
    summary = []
    for name in wide:
        d = wide[name]-wide["Rating and timing"]
        low,high = np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
        summary.append(dict(model=name,mae=wide[name].mean(),difference=d.mean(),low=low,high=high,
                            improved=(d<0).sum(),workers=len(wide),windows=scores[scores.model==name].windows.sum()))
    table = pd.DataFrame(summary)
    table.to_csv(RESULT/"physiology_after_rating.csv",index=False)
    print(table.to_string(index=False))

if __name__=="__main__":
    run()

