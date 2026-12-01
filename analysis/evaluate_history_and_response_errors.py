"""Use a previous call to set or interpret one threshold question in a new call."""
import numpy as np
import pandas as pd
from functools import lru_cache
from sklearn.linear_model import Ridge
from evaluate_passive_models import PRIVATE, RESULT

def run():
    frame = pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").reset_index(drop=True)
    people = frame.worker.to_numpy()
    workers = np.unique(people)
    t = frame.elapsed.to_numpy()
    later = frame.later.to_numpy()
    minutes = t/60
    x = np.column_stack([later, frame.order, later*frame.order, minutes, minutes**2])
    y = frame.suppression.to_numpy()
    anchors = np.array([[np.flatnonzero((people==w)&(later==call)&(t==55)).item()
                         for call in (0,1)] for w in workers])

    @lru_cache(None)
    def baseline(excluded):
        keep = ~np.isin(people,excluded)
        scale = x[keep].std(axis=0)
        xx = (x-x[keep].mean(axis=0))/np.where(scale>0,scale,1)
        return Ridge(alpha=.03*keep.sum()).fit(xx[keep],y[keep]).predict(xx)

    rows = []
    for i,worker in enumerate(workers):
        other = np.flatnonzero(workers!=worker)
        residuals = np.array([y[anchors[j]]-baseline(tuple(sorted([worker,workers[j]])))[anchors[j]]
                              for j in other])
        prior_train, current_train = residuals.T
        base = baseline((worker,))
        prior, current = y[anchors[i]]-base[anchors[i]]
        # Fixed half-weight is a prespecified compromise between ignoring and copying history.
        # Crossing the threshold and decoder choices isolates the two uses of history.
        corrections = {"Timing only":(0,0),"Previous rating":(prior,prior),
                       "Exact current rating":(current,current)}
        for personalize in (False,True):
            historical_shift = .5 if personalize else 0.
            innovation = current_train-historical_shift*prior_train
            cutoff = np.median(innovation)
            train_yes = innovation>=cutoff
            answer = current-historical_shift*prior>=cutoff
            for use_history in (False,True):
                weight = .5 if use_history else 0.
                decoder = current_train-weight*prior_train
                branches = [weight*prior+np.median(decoder[train_yes==b]) for b in (False,True)]
                key = ("History cutoff" if personalize else "Population cutoff") + (" + history decoder" if use_history else " + group decoder")
                corrections[key] = (branches[int(answer)],branches[int(not answer)])
        population_offsets = corrections["Population cutoff + group decoder"]
        corrections["Average of previous and binary corrections"] = tuple(
            .5*(prior+value) for value in population_offsets)
        for horizon in (65,125):
            mask = (people==worker)&(later==1)&(t>=horizon)
            assert mask.any()
            for name,(offset,flipped) in corrections.items():
                err = np.clip(base[mask]+offset,1,20)-y[mask]
                wrong = np.clip(base[mask]+flipped,1,20)-y[mask]
                for noise in (0,.1,.2):
                    rows.append(dict(worker=worker,horizon=horizon,flip=noise,model=name,n=mask.sum(),
                          mae=(1-noise)*abs(err).mean()+noise*abs(wrong).mean(),
                          mse=(1-noise)*np.mean(err**2)+noise*np.mean(wrong**2)))
    scored=pd.DataFrame(rows)
    scored.to_csv(PRIVATE/"history_question_workers.csv",index=False)
    rng=np.random.default_rng(42)
    output=[]
    for (horizon,noise),part in scored.groupby(["horizon","flip"]):
        wide=part.pivot(index="worker",columns="model",values="mae")
        for name,g in part.groupby("model"):
            for reference in ("Population cutoff + group decoder","Population cutoff + history decoder","Average of previous and binary corrections","Previous rating"):
                difference=wide[name]-wide[reference]
                low,high=np.quantile(rng.choice(difference,(5000,len(difference))).mean(1),[.025,.975])
                output.append(dict(horizon=horizon,flip=noise,model=name,reference=reference,mae=g.mae.mean(),
                                  rmse=np.sqrt(g.mse).mean(),delta=difference.mean(),low=low,high=high,
                                  better=(difference < -1e-10).sum(),workers=len(g),windows=g.n.sum()))
    result=pd.DataFrame(output)
    result.to_csv(RESULT/"history_question.csv",index=False)
    primary=result.query("horizon==65 and flip==0 and reference=='Population cutoff + history decoder'")
    assert abs(primary.loc[primary.model=="Exact current rating","mae"].item()-2.9271)<.001
    print(primary[["model","mae","low","high","better"]].round(3).to_string(index=False))
if __name__=="__main__":
    run()



