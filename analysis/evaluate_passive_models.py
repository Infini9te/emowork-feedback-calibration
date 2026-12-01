"""Worker-held-out evaluation of a context model and matched-difference correction."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private_local"
RESULT = ROOT / "results"
VOICE = ["wpitch","wenergy","wfraction","wvariation"]
BODY = ["HR","HRsd","eda","edasd"]
CONTEXT = ["later","order","sequence_interaction","phase","phase_sq","cpitch","cenergy","cfraction","cvariation"]


def pairs(frame, random=False):
    """Label-blind greedy disjoint matching within a call, using fixed tolerances."""
    rng = np.random.default_rng(2401)
    output = []
    for _, call in frame.groupby(["worker","later"]):
        idx = call.index.to_numpy()
        i,j = np.triu_indices(len(idx),1)
        a,b = idx[i],idx[j]
        def difference(column):
            values = frame[column].to_numpy()
            return abs(values[a]-values[b])
        valid = ((frame.wfraction.to_numpy()[a]>=.15)==(frame.wfraction.to_numpy()[b]>=.15))
        distance = np.maximum.reduce([difference("phase")/.35, difference("cfraction")/.30, difference("cenergy")/1.5])
        valid &= distance<=1 if not random else np.ones(len(a),dtype=bool)
        priority = rng.random(len(a)) if random else distance
        used=set()
        for k in np.argsort(priority,kind="stable"):
            u,v=int(a[k]),int(b[k])
            if valid[k] and u not in used and v not in used:
                used.update((u,v))
                output.append((u,v))
    return np.asarray(output,dtype=int).reshape(-1,2)


def design(frame,cols,tr):
    data=frame[cols].copy()
    data=data.fillna(data.iloc[tr].median()).fillna(0)
    return StandardScaler().fit(data.iloc[tr]).transform(data)


def evaluate(seconds,target,group):
    data=pd.read_csv(PRIVATE/f"windows_{seconds}s.csv")
    frame=data.loc[data.valid].reset_index(drop=True).copy()
    frame["sequence_interaction"]=frame.order*frame.later
    frame["phase_sq"]=frame.phase**2
    # Offline: entire held-out call is available, excluding all worker self-ratings.
    centered=[]
    for col in VOICE+BODY:
        name="delta_"+col
        frame[name]=frame[col]-frame.groupby(["worker","later"])[col].transform("median")
        centered.append(name)
    match=pairs(frame); arbitrary=pairs(frame,True)
    y=frame[target].to_numpy()
    outputs={}
    for _, test in frame.groupby(group):
        te=test.index.to_numpy()
        tr=np.setdiff1d(np.arange(len(frame)),te)
        ctx=design(frame,CONTEXT,tr); w=design(frame,centered,tr)
        base=Ridge(alpha=0.03*len(tr)).fit(ctx[tr],y[tr]).predict(ctx)
        def put(name,values):
            outputs.setdefault(name,np.full(len(y),np.nan))[te]=np.clip(values,1,20)
        put("Training mean",np.mean(y[tr]))
        put("Context ridge",base[te])
        for name,ix in [("Sequence and clock",[0,1,2,3,4]),("Customer sound only",[5,6,7,8])]:
            put(name,Ridge(alpha=.03*len(tr)).fit(ctx[tr][:,ix],y[tr]).predict(ctx[te][:,ix]))
        full=np.column_stack([ctx,w])
        for name,features in [("Fusion ridge",full),("Worker ridge",w)]:
            put(name,Ridge(alpha=.03*len(tr)).fit(features[tr],y[tr]).predict(features[te]))
        if seconds==10 and target=="suppression" and group=="worker":
            for name,features in [("Context forest",ctx),("Fusion forest",full)]:
                forest=RandomForestRegressor(n_estimators=60,min_samples_leaf=20,max_features=1.0,random_state=2401,n_jobs=2)
                put(name,forest.fit(features[tr],y[tr]).predict(features[te]))
        shifted=w.copy()
        for _,session in frame.groupby(["worker","later"]):
            idx=session.index.to_numpy()
            shifted[idx]=np.roll(w[idx],len(idx)//2,axis=0)
        for name, pairset, features in [("Matched correction",match,w),("Time-shift control",match,shifted),("Unmatched correction",arbitrary,w),
                                         ("Voice correction",match,w[:,:4]),("Body correction",match,w[:,4:])]:
            a,b=pairset[np.isin(pairset[:,0],tr)].T
            dx=features[a]-features[b]
            residual=y-base
            correction=Ridge(alpha=.15*len(a),fit_intercept=False).fit(dx,residual[a]-residual[b])
            put(name,base[te]+correction.predict(features[te]))
    detail=frame[["worker","actor","later","elapsed",target]].copy()
    for name,values in outputs.items():
        assert np.isfinite(values).all()
        detail[name]=values
    scenario=f"{seconds}s_{target}_heldout_{group}"
    detail.to_csv(PRIVATE/f"predictions_{scenario}.csv",index=False)
    pair_table=pd.DataFrame(match,columns=["a","b"])
    pair_table["worker"]=frame.worker.to_numpy()[match[:,0]]
    pair_table["difference"]=y[match[:,0]]-y[match[:,1]]
    pair_table.to_csv(PRIVATE/f"pairs_{scenario}.csv",index=False)
    records=[]
    for pid,subset in detail.groupby("worker"):
        p=pair_table.loc[pair_table.worker==pid]
        for name,pred in outputs.items():
            yy=subset[target].to_numpy(); pp=subset[name].to_numpy(); err=pp-yy
            row=dict(worker=pid,model=name,experiment=scenario,windows=len(yy),pairs=len(p),
                     mae=np.mean(abs(err)),rmse=np.sqrt(np.mean(err**2)),bias=np.mean(err),
                     spearman=spearmanr(yy,pp).statistic if np.ptp(pp)>1e-8 and np.ptp(yy)>0 else np.nan)
            for margin in [0,1,2]:
                select=p.loc[abs(p.difference)>margin]
                product=(pred[select.a]-pred[select.b])*select.difference
                row[f"pairs_gt{margin}"]=len(select)
                row[f"accuracy_gt{margin}"]=np.mean((product>0).astype(float)+.5*(product==0)) if len(product) else np.nan
            records.append(row)
    return records,dict(experiment=scenario,available=len(data),retained=len(frame),workers=frame.worker.nunique(),
                        calls=frame.groupby(["worker","later"]).ngroups,pairs=len(match),eligible_pairs=(abs(pair_table.difference)>1).sum())


if __name__=="__main__":
    RESULT.mkdir(exist_ok=True)
    records=[]; audits=[]
    for spec in [(10,"suppression","worker"),(20,"suppression","worker"),(10,"stress","worker"),(10,"suppression","actor")]:
        rows,audit=evaluate(*spec);records.extend(rows);audits.append(audit)
    scores=pd.DataFrame(records)
    scores.to_csv(PRIVATE/"scores_by_worker.csv",index=False)
    pd.DataFrame(audits).to_csv(RESULT/"coverage.csv",index=False)
    metrics=["mae","rmse","bias","spearman","accuracy_gt0","accuracy_gt1","accuracy_gt2"]
    summary=scores.groupby(["experiment","model"])[metrics].mean()
    summary.to_csv(RESULT/"metrics.csv")
    rng=np.random.default_rng(2401)
    comparisons=[]
    for exp,block in scores.groupby("experiment"):
        for metric in ["mae","accuracy_gt1"]:
            wide=block.pivot(index="worker",columns="model",values=metric)
            for name in wide:
                diff=(wide[name]-wide["Context ridge"]).dropna().to_numpy()
                boot=rng.choice(diff,(5000,len(diff))).mean(axis=1)
                comparisons.append(dict(experiment=exp,metric=metric,model=name,workers=len(diff),delta=diff.mean(),
                                        low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
    pd.DataFrame(comparisons).to_csv(RESULT/"paired_intervals.csv",index=False)
    print(summary.loc["10s_suppression_heldout_worker"].round(3).to_string())

