"""Compare simulated answer formats on identical windows from new workers."""
import numpy as np
import pandas as pd
from calibrate_from_one_rating import context
from evaluate_passive_models import PRIVATE,RESULT


def learn_binary_question(train,future):
    """Choose how to split the disclosed residual to minimize later-call MAE.

    Each call has equal total weight regardless of duration. Inner validation
    splits workers, and no held-out worker supplies the split or either offset.
    """
    lookup=future.groupby(["worker","later"]).residual.apply(lambda v:v.to_numpy()).to_dict()
    values=train.residual.to_numpy()
    traces=[lookup[(p.worker,p.later)] for p in train.itertuples()]
    people=train.worker.to_numpy()
    folds=np.searchsorted(np.unique(people),people)%5
    def fit(indices,q):
        cut=np.quantile(values[indices],q)
        out=[]
        for right in (False,True):
            ids=indices[(values[indices]>cut)==right]
            if not len(ids):ids=indices
            ys=np.concatenate([traces[i] for i in ids])
            weights=np.concatenate([np.full(len(traces[i]),1/len(traces[i])) for i in ids])
            sort=np.argsort(ys)
            out.append(ys[sort[np.searchsorted(np.cumsum(weights[sort]),weights.sum()/2)]])
        return cut,np.maximum.accumulate(out)
    losses=[]
    candidates=[.25,.375,.5,.625,.75]
    for q in candidates:
        error=[]
        for fold in np.unique(folds):
            cut,shifts=fit(np.flatnonzero(folds!=fold),q)
            for i in np.flatnonzero(folds==fold):
                error.append(np.mean(abs(traces[i]-shifts[int(values[i]>cut)])))
        losses.append(np.mean(error))
    return fit(np.arange(len(values)),candidates[np.argmin(losses)])


def run(group="worker"):
    prefix="" if group=="worker" else "actor_"
    f=pd.read_csv(PRIVATE/"windows_10s.csv").query("valid").reset_index(drop=True)
    f["interaction"]=f.order*f.later;f["minutes"]=f.elapsed/60;f["minutes2"]=f.minutes**2
    cols=["order","later","interaction","minutes","minutes2"]
    rows=[];counts=[]
    for held,g0 in f.groupby(group):
        tr=f.index[f[group]!=held].to_numpy()
        base=np.empty(len(f));base[g0.index]=context(f,tr,g0.index,cols)
        for other,g in f.iloc[tr].groupby(group):
            inner=f.index[(f[group]!=held)&(f[group]!=other)].to_numpy()
            base[g.index]=context(f,inner,g.index,cols)
        ff=f.assign(base=base)
        for when in (25,55):
            anchors=ff[ff.elapsed==when].copy()
            anchors["residual"]=anchors.suppression-anchors.base
            train=anchors[anchors[group]!=held]
            futuretrain=ff[(ff[group]!=held)&(ff.elapsed>=65)].copy()
            futuretrain["residual"]=futuretrain.suppression-futuretrain.base
            threshold,shifts=learn_binary_question(train,futuretrain)
            for _,point in anchors[anchors[group]==held].iterrows():
                pid=point.worker
                formats={"No rating":0,"Exact rating":point.residual,"Rounded rating":round(point.suppression)-point.base}
                formats["Learned binary question"]=shifts[int(point.residual>threshold)]
                donors=train.loc[(train.order==point.order)&(train.later==point.later),"residual"].to_numpy()
                for levels in (2,3,5):
                    for relative in (False,True):
                        # Equal-frequency cuts, and both absolute and relative answers
                        # get the same number of categories and the same offset decoder.
                        values=train.residual if relative else train.suppression
                        cuts=np.unique(np.quantile(values,np.arange(1,levels)/levels))
                        groups=np.searchsorted(cuts,values,side="right")
                        reported=point.residual if relative else point.suppression
                        category=np.searchsorted(cuts,reported,side="right")
                        offsets=train.residual.to_numpy()[groups==category]
                        shift=np.median(offsets) if len(offsets) else np.median(train.residual)
                        name=("Relative " if relative else "Absolute ")+str(levels)
                        formats[name]=shift
                        counts.append(dict(worker=pid,later=point.later,when=when,model=name,category=category,training_examples=len(offsets)))
                for h in [65,125]:
                    future=ff[(ff.worker==pid)&(ff.later==point.later)&(ff.elapsed>=h)]
                    # Expected error over all eligible wrong-worker offsets, equal donor weights.
                    donor_error=np.clip(future.base.to_numpy()[:,None]+donors,1,20)-future.suppression.to_numpy()[:,None]
                    rows.append(dict(worker=pid,when=when,horizon=h,model="Other worker control",n=len(future),
                                     sae=abs(donor_error).mean(1).sum(),sse=(donor_error**2).mean(1).sum()))
                    for name,shift in formats.items():
                        e=(future.base+shift).clip(1,20)-future.suppression
                        rows.append(dict(worker=pid,when=when,horizon=h,model=name,n=len(e),sae=abs(e).sum(),sse=(e**2).sum()))
    df=pd.DataFrame(rows).groupby(["worker","when","horizon","model"],as_index=False).sum()
    df["mae"]=df.sae/df.n;df["rmse"]=np.sqrt(df.sse/df.n)
    df.to_csv(PRIVATE/(prefix+"precision_worker_scores.csv"),index=False)
    df.groupby(["when","horizon","model"]).agg(mae=("mae","mean"),rmse=("rmse","mean"),workers=("worker","size"),windows=("n","sum")).to_csv(RESULT/(prefix+"feedback_precision.csv"))
    pd.DataFrame(counts).groupby(["when","model","category"]).size().rename("calls").to_csv(RESULT/(prefix+"feedback_category_counts.csv"))
    rng=np.random.default_rng(2401);ci=[]
    for (a,h),s in df.groupby(["when","horizon"]):
        table=s.pivot(index="worker",columns="model",values="mae")
        for name in table:
            refs=["No rating","Exact rating"]
            if name.startswith("Relative"):refs.append(name.replace("Relative","Absolute"))
            if name=="Learned binary question":refs.extend(["Relative 2","Absolute 2"])
            for ref in refs:
                if name==ref:continue
                d=table[name]-table[ref];lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
                ci.append(dict(when=a,horizon=h,model=name,reference=ref,delta=d.mean(),low=lo,high=hi,workers_better=(d<0).sum()))
    pd.DataFrame(ci).to_csv(RESULT/(prefix+"precision_intervals.csv"),index=False)


if __name__=="__main__":
    run()
    run("actor")

