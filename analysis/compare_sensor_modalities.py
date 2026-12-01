"""EEG, facial movement and motion sensitivity on the previous common clock."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from sklearn.linear_model import Ridge
from evaluate_passive_models import PRIVATE,RESULT,design

BANDS={"theta":(4,8),"alpha":(8,13),"beta":(13,30)}
VIDEO=["head_variation","gaze_variation","blink","face_valid"]
MOTION=["motion"]


def eeg_features(signal):
    collected=[]
    for i in range(0,len(signal)-255,256):
        block=signal.iloc[i:i+256]
        ts=block.Timestamp.to_numpy()
        if np.any(np.diff(ts)<=0) or np.max(np.diff(ts))>12 or not 930<ts[-1]-ts[0]<1070:continue
        values=block[["TP9","AF7","AF8","TP10"]].to_numpy()
        ok=np.isfinite(values).all(0)&(np.ptp(values,axis=0)>1)&(np.ptp(values,axis=0)<250)
        if ok.sum()<2:continue
        freq,power=periodogram(values[:,ok],fs=256,window="hann",axis=0)
        total=power[(freq>=4)&(freq<30)].sum(0)
        collected.append([np.median(power[(freq>=lo)&(freq<hi)].sum(0)/np.maximum(total,1e-12)) for lo,hi in BANDS.values()])
    return np.median(collected,axis=0) if len(collected)>=3 else np.full(3,np.nan)


def extract(data,f):
    blocks=[]
    for (worker,later),g in f.groupby(["worker","later"]):
        d=data/"CSV";c="c3" if later else "c2";p=str(worker)
        sources=[d/"LABEL_csv"/p/c/(k+".csv") for k in ("stress","suppression")]
        sources += [d/"AUDIO_csv"/p/c/(str(i)+".csv") for i in (1,2)]
        sd=d/"SENSORS_csv"/p/c
        sources += [sd/"polar_hr.csv",sd/"e4_eda.csv"]
        start=max(pd.read_csv(path,usecols=["Timestamp"]).Timestamp.min() for path in sources)
        eeg=pd.read_csv(sd/"muse.csv").sort_values("Timestamp")
        video=pd.read_csv(d/"VIDEO_csv"/p/(c+".csv"))
        acc=pd.read_csv(sd/"e4_acc.csv")
        for dataset in (eeg,video,acc):
            dataset["elapsed"]=((dataset.Timestamp-start)//10000)*10+5
        eg={t:eeg_features(seg) for t,seg in eeg.groupby("elapsed") if t in set(g.elapsed)}
        for t in g.elapsed:
            v=video[video.elapsed==t];clean=v[v.error_type==0]
            mov=acc[acc.elapsed==t][["accX","accY","accZ"]].diff().abs().sum(axis=1,min_count=3)
            row=dict(worker=worker,later=later,elapsed=t,motion=mov.mean(),face_valid=len(clean)/max(len(v),1),
                     head_variation=clean[["rotation_x","rotation_y","rotation_z"]].std().mean(),
                     gaze_variation=clean[["Gaze X","Gaze Y"]].std().mean(),blink=clean["Blink Count"].mean())
            row.update(zip(BANDS,eg.get(t,np.full(3,np.nan))));blocks.append(row)
    return pd.DataFrame(blocks)


def main(data):
    f=pd.read_csv(PRIVATE/"windows_10s.csv").query("valid")
    extra=extract(data,f);extra.to_csv(PRIVATE/"extra_signals.csv",index=False)
    f=f.merge(extra,on=["worker","later","elapsed"],validate="one_to_one")
    f["interaction"]=f.order*f.later;f["minutes"]=f.elapsed/60;f["minutes_sq"]=f.minutes**2
    clock=["order","later","interaction","minutes","minutes_sq"];all_rows=[];cover=[]
    for subset,df in [("All windows",f),("EEG usable",f.dropna(subset=list(BANDS)))]:
        df=df.reset_index(drop=True);cover.append(dict(subset=subset,workers=df.worker.nunique(),calls=df.groupby(["worker","later"]).ngroups,windows=len(df)))
        for pid,g in df.groupby("worker"):
            tr=df.index[df.worker!=pid];te=g.index
            groups={"Clock":[], "Clock + EEG":list(BANDS),"Clock + face":VIDEO,"Clock + motion":MOTION,
                    "Clock + peripheral":["HR","eda"],"Clock + all":list(BANDS)+VIDEO+MOTION+["HR","eda","wfraction","wenergy","cfraction","cenergy"]}
            for name,cols in groups.items():
                x=design(df,clock+cols,tr)
                pred=Ridge(alpha=.03*len(tr)).fit(x[tr],df.suppression.iloc[tr]).predict(x[te]).clip(1,20)
                err=pred-g.suppression.to_numpy()
                all_rows.append(dict(subset=subset,worker=pid,model=name,mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),bias=err.mean()))
    rows=pd.DataFrame(all_rows);rows.to_csv(PRIVATE/"modalities_worker_scores.csv",index=False)
    rows.groupby(["subset","model"])[["mae","rmse","bias"]].mean().to_csv(RESULT/"additional_modalities.csv")
    pd.DataFrame(cover).to_csv(RESULT/"modality_coverage.csv",index=False)
    rng=np.random.default_rng(2401);records=[]
    for subset,g in rows.groupby("subset"):
        wide=g.pivot(index="worker",columns="model",values="mae")
        for name in wide:
            delta=wide[name]-wide.Clock
            ci=np.quantile(rng.choice(delta,(5000,len(delta))).mean(1),[.025,.975])
            records.append(dict(subset=subset,model=name,delta=delta.mean(),low=ci[0],high=ci[1]))
    pd.DataFrame(records).to_csv(RESULT/"modality_intervals.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True, help="Release directory containing META/ and CSV/")
    main(p.parse_args().data)

