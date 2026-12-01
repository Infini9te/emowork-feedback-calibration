"""Create local, non-overlapping windows from the licensed CSV release."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "private_local"


def summarize(frame, columns, start, width, count):
    bins = ((frame.Timestamp - start) // width).astype(int)
    grouped = frame[columns].groupby(bins)
    return grouped.median().reindex(range(count)), grouped.count().reindex(range(count)).fillna(0)


def extract(data):
    meta = pd.read_csv(data / "META/meta.csv").dropna(subset=["actor"]).set_index("Pnum")
    output = {width: [] for width in (10, 20)}
    for worker, info in meta.iterrows():
        for call in ("c2", "c3"):
            def read(folder, name, columns):
                path = data / "CSV" / folder / str(int(worker)) / call / name
                return pd.read_csv(path, usecols=["Timestamp", *columns]).dropna(subset=["Timestamp"])

            audio = [read("AUDIO_csv", f"{speaker}.csv", ["f0", "voiced_flag", "energy"]) for speaker in (1, 2)]
            labels = {key: read("LABEL_csv", key + ".csv", [key]) for key in ("suppression", "stress")}
            sensors = {key: read("SENSORS_csv", filename, [key]) for key, filename in (("HR", "polar_hr.csv"), ("eda", "e4_eda.csv"))}
            start = max(frame.Timestamp.min() for frame in [*audio, *labels.values(), *sensors.values()])
            end = min(frame.Timestamp.max() for frame in [*audio, *labels.values(), *sensors.values()])
            for seconds, blocks in output.items():
                width = seconds * 1000
                n = int((end-start)//width)
                frame = pd.DataFrame(dict(worker=int(worker), actor=int(info.actor), order=int(info.order_type),
                                          later=int(call=="c3"), elapsed=(np.arange(n)+0.5)*seconds))
                frame["phase"] = frame.elapsed / ((end-start)/1000)
                good = np.ones(n, dtype=bool)
                for prefix, signal in zip(("w", "c"), audio):
                    signal = signal.copy()
                    voiced = (signal.voiced_flag == 1) & (signal.f0 > 0)
                    signal["pitch"] = np.log(signal.f0.where(voiced))
                    signal["energy_log"] = np.log(signal.energy.clip(lower=1e-10))
                    med, cnt = summarize(signal, ["pitch","energy_log","voiced_flag"], start,width,n)
                    groups = signal.groupby(((signal.Timestamp-start)//width).astype(int))
                    frame[prefix+"pitch"] = med.pitch
                    frame[prefix+"energy"] = med.energy_log
                    frame[prefix+"fraction"] = groups.voiced_flag.mean().reindex(range(n))
                    frame[prefix+"variation"] = groups.pitch.std().reindex(range(n))
                    good &= cnt.voiced_flag.to_numpy() >= seconds*75
                for key, signal in sensors.items():
                    signal = signal.copy()
                    signal[key] = signal[key].where(signal[key].between(30,220) if key=="HR" else signal[key].between(0.01,100))
                    med,cnt = summarize(signal,[key],start,width,n)
                    frame[key] = med[key]
                    frame[key+"sd"] = signal.groupby(((signal.Timestamp-start)//width).astype(int))[key].std().reindex(range(n))
                    good &= cnt[key].to_numpy() >= seconds*(0.5 if key=="HR" else 2)
                for key, signal in labels.items():
                    bins = ((signal.Timestamp-start)//width).astype(int)
                    group = signal.groupby(bins)[key]
                    frame[key] = group.mean().reindex(range(n))
                    good &= group.count().reindex(range(n)).fillna(0).to_numpy() >= seconds*7
                frame["valid"] = good
                blocks.append(frame)
    CACHE.mkdir(exist_ok=True)
    for seconds, blocks in output.items():
        pd.concat(blocks,ignore_index=True).to_csv(CACHE/f"windows_{seconds}s.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True, help="Release directory containing META/ and CSV/")
    extract(parser.parse_args().data)

