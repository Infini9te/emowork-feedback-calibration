"""Check observed outputs, disjoint pairs, grouping and transfer horizons."""
import numpy as np
import pandas as pd
from evaluate_passive_models import PRIVATE, RESULT, ROOT, pairs


def main():
    for item in pd.read_csv(RESULT/"coverage.csv").itertuples():
        seconds=int(item.experiment.split("s_")[0])
        frame=pd.read_csv(PRIVATE/f"windows_{seconds}s.csv").query("valid").reset_index(drop=True)
        assert frame.worker.nunique()==31 and len(frame)==item.retained
        assert frame[["worker","later","elapsed"]].duplicated().sum()==0
        p=pairs(frame);a,b=p.T
        assert len(set(p.ravel()))==p.size
        for col in ("worker","later"):
            assert np.array_equal(frame[col].to_numpy()[a],frame[col].to_numpy()[b])
        assert len(p)==item.pairs
        pred=pd.read_csv(PRIVATE/f"predictions_{item.experiment}.csv")
        assert len(pred)==len(frame)
        assert pred.iloc[:,5:].apply(lambda x:x.between(1,20).all()).all()
    transfer=pd.read_csv(RESULT/"transfer_metrics.csv")
    assert (transfer.groupby(["when","horizon"]).windows.nunique()==1).all()
    assert (transfer.workers==31).all()
    print('Verified cohort coverage, disjoint pairs, prediction bounds and transfer horizons.')


if __name__ == '__main__':
    main()

