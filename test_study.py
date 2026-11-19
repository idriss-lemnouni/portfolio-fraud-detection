import numpy as np
import pandas as pd
from study import BUDGET, points, time_split

def test_clock_ties_stay_within_one_fold():
    data=pd.DataFrame({"Time":np.repeat(np.arange(20), 6)})
    parts=time_split(data)
    assert sum(map(len,parts))==len(data)
    assert parts[0].Time.max()<parts[1].Time.min()
    assert parts[1].Time.max()<parts[2].Time.min()

def test_fixed_review_capacity_and_ranking():
    data=pd.DataFrame({"Class":[0]*999+[1]})
    result=points(data,np.arange(1000))
    assert result["budgeted_alerts"]==1000*BUDGET
    assert result["positives_detected"]==1
    assert result["budgeted_recall"]==1
