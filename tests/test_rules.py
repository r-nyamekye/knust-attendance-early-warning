import numpy as np
import pandas as pd

import rules
import scorer

RULE = {"missed_sessions": 2, "first_sessions": 6, "quiz_cut": 50}


def test_lecturer_rule_scores_and_k():
    df = pd.DataFrame({"missed_first_sessions": [0, 3, 2, 1, 4], "quiz1_score": [80, 40, 70, np.nan, 30]})
    s, tb = rules.lecturer_rule(df, RULE)
    assert list(s) == [0, 2, 1, 0, 2]
    m = scorer.top_k_mask(s, 3, tb)
    assert m.sum() == 3 and list(np.where(m)[0]) == [1, 2, 4]


def test_released_rule_has_three_values():
    df = pd.DataFrame({"total_clicks": [10, 100, 10], "active_days_ratio": [0.1, 0.5, 0.5]})
    s, _ = rules.baseline_rule_as_released(df)
    assert set(s) <= {0.0, 0.5, 1.0}
