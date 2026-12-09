import numpy as np
import pandas as pd
from src.eval.classification_report import confusion


def _frames(pred, act, valid):
    return pd.DataFrame({"a": pred}), pd.DataFrame({"a": act}), pd.DataFrame({"a": valid})


def test_confusion_counts_and_scores_on_a_known_case():
    p, a, v = _frames([True, True, False, False], [True, False, True, False], [True] * 4)
    r = confusion(p, a, v)
    assert (r["TP"], r["FP"], r["FN"], r["TN"]) == (1, 1, 1, 1)
    assert r["accuracy"] == 0.5 and r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5


def test_weeks_marked_invalid_are_ignored():
    p, a, v = _frames([True, True, False, False], [True, False, True, False], [True, True, False, False])
    r = confusion(p, a, v)
    assert r["unit_weeks"] == 2 and (r["TP"], r["FP"]) == (1, 1) and r["FN"] == 0


def test_no_predicted_positives_gives_undefined_precision_not_a_crash():
    p, a, v = _frames([False] * 4, [True, False, False, False], [True] * 4)
    r = confusion(p, a, v)
    assert np.isnan(r["precision"]) and np.isnan(r["f1"]) and r["recall"] == 0 and r["accuracy"] == 0.75
