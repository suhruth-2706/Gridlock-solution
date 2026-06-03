import numpy as np
from sklearn.metrics import r2_score

def calculate_hackerearth_score(y_true, y_pred):
    """
    Computes the exact evaluation metric defined by the hackathon rules:
    score = max(0, 100 * r2_score(actual, predicted))
    """
    r2 = r2_score(y_true, y_pred)
    score = max(0, 100 * r2)
    return score