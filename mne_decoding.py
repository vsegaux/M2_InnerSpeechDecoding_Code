import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mne
from mne.datasets import sample
from mne.decoding import (
    CSP,
    GeneralizingEstimator,
    LinearModel,
    Scaler,
    SlidingEstimator,
    Vectorizer,
    cross_val_multiscore,
    get_coef,
    get_spatial_filter_from_estimator,
)


def time_resolved_decoding(epochs):
    
    X = epochs.get_data(copy=False)
    y = epochs.events[:,-1]

    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))

    time_decod = SlidingEstimator(clf, n_jobs=8, scoring="roc_auc", verbose=True)
    # here we use cv=3 just for speed
    scores = cross_val_multiscore(time_decod, X, y, cv=4, n_jobs=8, verbose=True)

    # Mean scores across cross-validation splits
    # scores = np.mean(scores, axis=0)

    # # Plot
    # fig, ax = plt.subplots()
    # ax.plot(epochs.times, scores, label="score")
    # ax.axhline(0.5, color="k", linestyle="--", label="chance")
    # ax.set_xlabel("Times")
    # ax.set_ylabel("AUC")  # Area Under the Curve
    # ax.legend()
    # ax.axvline(0.0, color="k", linestyle="-")
    # ax.set_title("Sensor space decoding")

    # fig.show()
    return scores