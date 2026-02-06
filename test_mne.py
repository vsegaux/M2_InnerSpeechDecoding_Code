import mne
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pandas as pd
import seaborn as sns

from mne.decoding import (
    SlidingEstimator,
    cross_val_multiscore,
)
# TODO: Refactor?
# TODO: SVM and Logistic
# TODO: PCA

# https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html#decoding-over-time
# King & Dehaene:
# https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html


# https://github.com/lnalborczyk/neurogam
# https://github.com/lnalborczyk/brms_meeg
# https://github.com/adamhaber/pybrms


from config import ExperimentConfig
from data_handler import EEGDataLoader

cfg = ExperimentConfig(
    subjects=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    sessions= [1, 2, 3],
    test_condition="PUD",
    t_start=-0.5,
    t_end=2,
    lp_filter=40,
    classifier_type="logistic",
    cv_folds=4,
    save_fig=True,
    data_path= Path.cwd() / "data",
    results_path= Path.cwd() / "results",
    eeg_layout="biosemi128"
)

data_loader = EEGDataLoader(cfg)


all_subj_data = []
###################################### Extracting data for subject(s)
for subject in cfg.subjects:
    epochs = data_loader.load_subject_epochs(subject)

    ###################################### Time decoding
    print(f"\nStarting time decoding")
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))
    time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="roc_auc", verbose=True)
    scores = cross_val_multiscore(time_decod, epochs.get_data(), epochs.events[:,-1], cv=cfg.cv_folds, n_jobs=-1, verbose=True)


    ###################################### Saving score for later study
    # print("\nSaving scores for current subject at: ", f"results/{cfg.test_condition}_{subj_n_str}_decoding_scores.npy")
    # np.save(f"results/{cfg.test_condition}_{subj_n_str}_LP_{str(cfg.lp_filter)}_decoding_scores.npy", scores)


    subj_mean_score = scores.mean(axis=0)


    ###################################### Computing and displaying results
    subj_df = pd.DataFrame({
            "time": epochs.times,
            "score": subj_mean_score,
            "subject": subject
        })

    all_subj_data.append(subj_df)


###################################### Aggregating all subjects together
print("\nPlotting data accross subjects")
all_subj_df = pd.concat(all_subj_data, ignore_index=True)


sns.set_theme(style="ticks") # plotting theme
fig, ax = plt.subplots(1, figsize=[12, 6]) # plotting using sns
ax.axhline(y=0.5, color="k", ls="--", label="Chance level") # plotting the chance level
ax.axvline(x=0, color="k", ls="-") # plotting the stimulus onset
ax.axvline(x=0.5, color="k", ls="-") # and offset
ax.axvspan(0, 0.5, alpha=0.1, color="black") # plotting the stimulus duration


print("\nComputing average decoding accuracy")
# sns.lineplot(
#     data=all_subj_df, x="time", y="score", units="subject", 
#     estimator=None, color="gray", alpha=0.3, ax=ax, lw=1,
# )
sns.lineplot( # plotting the average decoding accuracy (over folds) with 95% confidence interval
    data=all_subj_df, x="time", y="score", ax=ax, lw=2,
    estimator="mean", errorbar=("ci", 95), n_boot=1000, label="Average accuracy"
)

# specifying axis labels
ax.set_title(f"{cfg.test_condition}", size=14, weight=800)
ax.set_xlabel("Time (s)", size=12)
ax.set_ylabel("Decoding accuracy (AUC)", size=12)

plt.legend(loc="upper right")
plt.tight_layout()
if cfg.save_fig:
    fig_path = f"figures/decodingAcc_{cfg.test_condition}_all_subj_Allsessions_LP_{str(cfg.lp_filter)}.png"
    print(f"\nSaving figure to path: {fig_path}")
    plt.savefig(
        fname=fig_path,
        dpi=200
    )
# plt.show()

