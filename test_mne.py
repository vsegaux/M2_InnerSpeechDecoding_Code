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


###################################### Choosing program parameters
SAVE_FIG = True
SUBJECTS = [1,2,3,4,5,6,7,8,9,10]
T_START = -0.5
T_END = 2
LP_FILTER_CF = 40
TEST_CONDITION = "ILR" # PUD, PLR, IUD, ILR
# TODO: make a dict?

###################################### Montage setup
ADQUISITION_EQ = "biosemi128"
# Get montage
MONTAGE = mne.channels.make_standard_montage(ADQUISITION_EQ)


# Données téléchargées depuis le drive:
root_dir = Path.cwd() / "data"
# Sampling rate
# fs = 256

SESS_ARR = [1,2,3]

all_subj_data = []
###################################### Extracting data for subject(s)
for subject in SUBJECTS:
    subj_n_str = f"sub-{str(subject).zfill(2)}"

    print(f"\nGetting data for {subj_n_str}")

    eeg_datas = []
    events = []
    for session in SESS_ARR:
        path_base = f"{root_dir}/derivatives/{subj_n_str}/ses-0{session}/{subj_n_str}_ses-0{session}"

        events_file_path = path_base + "_events.dat"
        eeg_file_path = path_base + "_eeg-epo.fif"

        eeg_datas.append(mne.read_epochs(eeg_file_path, verbose="WARNING"))
        events.append(np.load(events_file_path, allow_pickle=True))

    eeg_stacked_data = mne.concatenate_epochs(
            epochs_list=eeg_datas,
            add_offset=True,
            on_mismatch="raise",
            verbose=True
        )
    # Est-ce que c'est OK de stack les events comme on stack les epochs..?
    # J'ai essayé en utilisant qu'une seule session et ça donne des résultats très similaires, plus bruités comme attendu
    events_stacked = np.vstack([event for event in events])

    eeg_stacked_data.set_montage(MONTAGE)


    ###################################### Adjusting events labels
    copied_events = events_stacked.copy()
    copied_events = copied_events[:, 0:3]
    copied_events[:, 2] = (copied_events[:, 1]) + (copied_events[:, 2]+1) * 10
    # print(copied_events) # > OK MATCHING Vérifié


    # On ne peut pas supprimer la colonne du milieu sans casser la suite.. Bizarre..
    # Pourtant elle est redondante
    # copied_events = copied_events[:, [0,2]]
    # print(copied_events)

    new_event_labels = {
        "pronounced/up": 10,
        "pronounced/down": 11,
        "pronounced/right": 12,
        "pronounced/left": 13,
        "inner/up": 20,
        "inner/down": 21,
        "inner/right": 22,
        "inner/left": 23,
        "visualised/up": 30,
        "visualised/down": 31,
        "visualised/right": 32,
        "visualised/left": 33
    }

    # Replacing events with new labels
    eeg_stacked_data.events = copied_events
    eeg_stacked_data.event_id = new_event_labels


    ###################################### Low pass filter
    # TODO: Save filtered data so it doen't compute it everytime.
    if LP_FILTER_CF is not None:
        print(f"\nApplying Low pass filter with cutting frequency: {LP_FILTER_CF}")
        eeg_stacked_data = eeg_stacked_data.copy().filter(l_freq=None, h_freq=LP_FILTER_CF, n_jobs=-1, verbose=False)


    ###################################### Cropping to desired time
    print(f"\nCropping from {T_START}s to {T_END}s")
    eeg_stacked_data = eeg_stacked_data.crop(tmin=T_START, tmax=T_END, include_tmax=True)


    ###################################### Selecting only one condition, two classes
    if TEST_CONDITION == "PUD":
        pronounced_epochs_UD = eeg_stacked_data["pronounced/up", "pronounced/down"]
    elif TEST_CONDITION == "PLR":
        pronounced_epochs_UD = eeg_stacked_data["pronounced/left", "pronounced/right"]
    elif TEST_CONDITION == "IUD":
        pronounced_epochs_UD = eeg_stacked_data["inner/up", "inner/down"]
    elif TEST_CONDITION == "ILR":
        pronounced_epochs_UD = eeg_stacked_data["inner/left", "inner/right"]
    else:
        print("Test condition should be one of the following string: PUD, PLR, IUD, ILR")
        exit(1)
    # pronounced_epochs_LR = eeg_stacked_data["pronounced/left", "pronounced/right"]
    # print(pronounced_epochs_UD.events) # OK ils semblent cohérents avec les tableaux d'au-dessus

    ###################################### Time decoding
    print(f"\nStarting time decoding")
    clf = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))
    time_decod = SlidingEstimator(clf, n_jobs=-1, scoring="roc_auc", verbose=True)
    scores = cross_val_multiscore(time_decod, pronounced_epochs_UD.get_data(), pronounced_epochs_UD.events[:,-1], cv=4, n_jobs=-1, verbose=True)
    print("\n")


    ###################################### Saving score for later study
    print("\nSaving scores for current subject at: ", f"results/{TEST_CONDITION}_{subj_n_str}_decoding_scores.npy")
    np.save(f"results/{TEST_CONDITION}_{subj_n_str}_LP_{str(LP_FILTER_CF)}_decoding_scores.npy", scores)


    subj_mean_score = scores.mean(axis=0)


    ###################################### Computing and displaying results
    # reshaping these results in a pandas dataframe
    # results_df = pd.DataFrame(scores.transpose())
    # results_df["time"] = pronounced_epochs_UD.times
    # results_df = pd.melt(results_df, id_vars="time", var_name="fold", value_name="score")
    # results_df.head()
    subj_df = pd.DataFrame({
            "time": pronounced_epochs_UD.times,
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
ax.set_title(f"{TEST_CONDITION}", size=14, weight=800)
ax.set_xlabel("Time (s)", size=12)
ax.set_ylabel("Decoding accuracy (AUC)", size=12)

plt.legend(loc="upper right")
plt.tight_layout()
if SAVE_FIG:
    fig_path = f"figures/decodingAcc_{TEST_CONDITION}_all_subj_Allsessions_LP_{str(LP_FILTER_CF)}.png"
    print(f"\nSaving figure to path: {fig_path}")
    plt.savefig(
        fname=fig_path,
        dpi=200
    )
# plt.show()

