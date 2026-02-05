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


# Montage
ADQUISITION_EQ = "biosemi128"
# Get montage
MONTAGE = mne.channels.make_standard_montage(ADQUISITION_EQ)


# Données téléchargées depuis le drive:
root_dir = Path.cwd() / "data"
# Sampling rate
fs = 256
t_start = -0.5
t_end = 3

SUBJ_N = 1
SESS_ARR = [1,2,3]
subj_n_str = f"sub-{str(SUBJ_N).zfill(2)}"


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


# eeg_stacked_data.set_montage(MONTAGE)
# eeg_stacked_data = eeg_stacked_data.crop(tmin=t_start, tmax=t_end, include_tmax=True)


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


###################################### Selecting only one condition, two classes
pronounced_epochs_UD = eeg_stacked_data["pronounced/up", "pronounced/down"]
# pronounced_epochs_LR = eeg_stacked_data["pronounced/left", "pronounced/right"]
# print(pronounced_epochs_UD.events) # OK ils semblent cohérents avec les tableaux d'au-dessus

###################################### Time decoding
clf = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))
time_decod = SlidingEstimator(clf, n_jobs=8, scoring="roc_auc", verbose=True)
scores = cross_val_multiscore(time_decod, pronounced_epochs_UD.get_data(), pronounced_epochs_UD.events[:,-1], cv=4, n_jobs=8, verbose=True)


###################################### Computing and displaying results
# reshaping these results in a pandas dataframe
results_df = pd.DataFrame(scores.transpose())
results_df["time"] = pronounced_epochs_UD.times
results_df = pd.melt(results_df, id_vars="time", var_name="fold", value_name="score")
results_df.head()

# plotting theme
sns.set_theme(style="ticks")

# plotting using sns
fig, ax = plt.subplots(1, figsize=[12, 6])

# plotting the chance level
ax.axhline(y=0.5, color="k", ls="--", label="Chance level")

# plotting the stimulus onset and offset
ax.axvline(x=0, color="k", ls="-")
ax.axvline(x=0.5, color="k", ls="-")

# plotting the stimulus duration
ax.axvspan(0, 0.5, alpha=0.1, color="black")

# plotting the average decoding accuracy (over folds) with 95% confidence interval
sns.lineplot(
    data=results_df, x="time", y="score", ax=ax, lw=2,
    estimator="mean", errorbar=("ci", 95), n_boot=1000, label="Average accuracy"
)

# specifying axis labels
# ax.set_title("Acc over time", size=14, weight=800)
ax.set_xlabel("Time (s)", size=12)
ax.set_ylabel("Decoding accuracy (AUC)", size=12)

plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(
    fname="figures/decoding_acc_Up_DOWN_subj_01_session_123.png",
    dpi=200
)
# plt.show()

