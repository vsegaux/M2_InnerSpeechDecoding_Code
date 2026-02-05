import mne
import os
import pandas as pd
import numpy as np
from pathlib import Path


def unify_names(Cond: str, Class: str) -> tuple[str, str]:
    """
    Unify different representations of conditions and classes
    to a standard set of names.

    Parameters:
    - Cond (str): The input condition label.
    - Class (str): The input class label.

    Returns:
    - tuple: A tuple containing the standardized condition and class labels.
    """

    # Unify condition names
    cond = Cond.lower()
    if cond in ("inner", "in"):
        Cond = "inner"
    elif cond in ("vis", "visualized", "visualizado"):
        Cond = "vis"
    elif cond in ("pron", "pronounced", "pronunciado"):
        Cond = "pron"

    # Unify class names
    cl = Class.lower()
    if cl in ("all", "todo"):
        Class = "all"
    elif cl in ("up", "arriba"):
        Class = "up"
    elif cl in ("down", "abajo"):
        Class = "down"
    elif cl in ("right", "derecha"):
        Class = "right"
    elif cl in ("left", "izquierda"):
        Class = "left"

    return Cond, Class


def sub_name(N_S: int) -> str:
    """
    Standardize subjects' names based on the input subject number.

    Parameters:
    - N_S (int): The subject number.

    Returns:
    - str: The standardized subject name.
    """
    if N_S < 10:
        Num_s = "sub-0" + str(N_S)
    else:
        Num_s = "sub-" + str(N_S)

    return Num_s

def load_events(root_dir: Path, n_s: int, n_b: int):
    """
    Load events data for a specific subject and block.

    Parameters:
    - root_dir (str): The root directory containing the data.
    - n_s (int): The subject number.
    - n_b (int): The block number.

    Returns:
    - np.ndarray: The loaded events.
    """
    num_s = sub_name(n_s)

    # Create file name
    file_name = os.path.join(
        root_dir, "derivatives", num_s, f"ses-0{n_b}", f"{num_s}_ses-0{n_b}_events.dat"
    )

    # Load events
    # [sample (time); class (up_0,down_1,right_2,left_3); condition (pronounced_0, inner_1, visualized_2); session (1,2,3)]
    events = pd.read_pickle(file_name)
    # print(f"Session {num_s}\n\
    #       events:\n{events}\n")

    return events

def labelling_events(epochs, events, metadata=True):

    # adding the events to the epochs
    epochs.events = events

    if metadata:
        
        # mapping the event type and condition columns to descriptive labels
        event_labels = {0: "Up", 1: "Down", 2: "Right", 3: "Left"}
        condition_labels = {0: "Pronounced", 1: "Inner", 2: "Visualised"}
        
        # creating metadata from the new events
        metadata = pd.DataFrame({
            "event": [event_labels[event[1]] for event in epochs.events],
            "condition": [condition_labels[event[2]] for event in epochs.events]
        })
        
        # adding this metadata to the epochs
        epochs.metadata = metadata

    # modifying the epochs events
    epochs.events = epochs.events[:, 0:3]
    epochs.events[:, 2] = (epochs.events[:, 1]) + (epochs.events[:, 2]+1) * 10

    # updating the event_id dictionary to include labels for the new events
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
    
    # merging the new labels with the existing event_id dictionary
    epochs.event_id = new_event_labels
    
    # verifying that events and labels are correctly added
    # print("Updated event IDs:\n", epochs.event_id)
    # print("Updated events shape:\n", epochs.events.shape)
    
    # returning the modified epochs
    return epochs

def mne_extract_data_from_subject(root_dir: Path, n_s: int, datatype: str) -> tuple:
    """
    Load all blocks for one subject and stack the results in X.

    Parameters:
    - root_dir (str): The root directory containing the data.
    - n_s (int): The subject number.
    - datatype (str): The type of data to extract ("eeg", "exg", or "baseline")

    Returns:
    - tuple: A tuple containing the stacked data (X) and events (Y).
    """
    data = dict()
    y = dict()
    n_b_arr = [1, 2, 3]
    datatype = datatype.lower()
    epoch_list = []

    for n_b in n_b_arr:
        # Name correction if N_Subj is less than 10
        num_s = sub_name(n_s)

        y[n_b] = load_events(root_dir, n_s, n_b)

        if datatype == "eeg":
            # Load data and events
            file_name = f"{root_dir}/derivatives/{num_s}/ses-0{n_b}/{num_s}_ses-0{n_b}_eeg-epo.fif"  # noqa

        elif datatype == "exg":
            file_name = f"{root_dir}/derivatives/{num_s}/ses-0{n_b}/{num_s}_ses-0{n_b}_exg-epo.fif"  # noqa

        elif datatype == "baseline":
            file_name = f"{root_dir}/derivatives/{num_s}/ses-0{n_b}/{num_s}_ses-0{n_b}_baseline-epo.fif"  # noqa

        else:
            raise ValueError("Invalid Datatype")

        epoch_list.append(mne.read_epochs(file_name, verbose="WARNING"))
        # print(epoch_list[-1])
        # input()

    X_stacked = mne.concatenate_epochs(
        epochs_list=epoch_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )

    # print(X_stacked)
    # print(X_stacked.events)
    Y_stacked = np.vstack((y[1], y[2], y[3]))
    X_stacked = labelling_events(epochs=X_stacked, events=Y_stacked)

    # print("After events label:")
    # print(X_stacked)
    # print(X_stacked.info)

    return X_stacked, Y_stacked


def mne_extract_subject_data(root_dir: Path, n_s: int, t_start=-0.5, t_end=4) -> tuple:
    """
    Load all blocks for one subject and stack the results in X.

    Parameters:
    - root_dir (str): The root directory containing the data.
    - n_s (int): The subject number.

    Returns:
    - tuple: A tuple containing the stacked data (X) and events (Y).
    """
    y = dict()
    n_b_arr = [1, 2, 3]
    eeg_list = []
    exg_list = []
    bas_list = []

    # Extern channels
    Ref_channels = ["EXG1", "EXG2"]
    # Gaze detection
    Gaze_channels = ["EXG3", "EXG4"]
    # Blinks detection
    Blinks_channels = ["EXG5", "EXG6"]
    # Mouth Moving detection
    Mouth_channels = ["EXG7", "EXG8"]
    # Montage
    ADQUISITION_EQ = "biosemi128"
    # Get montage
    MONTAGE = mne.channels.make_standard_montage(ADQUISITION_EQ)

    for n_b in n_b_arr:
        # Name correction if N_Subj is less than 10
        num_s = sub_name(n_s)

        y[n_b] = load_events(root_dir, n_s, n_b)
        file_name_base = f"{root_dir}/derivatives/{num_s}/ses-0{n_b}/{num_s}_ses-0{n_b}"
        eeg_file_name = file_name_base + "_eeg-epo.fif"
        exg_file_name = file_name_base + "_exg-epo.fif"
        bas_file_name = file_name_base + "_baseline-epo.fif"

        eeg_list.append(mne.read_epochs(eeg_file_name, verbose="WARNING"))
        exg_list.append(mne.read_epochs(exg_file_name, verbose="WARNING"))
        bas_list.append(mne.read_epochs(bas_file_name, verbose="WARNING"))
        # print(epoch_list[-1])
        # input()

    EEG_stacked = mne.concatenate_epochs(
        epochs_list=eeg_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )
    # print(EEG_stacked.info.ch_names)
    EEG_stacked.set_montage(MONTAGE)
    EXG_stacked = mne.concatenate_epochs(
        epochs_list=exg_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )
    # print(EXG_stacked.info.ch_names)
    BAS_stacked = mne.concatenate_epochs(
        epochs_list=bas_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )
    # print(BAS_stacked.info.ch_names)
    # print(BAS_stacked.events)


    EEG_stacked = EEG_stacked.crop(tmin=t_start, tmax=t_end, include_tmax=True)
    EXG_stacked = EXG_stacked.crop(tmin=t_start, tmax=t_end, include_tmax=True)
    # print(X_stacked)
    # print(X_stacked.events)
    Y_stacked = np.vstack((y[1], y[2], y[3]))
    X_stacked = labelling_events(epochs=EEG_stacked, events=Y_stacked)

    # print("After events label:")
    # print(X_stacked.info)
    # input()

    # X_stacked.plot()
    # input()

    return X_stacked, EXG_stacked, BAS_stacked, Y_stacked




################################################################
# decoding functions
# https://github.com/jdirani/MEGmvpa/tree/main
############################################################

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA

from mne.decoding import (
    SlidingEstimator,
    cross_val_multiscore,
)

import scipy



# defining a function to run the decoding (simple logistic regression) and returning the results
def decoding(eeg_data, labels, decoder="logistic", pca_components=None, cv=4, multi_class=False, ncores=8, verbose=None):

    """
    Runs decoding using logistic regression or SVM with optional PCA preprocessing.
    Supports both binary and multi-class classification.

    Parameters:
    - eeg_data : array-like, shape (n_samples, n_features)
      EEG data.
    - labels : array-like, shape (n_samples,)
      Class labels for each sample.
    - decoder : str, optional
      Decoder type to use, "logistic" for logistic regression, "svm" for support vector machine.
    - pca_components : int or None, optional
      Number of PCA components to use. If None, PCA is not applied.
    - cv : int, optional
      Number of cross-validation folds.
    - ncores : int, optional
      Number of cores to use for parallel processing.
    - verbose : int or None, optional
      Verbosity level for debugging.
    - multi_class : bool, optional
      Set to True for multi-class classification, False for binary classification.

    Returns:
    - scores : array
      Cross-validated decoding scores for each time point.
    """

    # choosing the scoring metric based on the number of classes
    scoring = "accuracy" if multi_class else "roc_auc"
    
    # making the pipeline
    if decoder=="logistic":
        
        if pca_components is not None:
            
            clf = make_pipeline(
                StandardScaler(),
                PCA(n_components=pca_components),
                # LogisticRegression(solver="liblinear")
                LogisticRegression(solver="liblinear", multi_class="ovr" if multi_class else "auto")

            )
            
        else:
            
            # clf = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear"))
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(solver="liblinear", multi_class="ovr" if multi_class else "auto")
            )


    elif decoder=="svm":

        if pca_components is not None:
            
            clf = make_pipeline(
                StandardScaler(),
                PCA(n_components=pca_components),
                # SVC(kernel="linear")
                SVC(kernel="linear", decision_function_shape="ovr" if multi_class else "ovo")

            )
            
        else:
            
            # clf = make_pipeline(StandardScaler(), SVC(kernel="linear"))
            clf = make_pipeline(
                StandardScaler(),
                SVC(kernel="linear", decision_function_shape="ovr" if multi_class else "ovo")
            )
    
    # sliding the estimator on all time frames
    time_decod = SlidingEstimator(clf, n_jobs=ncores, scoring=scoring, verbose=verbose)
    
    # here we use N-fold cross-validation
    scores = cross_val_multiscore(time_decod, eeg_data, labels, cv=cv, n_jobs=ncores, verbose=verbose)
    
    # returning these scores
    return scores


def decoding_epochs(
    epochs, labels=None,
    kernel_size=None, pca_components=None,
    decoder="logistic", scoring="roc_auc",
    multi_class=False,
    cv=4, ncores=-1, verbose=None
):

    # retrieving the EEG signals: n_epochs, n_meg_channels, n_times
    eeg_data = epochs.get_data(copy=False)

    if kernel_size is not None:
        
        # smoothing the EEG signals on the temporal dimension
        kernel = np.ones(kernel_size) / kernel_size
        meg_data = scipy.ndimage.convolve1d(eeg_data, kernel, axis=-1)
        # sanity check
        if verbose: print("Moving average applied to the EEG data with kernel size:", kernel_size)

    if labels is None:
        
        # retrieving the labels from the last column of events
        # raw_labels = epochs.events[:, -1]
        labels = epochs.events[:, -1]
        
        # retrieving unique labels
        # unique_labels = np.unique(raw_labels)

        # raising an error if the number of classes is not 2
        # if len(unique_labels) != 2:
        #     raise ValueError("decoding_epochs() requires exactly two unique classes...")

        # converting it to 0s and 1s
        # labels = np.where(raw_labels == unique_labels[0], 0, 1)

    # now decoding!
    decoding_scores = decoding(
        eeg_data=eeg_data,
        labels=labels,
        # using all sensors if pca_components=None
        pca_components=pca_components,
        # decoder can be "logistic" or "svm"
        decoder=decoder,
        multi_class=multi_class,
        cv=cv,
        ncores=ncores,
        verbose=verbose
    )

    # returning the decoding scores
    return decoding_scores


import seaborn as sns
import matplotlib.pyplot as plt


def plotting_decoding_scores(
    decoding_scores, x_ticks, plot_title,
    chance_level=0.5, stim_onset=0.0, stim_offset=0.2, plotting_theme="ticks",
):

    # reshaping these results in a pandas dataframe
    results_df = pd.DataFrame(decoding_scores.transpose())
    results_df["time"] = x_ticks
    results_df = pd.melt(results_df, id_vars="time", var_name="fold", value_name="score")
    results_df.head()
    
    # plotting theme
    sns.set_theme(style=plotting_theme)
    
    # plotting using sns
    fig, ax = plt.subplots(1, figsize=[12, 6])
    
    # plotting the chance level
    ax.axhline(y=chance_level, color="k", ls="--", label="Chance level")
    
    # plotting the stimulus onset and offset
    ax.axvline(x=stim_onset, color="k", ls="-")
    ax.axvline(x=stim_offset, color="k", ls="-")
    
    # plotting the stimulus duration
    ax.axvspan(stim_onset, stim_offset, alpha=0.1, color="black")
    
    # plotting the average decoding accuracy (over folds) with 95% confidence interval
    sns.lineplot(
        data=results_df, x="time", y="score", ax=ax, lw=2,
        estimator="mean", errorbar=("ci", 95), n_boot=1000, label="Average accuracy"
    )
    
    # specifying axis labels
    ax.set_title(plot_title, size=14, weight=800)
    ax.set_xlabel("Time (s)", size=12)
    ax.set_ylabel("Decoding accuracy (AUC)", size=12)
    
    # adding a legend
    plt.legend(loc="upper right")

    # polishing the layout
    plt.tight_layout()

    plt.show()
