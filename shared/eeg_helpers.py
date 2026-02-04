#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Last extended/updated on November 15, 2024
@author: ladislas.nalborczyk@gmail.com
"""

import os
import os.path as op
import numpy as np
import statistics
import matplotlib.pyplot as plt
import glob
import pandas as pd
import mne
from mne import create_info
from mne.io import read_raw_fif, RawArray
from mne.preprocessing import ICA
from mne.minimum_norm import apply_inverse_epochs, read_inverse_operator, apply_inverse, make_inverse_operator
from mne.decoding import UnsupervisedSpatialFilter
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA, FastICA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import csv
import seaborn as sns
import scipy
from sklearn.preprocessing import minmax_scale
from sklearn.manifold import MDS
from adjustText import adjust_text
from scipy.ndimage import gaussian_filter, uniform_filter

from mne.decoding import (
    SlidingEstimator,
    GeneralizingEstimator,
    Scaler,
    cross_val_multiscore,
    LinearModel,
    get_coef,
    Vectorizer,
    CSP,
)

###############################################################################
# defining directories
###############################################################################

base_dir = "."
raw_dir = base_dir
fs_subjects_dir = op.join(base_dir, 'IRM')
max_f_dir = op.join(base_dir, 'derivatives/MAX_F_DATA')
ica_dir = op.join(base_dir, 'derivatives/ICA')
sources_dir = op.join(base_dir, 'derivatives/SRC')

################################################################
# decoding functions
############################################################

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


# defining a function to run the decoding and returning the results
# see also https://github.com/jdirani/MEGmvpa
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


# defining a function to plot the decoding results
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


# defining a function to plot the generalisation across time
def plotting_gat(
    scores, x_ticks=None, epochs=None, plot_title="No title", xlab=None, ylab=None,
    stim_onset=0.0, stim_offset=0.5, chance_level=0.5, clim=None, colorbar=True, colorlab=None, diagonal=True,
    smoothing_factor=None, acc_threshold=None, interpolation="lanczos", verbose=True
):
        
    # computing the average decoding accuracy
    if len(scores.shape)>2:
        
        time_gen_avg_scores = np.mean(scores, axis=0)
        
    else:
        
        time_gen_avg_scores = scores

    if smoothing_factor is not None:

        # applying uniform filter for smoothing
        # time_gen_avg_scores = uniform_filter(time_gen_avg_scores, size=smoothing_factor)
        
        # applying Gaussian filter for smoothing
        time_gen_avg_scores = gaussian_filter(time_gen_avg_scores, sigma=smoothing_factor)
        
        
    # plotting the full (temporal generalisation) matrix
    fig, ax = plt.subplots(1, figsize=[12, 9])

    if clim is None:
        
        acc_min, acc_max = np.min(time_gen_avg_scores), np.max(time_gen_avg_scores)
        print("Scores min and max:", acc_min, acc_max)
        max_range = max(np.abs(acc_min - chance_level), np.abs(acc_max - chance_level))
        clim = (chance_level - max_range, chance_level + max_range)

    if x_ticks is None:
        
        x_ticks_extent = epochs.times[[0, -1, 0, -1]]

    else:

        x_ticks_extent = x_ticks[[0, -1, 0, -1]]

    # showing the matrix
    im = ax.imshow(
        time_gen_avg_scores,
        interpolation=interpolation,
        origin="lower",
        extent=x_ticks_extent,
        #cmap="RdBu_r",
        #vmin=np.min(clim),
        #vmax=np.max(clim)
        cmap="PuBu",
        vmin=chance_level,
        vmax=np.max(time_gen_avg_scores)
        )
    
    if xlab is not None:
        ax.set_xlabel(xlab)
    else:
        ax.set_xlabel("Testing time (s)")
    
    if ylab is not None:
        ax.set_ylabel(ylab)
    else:
        ax.set_ylabel("Training time (s)")

    ax.set_title(plot_title, fontweight="bold")
    ax.axhline(stim_onset, color="k")
    ax.axvline(stim_onset, color="k")
    ax.axhline(stim_offset, color="k")
    ax.axvline(stim_offset, color="k")

    if diagonal:

        ax.axline((stim_offset, stim_offset), slope=1, color="k")
    
    if colorbar:
        
        cbar = plt.colorbar(im, ax=ax)

        if colorlab is not None:
            
            cbar.set_label(colorlab)
            
        else:
            
            cbar.set_label("Decoding accuracy (AUC)")


    if acc_threshold is not None:
        
        significant_mask = time_gen_avg_scores > acc_threshold
        ax.contour(x_ticks, x_ticks, significant_mask)
    
    # polishing the layout
    plt.tight_layout()


# function adapted from https://github.com/jdirani/MEGmvpa/blob/main/decoding.py
def cross_time_cond_gen(X_train, X_test, y_train, y_test, decoder="logistic", predict_probability=True, multi_class=False, n_jobs=-1, verbose=False):
    
    '''Train on X_train, test on X_test with generalization accross all time points'''

    # choosing the scoring metric based on the number of classes
    scoring = "accuracy" if multi_class else "roc_auc"
    
    if decoder=="logistic":
        
        # creating the model (logistic regression)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", multi_class="ovr" if multi_class else "auto")
        )

    elif decoder=="svm":
        
        # creating the model (SVM)
        clf = make_pipeline(
            StandardScaler(),
            #SVC(C=1, kernel="linear", probability=predict_probability)
            SVC(kernel="linear", probability=predict_probability, decision_function_shape="ovr" if multi_class else "ovo")
        )

    # generalising estimation
    time_gen = GeneralizingEstimator(clf, scoring=scoring, n_jobs=n_jobs, verbose=verbose)
    
    # fitting it on the training data
    time_gen.fit(X=X_train, y=y_train)
    
    # scoring it on the other condition (testing data)
    scores = time_gen.score(X=X_test, y=y_test)

    # retrieving decision values
    decision_values = time_gen.decision_function(X_test)

    # retrieving predicted probs
    y_predicted_probs = time_gen.predict_proba(X_test)

    # returning everything
    return scores, decision_values, y_predicted_probs


def get_all_epochs(root_dir="data", participant=1, tmin=None, tmax=None, lp=None, decim=None, verbose=False):
    
    """
    Loading all epochs (from all sessions) for one participant
    """

    # which sessions to import?
    sessions = [1, 2, 3]

    # initialising empty lists
    epochs_list = []
    y = dict()
    
    for session in sessions:

        # printing progress
        if verbose: print("\nProcessing session", session)
        
        #  loading the epochs from this session
        ppt_name = sub_name(participant)   
        file_name = root_dir + "/derivatives/" + ppt_name + "/ses-0" + str(session) + "/" + ppt_name + "_ses-0" + str(session) + "_eeg-epo.fif"
        this_session_epochs = mne.read_epochs(file_name, verbose="WARNING")

        # loading the events
        y[session] = load_events(root_dir, participant, session)
        
        # appending the epochs
        epochs_list.append(this_session_epochs)
        

    # concatenating the epochs from all sessions
    all_epochs = mne.concatenate_epochs(
        epochs_list=epochs_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )

    # adding the events
    all_events = np.vstack((y.get(1), y.get(2), y.get(3))) 
    all_epochs = labelling_events(epochs=all_epochs, events=all_events)

    # low-pass filter?
    if lp is not None:
        
        all_epochs = all_epochs.copy().filter(l_freq=None, h_freq=lp, n_jobs=-1, verbose=False)

    # decimation?
    if decim is not None:

        all_epochs = all_epochs.copy().decimate(decim)

    # cropping?
    # all_epochs.crop(tmin=tmin, tmax=tmax, include_tmax=False)
    all_epochs.crop(tmin=tmin, tmax=tmax, include_tmax=True)

    # returning the epochs
    return all_epochs


def labelling_events(epochs, events, metadata=True):

    # adding the events to the epochs
    epochs.events = events

    if metadata:
        
        # mapping the event type and condition columns to descriptive labels
        event_labels = {0: "up", 1: "down", 2: "right", 3: "left"}
        condition_labels = {0: "pronounced", 1: "inner", 2: "visualised"}
        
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
    

def load_events(root_dir, N_S, N_B):

    # defining the participant's name
    Num_s = sub_name(N_S)
    
    # defining the file's name
    file_name = root_dir+"/derivatives/"+Num_s+"/ses-0"+str(N_B)+"/"+Num_s+"_ses-0"+str(N_B)+"_events.dat"
    
    # loading the events
    events = np.load(file_name, allow_pickle=True)

    # returning the events
    return events


def sub_name(N_S):
    
    # standardising subjects name
    if N_S < 10:
        Num_s = 'sub-0'+str(N_S)
    else:
        Num_s = 'sub-'+str(N_S)
        
    return Num_s
    