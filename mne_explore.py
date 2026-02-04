# Basic dataloading using provided functions
import mne
import warnings
import numpy as np
from pathlib import Path
import sys

# Add the Inner Speech Dataset repository to the system path
sys.path.append(str(Path.cwd() / "Inner_Speech_Dataset/Python_Processing"))

#Import custom functions from the Inner Speech Dataset repository
from lib.data_extractions import extract_data_from_subject
from lib.data_processing import select_time_window, transform_for_classificator

np.random.seed(23)
mne.set_log_level(verbose="warning")
warnings.filterwarnings(action="ignore", category=DeprecationWarning)
warnings.filterwarnings(action="ignore", category=FutureWarning)

root_dir = Path.cwd() / "data"

# Specify which type of data to use
# Options: "EEG" (brain activity), "exg" (physiological signals), or "baseline" (resting state)
datatype = "EEG"

# EEG sampling rate (256 samples per second)
fs = 256

# Select the time window of interest (in seconds)
# The cue appears at t=0, action period is between 1s and 3.5s
t_start = 0.5
t_end = 3.5

# Subject number (1-10)
N_S = 1
print(f"")
print(f"Parameters set:\n \
      \tData folder: {root_dir}\n\
      \tUsing {datatype} data from subject {N_S}\n\
      \tTime window {t_start}s to {t_end}s\n\
      \n")

# # Load all trials for the selected subject
# # This combines data from all three experimental blocks
# EEG_DATA, EEG_LABELS = extract_data_from_subject(root_dir, N_S, datatype)

# print("Data successfully loaded!")
# print("\nX (EEG data) shape:", EEG_DATA.shape)
# print("  - Number of trials:", EEG_DATA.shape[0])
# print("  - Number of EEG channels:", EEG_DATA.shape[1])
# print("  - Number of time points per trial:", EEG_DATA.shape[2])
# print("  - Total duration per trial:", EEG_DATA.shape[2] / fs, "seconds")

# print("\nY (labels) shape:", EEG_LABELS.shape)
# print("  - Number of trials:", EEG_LABELS.shape[0])
# print("  - Label information columns:", EEG_LABELS.shape[1])

# print("\nData shape before selecting time window:", EEG_DATA.shape)
# print("Labels shape before selecting time window:", EEG_LABELS.shape)

# EEG_DATA = select_time_window(X=EEG_DATA, t_start=t_start, t_end=t_end, fs=fs)

# print(f"\nTime window selection complete! [{t_start}; {t_end}]")
# print("\nNew X (EEG data) shape:", EEG_DATA.shape)
# print("  - Number of trials:", EEG_DATA.shape[0])
# print("  - Number of EEG channels:", EEG_DATA.shape[1])
# print("  - Number of time points per trial:", EEG_DATA.shape[2])
# print("  - Selected duration per trial:", EEG_DATA.shape[2] / fs, "seconds")

# # Calculate how many data points were selected
# total_data_points = EEG_DATA.shape[0] * EEG_DATA.shape[1] * EEG_DATA.shape[2]
# print(f"\nTotal data points in selected window: {total_data_points:,}")

# # We'll compare "Up" vs "Down" in the "Inner Speech" condition
# Conditions = [["Inner"], ["Inner"]] # (Inner, Visualized, or Pronounced)
# Classes = [["Up"], ["Down"]] # (Up, Down, Left, Right)

# # Transform and filter the data to keep only trials of interest
# print("\nData shape before filtering conditions:", EEG_DATA.shape)
# print("Labels shape before filtering conditions:", EEG_LABELS.shape)
# EEG_DATA, EEG_LABELS = transform_for_classificator(EEG_DATA, EEG_LABELS, Classes, Conditions)
# print("\nFinal data shape:", EEG_DATA.shape)
# print("Final labels shape:", EEG_LABELS.shape)

# Loading MNE version of equivalent data
from mne_utils import mne_extract_subject_data


MNE_DATA, MNE_LABELS = mne_extract_subject_data(root_dir, N_S)
