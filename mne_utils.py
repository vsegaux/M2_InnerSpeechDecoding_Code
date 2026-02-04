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
    events = pd.read_pickle(file_name)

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

    print("After events label:")
    print(X_stacked)
    print(X_stacked.info)

    return X_stacked, Y_stacked


def mne_extract_subject_data(root_dir: Path, n_s: int) -> tuple:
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
    print(EEG_stacked.info.ch_names)
    EEG_stacked.set_montage(MONTAGE)
    EXG_stacked = mne.concatenate_epochs(
        epochs_list=exg_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )
    print(EXG_stacked.info.ch_names)
    BAS_stacked = mne.concatenate_epochs(
        epochs_list=bas_list,
        add_offset=True,
        on_mismatch="raise",
        verbose=True
    )
    print(BAS_stacked.info.ch_names)
    # print(BAS_stacked.events)

    # print(X_stacked)
    # print(X_stacked.events)
    Y_stacked = np.vstack((y[1], y[2], y[3]))
    X_stacked = labelling_events(epochs=EEG_stacked, events=Y_stacked)

    # print("After events label:")
    # print(X_stacked.info)

    EEG_stacked.plot_sensors()
    input()

    # X_stacked.plot()
    # input()

    return X_stacked, Y_stacked