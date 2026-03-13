import numpy as np
import pandas as pd
import unidecode

def adding_phonemic_uniqueness_info_to_epochs(epochs, start_or_end_time="end_time", verbose=False):

    # stopping function if there is no metadata
    if epochs.metadata.shape[0] == 0:
        # return "Error: Input epochs should have metadata."
        raise ValueError("Error: Input epochs should have metadata.")

    # stopping function if there already is a "phon_uniq" column in metadata
    if "phon_uniq" in epochs.metadata.columns:
        # return "Error: Metadata already contains a 'phon_uniq' column."
        raise ValueError("Error: Metadata already contains a 'phon_uniq' column.")

    # removing accents from items
    epochs.metadata["item"] = epochs.metadata["item"].apply(unidecode.unidecode)

    # importing the phonemic uniqueness points data
    if start_or_end_time=="start_time":
        uniqueness_df = pd.read_csv("phonemic_uniqueness_points_start_time.csv")
    elif start_or_end_time=="end_time":
        uniqueness_df = pd.read_csv("phonemic_uniqueness_points_end_time.csv")
    
    # converting words to upper-case to match the metadata format in MNE epochs
    uniqueness_df["word"] = uniqueness_df["word"].str.upper()
    
    # renaming columns
    uniqueness_df.rename(columns={"word": "item", "uniqueness_point": "phon_uniq"}, inplace=True)

    # merging on the 'key' column using an inner join (default)
    epochs.metadata = pd.merge(
        epochs.metadata, uniqueness_df,
        on="item", how="left"
    )
    
    # sanity check
    if verbose: print(epochs.metadata.head())

    # returning the modified epochs
    return epochs


def adding_offset_info_to_epochs(epochs, verbose=False):

    # stopping function if there is no metadata
    if epochs.metadata.shape[0] == 0:
        # return "Error: Input epochs should have metadata."
        raise ValueError("Error: Input epochs should have metadata.")

    # stopping function if there already is a "offset" column in metadata
    if "offset" in epochs.metadata.columns:
        # return "Error: Metadata already contains a 'phon_uniq' column."
        raise ValueError("Error: Metadata already contains a 'offset' column.")

    # removing accents from items
    epochs.metadata["item"] = epochs.metadata["item"].apply(unidecode.unidecode)
    
    # printing the first few lines
    # if verbose: print(epochs.metadata.head())

    # importing the offset data
    offset_df = pd.read_csv("wav_file_durations.csv")
    
    # converting words to upper-case to match the metadata format in MNE epochs
    offset_df["word"] = offset_df["word"].str.upper()
    
    # renaming columns
    offset_df.rename(columns={"word": "item", "duration": "offset"}, inplace=True)

    # merging on the 'key' column using an inner join (default)
    epochs.metadata = pd.merge(
        epochs.metadata, offset_df,
        on="item", how="left"
    )
    
    # sanity check
    if verbose: print(epochs.metadata.head())

    # returning the modified epochs
    return epochs
    

def aligning_auditory_epochs(epochs, align_to="offset", pre_uniq_point=0.2, epochs_len=1.0, verbose=False):
    
    # initialising a list to store the closest values for each epoch
    tmin_values = []
    tmax_values = []
    
    # iterating over each epoch in the Epochs object
    for i in range(len(epochs)):
        
        # finding the closest value in the entire epoch data
        tmin_value = find_closest(
            epochs[i].times,
            np.round(epochs[i].metadata[align_to].to_numpy(), 3) - pre_uniq_point
        )

        # defining tmax value
        # tmax_value = tmin_value + (epochs_len + pre_uniq_point)
        tmax_value = find_closest(
            epochs[i].times,
            tmin_value + (epochs_len + pre_uniq_point)
        )
        
        # appending the closest value to the list
        tmin_values.append(tmin_value)
        tmax_values.append(tmax_value)
        
    
    # computing the duration of each epoch based on tmin and tmax
    # durations = tmax_values - tmin_values
    durations = [b - a for a, b in zip(tmin_values, tmax_values)]
    
    # determining the minimum duration across all epochs to ensure uniformity

    common_duration = np.min(durations)

    # computing the number of samples for the common duration
    sfreq = epochs.info["sfreq"]
    n_samples = int(np.ceil(common_duration * sfreq))+1

    # sanity checks
    if verbose: print("Common duration:", common_duration)
    if verbose: print("Common duration in samples:", n_samples)

    # initialising empty lists
    cropped_epochs_data = []
    new_events = []

    # retrieving the minimum number of time steps in epochs
    # epochs_data = epochs.get_data(copy=True)
    # shapes = np.array([epoch.shape for epoch in epochs_data])
    # min_time_points = np.min(shapes[:, 1])

    # sanity check
    # if verbose: print("Minimum of time points:", min_time_points)
    
    for i, (tmin, tmax) in enumerate(zip(tmin_values, tmax_values)):
    
        # printing progress
        if verbose: print("i, tmin, tmax, tmax-tmin:", i, tmin, tmax, tmax-tmin)
        
        # selecting a single epoch
        single_epoch = epochs[i]

        # ensuring the tmax is within the valid range of the epoch
        valid_tmax = min(tmax, single_epoch.tmax)
        
        # cropping the epoch according to its specific tmin and tmax
        cropped_epoch = single_epoch.copy().crop(tmin=tmin, tmax=valid_tmax)
        
        # further cropping or padding to the common duration
        cropped_epoch = cropped_epoch.crop(
            tmin=cropped_epoch.tmin,
            tmax=min(cropped_epoch.tmin+common_duration, cropped_epoch.tmax)
        )
        
        # appending the cropped data to the list
        # cropped_epochs_data.append(cropped_epoch.get_data(copy=True))

        # V2 (ensuring all epochs have the same size regardless of sfreq
        # extracting the data with explicit copying to avoid FutureWarning
        data = cropped_epoch.get_data(copy=True)
        
        # if necessary, pad with zeros or truncate to ensure the correct number of samples
        if data.shape[2] < n_samples:
            padding = np.zeros((data.shape[0], data.shape[1], n_samples - data.shape[2]))
            data = np.concatenate([data, padding], axis=2)
        elif data.shape[2] > n_samples:
            data = data[:, :, :n_samples]
        
        # appending the padded/truncated data to the list
        cropped_epochs_data.append(data)
        
        # storing the event information for later use
        new_events.append(epochs.events[i])

    
    # sanity check
    if verbose: print(len(cropped_epochs_data), cropped_epochs_data[0].shape)
    
    # converting list to a numpy array for further processing
    cropped_epochs_data = np.concatenate(cropped_epochs_data, axis=0)
    
    # creating a new EpochsArray object from the cropped data (using the same info structure)
    info = epochs.info.copy()
    
    # converting new_events back to a numpy array if needed
    new_events = np.array(new_events)
    
    # creating the new EpochsArray with a uniform tmin and the common duration
    cropped_epochs = mne.EpochsArray(
        cropped_epochs_data,
        info,
        events=new_events,
        event_id=epochs.event_id,
        tmin=-pre_uniq_point
    )

    # sanity check
    if verbose: print(cropped_epochs.get_data().shape)
    
    # returning the modified epochs
    return cropped_epochs


def find_closest(array, value):
    """
    Find the closest value in a numpy array to the given reference value.

    Parameters:
    - array: numpy array of numbers
    - value: the reference numerical value

    Returns:
    - The value from the array that is closest to the reference value.
    """

    # ensuring the input is a numpy array
    array = np.asarray(array)

    # finding the index of the closest value
    idx = (np.abs(array - value)).argmin()

    # returning the closest value
    return array[idx]