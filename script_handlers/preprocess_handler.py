from script_handlers.config_handler import PreProcessingConfiguration

import mne
import numpy as np

from lib.events_analysis import (
    event_correction,
    add_condition_tag,
    add_block_tag,
    delete_trigger_column,
    check_baseline_tags,
    standardize_labels,
)

from lib.data_extractions import (
    extract_subject_from_bdf,
    get_events_from_raw,
)
from lib.utils import sub_name, ensure_dir
from lib.AdHoc_modification import (
    adhoc_subject_3,
)


class PreProcessingHandler:
    def __init__(self, config: PreProcessingConfiguration):
        self.config = config
        self.report = dict(Age=None, Gender="-", Recording_time=None, Ans_R=None, Ans_W=None)

        # Baseline
        self.T_MIN_BASELINE = 0
        self.T_MAX_BASELINE = 15
        # Trial time
        self.T_MIN = 1
        self.T_MAX = 3.5

        self.event_id = dict(Arriba=31, Abajo=32, Derecha=33, Izquierda=34)
        self.baseline_id = dict(Baseline=13)
        self.MONTAGE = mne.channels.make_standard_montage("biosemi128")

        self.Ref_channels = ["EXG1", "EXG2"]
        self.Gaze_channels = ["EXG3", "EXG4"]
        self.Blinks_channels = ["EXG5", "EXG6"]
        self.Mouth_channels = ["EXG7", "EXG8"]
        
    def get_raw_data(self, subject, session):
        rawdata, num_s = extract_subject_from_bdf(self.config.data_dir, subject, session)
        return rawdata
    
    def correct_events_and_set_reference(self, rawdata, subject, session):
        events = get_events_from_raw(rawdata, subject, session)
        if self.config.DBG: print(f"\nChecking events for subject {subject}, session {session}")
        # Check and Correct baseline tags
        events = check_baseline_tags(events)

        # Check and Correct event
        events = event_correction(events=events)

        event_array = events.to_numpy()
        event_array = np.array(event_array, dtype=int)

        rawdata.event = event_array
        rawdata.set_eeg_reference(ref_channels=self.Ref_channels)

        return rawdata, events

    def apply_configured_filtering(self, rawdata):
        if self.config.notch_bool:
            rawdata = mne.io.Raw.notch_filter(rawdata, freqs=50, verbose=self.config.DBG)

        if self.config.filter_bool:
            rawdata.filter(self.config.low_cut, self.config.high_cut, verbose=self.config.DBG)

        return rawdata

    def get_baseline_epochs(self, rawdata) -> mne.Epochs:
        event_array = rawdata.event
        t_baseline = (
            event_array[event_array[:, 2] == 14, 0]
            - event_array[event_array[:, 2] == 13, 0]
        ) / rawdata.info["sfreq"]

        t_baseline = t_baseline[0]

        return mne.Epochs(
            rawdata,
            event_array,
            event_id=self.baseline_id,
            tmin=0,
            tmax=round(t_baseline),
            picks="all",
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=None,
            verbose=self.config.DBG
        )
    
    def get_eeg_epochs(self, rawdata, baseline_epochs=None) -> mne.Epochs:
        picks_eeg = mne.pick_types(
            rawdata.info,
            eeg=True,
            exclude=["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6", "EXG7", "EXG8"],
            stim=False,
        )

        return mne.Epochs(
            rawdata,
            rawdata.event,
            event_id=self.event_id,
            tmin=-0.5,
            tmax=4,
            picks=picks_eeg,
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=None,
            verbose=self.config.DBG
        )
    
    def get_exg_epochs(self, rawdata) -> mne.Epochs:
        picks_eog = mne.pick_types(
            rawdata.info,
            eeg=False,
            stim=False,
            include=["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6", "EXG7", "EXG8"],
        )
        return mne.Epochs(
            rawdata,
            rawdata.event,
            event_id=self.event_id,
            tmin=-0.5,
            tmax=4,
            picks=picks_eog,
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            verbose=self.config.DBG
        )
    
    def apply_configured_ica(self, rawdata, eeg_epochs) -> mne.Epochs:
        if not self.config.ica_bool: return eeg_epochs

        picks_vir = mne.pick_types(
            rawdata.info,
            eeg=True,
            include=[
                "EXG1",
                "EXG2",
                "EXG3",
                "EXG4",
                "EXG5",
                "EXG6",
                "EXG7",
                "EXG8",
            ],
            stim=False,
        )
        epochsEEG_full = mne.Epochs(
            rawdata,
            rawdata.event,
            event_id=self.event_id,
            tmin=-0.5,
            tmax=4,
            picks=picks_vir,
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=None,
            verbose=self.config.DBG
            
        )

        # Liberate Memory for ICA processing
        del rawdata

        # Creating the ICA object
        ica = mne.preprocessing.ICA(
            n_components=self.config.ica_components,
            random_state=self.config.ica_random_state,
            method=self.config.ica_method,
            fit_params=self.config.ica_fit_params,
            verbose=self.config.DBG
        )

        # Fit ICA, calculate components
        ica.fit(eeg_epochs)
        ica.exclude = []

        exg_channels = [f"EXG{i}" for i in range(3, 9)]
        # Detect sources by correlation
        for ch in exg_channels:
            print(f"\nDetecting sources correlated with {ch}...")
            eog_idx, scores = ica.find_bads_eog(epochsEEG_full, ch_name=ch)
            ica.exclude.extend(eog_idx)


        if self.config.DBG: print("\nAppling ICA")
        ica.apply(eeg_epochs, verbose=self.config.DBG)

        return eeg_epochs

    def save_events_file(self, events, subject, session):
        # Standarize and save events
        events = add_condition_tag(events)
        events = add_block_tag(events, N_B=session)
        events = delete_trigger_column(events)
        events = standardize_labels(events)

        # Save events
        file_name = self.handle_folder_and_file_name(subject, session, "_events.dat")
        events.to_csv(file_name, index=False)

    def save_baseline(self, baseline_epochs, subject, session):
        file_name = self.handle_folder_and_file_name(subject, session, "_baseline-epo.fif")
        baseline_epochs.save(file_name, fmt="double", split_size="2GB", overwrite=True)
        del baseline_epochs

    def save_eeg(self, eeg_epochs, subject, session):
        file_name = self.handle_folder_and_file_name(subject, session, "_eeg-epo.fif")
        eeg_epochs.save(file_name, fmt="double", split_size="2GB", overwrite=True)
        del eeg_epochs

    def adhoc_fixes(self):
        if 3 in self.config.subjects: adhoc_subject_3(root_dir=self.config.save_dir)

    def handle_folder_and_file_name(self, subject, session, file_suffix):
        file_path = self.config.save_dir / (sub_name(subject) + "/ses-0" + str(session))
        ensure_dir(str(file_path))
        return file_path / (sub_name(subject) + "_ses-0" + str(session) + file_suffix)