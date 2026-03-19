import mne
import numpy as np
from pathlib import Path
from script_handlers.config_handler import Configuration
from script_handlers.path_manager import format_subject, format_session
import math
import pandas as pd

class EEGDataLoader:
    def __init__(self, config: Configuration):
        self.config = config
        self.root_dir = Path(config.data_path)
        self.montage = mne.channels.make_standard_montage(config.eeg_layout)
        
        self.event_id_map = {
            "pronounced/up": 10, "pronounced/down": 11,
            "pronounced/right": 12, "pronounced/left": 13,
            "inner/up": 20, "inner/down": 21,
            "inner/right": 22, "inner/left": 23,
            "visualised/up": 30, "visualised/down": 31,
            "visualised/right": 32, "visualised/left": 33
        }

        self.fbands = dict(config.tfr_freq_bands)
        self.fmin, self.fmax = float(config.tfr_fmin), float(config.tfr_fmax)

    def _get_subject_path(self, subject_id: int, session_id: int) -> Path:
        subj_str = format_subject(subject_id)
        sess_str = format_session(session_id)
        return Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, sess_str, f"{subj_str}_{sess_str}")

    def load_subject_epochs(self, subject_id: int, type: str = "EEG", force_default: bool = True) -> mne.Epochs:
        if self.config.DBG: print(f"\nLoading data for subj-{subject_id}")
        if self.config.test_condition in ["PUDLR", "PUD", "PLR"] and not force_default:
            print(f"Loading pre-aligned epochs for {self.config.test_condition} condition")
            return self.load_subject_aligned_epochs(subject_id)
        all_epochs = []
        all_events = []

        for session in self.config.sessions:
            path_prefix = self._get_subject_path(subject_id, session)
            if self.config.DBG: print(f"\nData path: {path_prefix}")
            
            if type == "EEG":
                epochs = mne.read_epochs(f"{path_prefix}_eeg-epo.fif", verbose="ERROR")
            elif type == "EMG":
                epochs = mne.read_epochs(f"{path_prefix}_emg-epo.fif", verbose="ERROR")
                # Keeping only mouth related channels
                # epochs.info["bads"] = ["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6"] # Removing reference and eye-related channels
            try:
                events = pd.read_csv(f"{path_prefix}_events.dat").to_numpy()
            except Exception:
                events = np.load(f"{path_prefix}_events.dat", allow_pickle=True)

            all_epochs.append(epochs)
            all_events.append(events)

        combined_epochs = mne.concatenate_epochs(all_epochs, add_offset=True, verbose="ERROR")
        combined_events = np.vstack(all_events)
        
        if type == "EEG":
            combined_epochs.set_montage(self.montage)

        if self.config.DBG: print(f"\nUpdating events for subj-{subject_id}")
        combined_epochs = self._update_events(combined_epochs, combined_events)

        if self.config.avg_n_trials is not None:
            if self.config.DBG: print(f"\nAveraging trials ({self.config.avg_n_trials}) for subj-{subject_id}")
            combined_epochs = self._average_n_trials(combined_epochs, self.config.avg_n_trials)

        combined_epochs = self._get_condition_epochs(combined_epochs)
        # Dropping bad epochs this late to prevent them from impacting events
        if type == "EEG":
            # TODO: Add parameter? Maybe a parameter array..
            threshold = 200e-6 if subject_id == 2 else 150e-6
            combined_epochs = combined_epochs.drop_bad(reject={"eeg": threshold}, verbose=self.config.DBG)

        if self.config.DBG:
            # combined_epochs.plot_drop_log()
            drop_stats = combined_epochs.drop_log_stats()
            print(f"Subject {subject_id}: Total drop percentage: {drop_stats}%")

        if self.config.test_type == "TFR":
            # Try loading from file if it exists -> not yet, might require configuration (avg etc...):
            # try:
            #     combined_epochs = self.load_subject_tfr(subject_id)
            # except FileNotFoundError:
            # print(f"Computing TFR for subj-{subject_id}")
            combined_epochs = self.compute_tfr_from_epochs(combined_epochs)

        # From here on, combined_epochs MIGHT be a list (if TFR is computed).

        if self.config.DBG: print(f"\nCropping from {self.config.t_start}s to {self.config.t_end}s for subj-{subject_id}")
        combined_epochs = self._crop(combined_epochs)

        return combined_epochs
    
    def save_aligned_epochs(self, epochs: mne.Epochs, subject_id: int, type: str = "EEG"):
        subj_str = format_subject(subject_id)
        path_prefix = Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, f"{subj_str}_aligned_2")
        if type == "EEG":
            epochs.save(f"{path_prefix}_eeg-epo.fif", overwrite=True, verbose="ERROR")

    def load_subject_aligned_epochs(self, subject_id: int):
        subj_str = format_subject(subject_id)
        path_prefix = Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, f"{subj_str}_aligned_2")
        epochs = mne.read_epochs(f"{path_prefix}_eeg-epo.fif", preload=True, verbose="ERROR")

        if self.config.DBG: print(f"\nCropping from {self.config.t_start}s to {self.config.t_end}s for subj-{subject_id}")
        epochs = self._crop(epochs)

        # Averaging was not done before saving the aligned epochs.
        if self.config.avg_n_trials is not None:
            if self.config.DBG: print(f"\nAveraging trials ({self.config.avg_n_trials}) for subj-{subject_id}")
            epochs = self._average_n_trials(epochs, self.config.avg_n_trials)

        epochs = self._get_condition_epochs(epochs)

        return epochs

    
    def _average_n_trials(self, epochs: mne.Epochs, n_combine: int) -> mne.Epochs:

        all_averaged_data = []
        all_new_events = []
        
        # self.event_id_map; but key is ID and value is name
        event_id_dict = {v: k for k, v in epochs.event_id.items()}
        
        for event_val in np.unique(epochs.events[:, 2]): # Need to average for each condition/event
            condition_epochs = epochs[event_id_dict[event_val]]
            data = condition_epochs.get_data()  # [trials, channels, times)
            
            n_trials = data.shape[0]
            n_new_bins = math.ceil(n_trials / n_combine)
            
            data_packs = np.array_split(data, n_new_bins, axis=0) # might be less than n_combine in each, but the whole array is used
            averaged_bin = np.stack([np.mean(b, axis=0) for b in data_packs])
            all_averaged_data.append(averaged_bin)
            
            new_events = np.zeros((n_new_bins, 3), dtype=int) # [timestamps, 0, event_id]
            new_events[:, 2] = event_val
            all_new_events.append(new_events) # timestamps are kept empty for now

        final_data = np.concatenate(all_averaged_data, axis=0)
        final_events = np.concatenate(all_new_events, axis=0)
        final_events[:, 0] = np.arange(len(final_events)) # timestamps are simply given as an order, should work...?
        
        averaged_epochs = mne.EpochsArray(
            final_data, 
            epochs.info, 
            events=final_events, 
            tmin=epochs.tmin, 
            event_id=epochs.event_id,
            verbose=False
        )
        
        return averaged_epochs

    def _update_events(self, epochs: mne.Epochs, events: np.ndarray) -> mne.Epochs:
        new_events = events[:, 0:3].copy()
        new_events[:, 2] = (new_events[:, 1]) + (new_events[:, 2] + 1) * 10
        
        epochs.events = new_events
        epochs.event_id = self.event_id_map
        
        return epochs
    
    def _crop(self, epochs):
        if isinstance(epochs, mne.Epochs):
            epochs.crop(tmin=self.config.t_start, tmax=self.config.t_end)
        elif isinstance(epochs, list):
            epochs = [epoch.crop(tmin=self.config.t_start, tmax=self.config.t_end) for epoch in epochs]
        return epochs

    def _get_condition_epochs(self, epochs: mne.Epochs) -> mne.Epochs:
        condition_map = {
            "PUD": ["pronounced/up", "pronounced/down"],
            "PLR": ["pronounced/left", "pronounced/right"],
            "IUD": ["inner/up", "inner/down"],
            "ILR": ["inner/left", "inner/right"],
            "PUDLR": ["pronounced"],
            "IUDLR": ["inner"]
        }
        
        target_keys = condition_map.get(self.config.test_condition)
        if not target_keys:
            raise ValueError(f"Unknown condition: {self.config.test_condition}\nPossible conditions are : {[key for key in condition_map.keys()]}")
            
        return epochs[target_keys]
    
    def compute_tfr_from_epochs(self, epochs: mne.Epochs, method: str = None, baseline: tuple = None, baseline_mode: str = None, picks: list = None, n_jobs: int = None, decim: int = None) -> list[mne.time_frequency.EpochsTFRArray]:
        method = method or self.config.tfr_method
        baseline = self.config.tfr_baseline if baseline is None else baseline
        baseline_mode = baseline_mode or self.config.tfr_baseline_mode
        n_jobs = self.config.tfr_n_jobs if n_jobs is None else n_jobs
        decim = self.config.tfr_decim if decim is None else decim

        freqs = np.linspace(self.fmin, self.fmax, int((self.fmax - self.fmin) + 1))
        n_cycles = freqs/2

        power = epochs.compute_tfr(method=method,
                                   freqs=freqs,
                                   n_cycles=n_cycles,
                                   return_itc=False,
                                   decim=decim,
                                   average=False, # one TFR per trial
                                   picks=picks,
                                   n_jobs=n_jobs,
                                   verbose=self.config.DBG,)

        if baseline is not None:
            power.apply_baseline(baseline=baseline, mode=baseline_mode, verbose=self.config.DBG)

        # power shape : (n_epochs, n_channels, n_freqs, n_times)
        # Averaging for each frequency band
        avg_band_powers = []
        for band_name, (f_min, f_max) in self.fbands.items():
            bp_data = power.get_data(fmin=f_min, fmax=f_max)
            # print(bp_data.shape) # (n_epochs, n_channels, n_freqs, n_times)
            band_power_avg_freq = bp_data.mean(axis=2, keepdims=True)  # Average over frequencies
            # print(band_power_avg_freq.shape) # (n_epochs, n_channels, 1, n_times)

            # Filling with average band frequency
            avg_band_powers.append(mne.time_frequency.EpochsTFRArray(
                info=power.info,
                data=band_power_avg_freq,
                times=power.times,
                freqs=np.array([np.mean([f_min, f_max])]),
                comment=band_name,
                method=method,
                events=power.events,
                event_id=power.event_id,
                metadata=power.metadata
            ))

        if self.config.DBG:
            # print(epochs)
            for tfr in avg_band_powers:
                print(tfr)
        
        return avg_band_powers
    
    def save_subject_tfr(self, tfr: mne.time_frequency.EpochsTFRArray, subject_id: int):
        subj_str = format_subject(subject_id)
        path_prefix = Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, f"{subj_str}_TFR")
        tfr.save(f"{path_prefix}.h5", overwrite=True)
    
    def load_subject_tfr(self, subject_id: int) -> mne.time_frequency.EpochsTFRArray:
        subj_str = format_subject(subject_id)
        path_prefix = Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, f"{subj_str}_TFR")
        return mne.time_frequency.read_tfrs(f"{path_prefix}.h5")