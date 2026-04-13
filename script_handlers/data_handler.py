import mne
import numpy as np
from pathlib import Path
from script_handlers.config_handler import Configuration
from script_handlers.path_manager import format_subject, format_session
from numpy.lib.stride_tricks import sliding_window_view
import math
import pandas as pd
import hashlib
import json
import gc
from typing import Optional
from lib.utils import ensure_dir
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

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

        self.condition_map = {
            "PUD": ["pronounced/up", "pronounced/down"],
            "PUL": ["pronounced/up", "pronounced/left"],
            "PUR": ["pronounced/up", "pronounced/right"],
            "PDL": ["pronounced/down", "pronounced/left"],
            "PDR": ["pronounced/down", "pronounced/right"],
            "PLR": ["pronounced/left", "pronounced/right"],
            "IUD": ["inner/up", "inner/down"],
            "ILR": ["inner/left", "inner/right"],
            "IUL": ["inner/up", "inner/left"],
            "IUR": ["inner/up", "inner/right"],
            "IDL": ["inner/down", "inner/left"],
            "IDR": ["inner/down", "inner/right"],
            "PUDLR": ["pronounced/up", "pronounced/down", "pronounced/right", "pronounced/left"],
            "IUDLR": ["inner/up", "inner/down", "inner/right", "inner/left"]
        }

        self.fbands = dict(config.tfr_freq_bands)
        self.fmin, self.fmax = float(config.tfr_fmin), float(config.tfr_fmax)

    # TODO: duplicate functions with results_handler.. unify it? maybe with a common 'pathHandler' class? -> each other handler class could inherit from it
    def _subject_label(self, subject) -> str:
        if isinstance(subject, (int, np.integer)) or str(subject).isdigit():
            return f"S{int(subject):02d}"
        return str(subject)

    def _build_figure_stem(self, stem: str, subject=None, group_str=None) -> str:
        """Standardize figure filename stem with subject/group labels."""
        if group_str is not None:
            return f"{group_str}_{stem}"
        if subject is not None:
            label = self._subject_label(subject)
            return f"{label}_{stem}"
        return stem

    def _figures_dir(self) -> Path:
        save_dir = Path(self.config.results_path) / "figures"
        ensure_dir(save_dir)
        return save_dir

    def _figure_name(self, stem: str) -> str:
        return f"{stem}.png"
    
    def _save_figure(self, fig, stem: str, subject=None, group_str=None, dpi=200,
                    facecolor='white', transparent=True, close_after=True) -> Path:
        """Unified figure saving with consistent logging, directory handling, and cleanup."""
        figname_stem = self._build_figure_stem(stem, subject=subject, group_str=group_str)
        save_dir = self._figures_dir()
        path = save_dir / self._figure_name(figname_stem)

        if self.config.DBG:
            print(f"\nSaving figure to: {path}")

        fig.savefig(path, dpi=dpi, facecolor=facecolor, transparent=transparent)

        if close_after:
            plt.close(fig)

        return path

    def _get_subject_path(self, subject_id: int, session_id: int) -> Path:
        subj_str = format_subject(subject_id)
        sess_str = format_session(session_id)
        return Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, sess_str, f"{subj_str}_{sess_str}")

    def load_subject_epochs(self, subject_id: int, type: str = "EEG", force_compute: bool = False, visualize_tfr: bool = False) -> mne.Epochs:
        if self.config.DBG: print(f"\nLoading data for subj-{subject_id}")
        # force_default no longer used for alignment, but for TFR instead
        # if self.config.test_condition in ["PUDLR", "PUD", "PLR"] and not force_default:
        #     print(f"Loading pre-aligned epochs for {self.config.test_condition} condition")
        #     return self.load_subject_aligned_epochs(subject_id)
        all_epochs = []
        all_events = []

        # no loading if results already exist.. TODO: Risky..?
        results_path = Path(f"{self.config.results_path}/subj{subject_id}_results.csv")
        if results_path.exists() and not force_compute:
            return None

        load_epochs = True
        tfr_cache_path = self._get_subject_tfr_cache_path(subject_id)
        if tfr_cache_path.exists() and not force_compute and self.config.test_type == "TFR":
            load_epochs = False if (type == "EEG") else True
            combined_epochs = None

        for session in self.config.sessions:
            path_prefix = self._get_subject_path(subject_id, session)
            if self.config.DBG: print(f"\nData path: {path_prefix}")
            
            if load_epochs:
                if type == "EEG":
                    epochs = mne.read_epochs(f"{path_prefix}_eeg-epo.fif", verbose="ERROR")
                elif type == "EMG":
                    epochs = mne.read_epochs(f"{path_prefix}_emg-epo.fif", verbose="ERROR")
                    # Keeping only mouth related channels
                    # epochs.info["bads"] = ["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6"] # Removing reference and eye-related channels
                all_epochs.append(epochs)
            try:
                events = pd.read_csv(f"{path_prefix}_events.dat").to_numpy()
            except Exception:
                events = np.load(f"{path_prefix}_events.dat", allow_pickle=True)

            all_events.append(events)

        if load_epochs:
            combined_epochs = mne.concatenate_epochs(all_epochs, add_offset=True, verbose="ERROR")
        combined_events = np.vstack(all_events)
        
        del all_epochs
        del all_events
        
        if type == "EEG" and load_epochs:
            combined_epochs.set_montage(self.montage)

        if load_epochs:
            if self.config.DBG: print(f"\nUpdating events for subj-{subject_id}")
            combined_epochs = self._update_events(combined_epochs, combined_events)
        del combined_events

        if self.config.avg_n_trials is not None and load_epochs:
            if self.config.DBG: print(f"\nAveraging trials ({self.config.avg_n_trials}) for subj-{subject_id}")
            combined_epochs = self._average_n_trials(combined_epochs, self.config.avg_n_trials)

        if load_epochs:
            combined_epochs = self._get_condition_epochs(combined_epochs)
        # Dropping bad epochs this late to prevent them from impacting events
        if type == "EEG" and load_epochs:
            # TODO: Add parameter? Maybe a parameter array..
            threshold = 200e-6 if subject_id == 2 else 150e-6
            combined_epochs = combined_epochs.drop_bad(reject={"eeg": threshold}, verbose=self.config.DBG)

        if self.config.DBG and load_epochs:
            # combined_epochs.plot_drop_log()
            drop_stats = combined_epochs.drop_log_stats()
            print(f"Subject {subject_id}: Total drop percentage: {drop_stats}%")

        if self.config.test_type == "TFR":
            combined_epochs = self.compute_tfr_from_epochs(combined_epochs, subject_id=subject_id, visualize=visualize_tfr, force_compute=force_compute)
            combined_epochs = combined_epochs.apply_baseline(baseline=self.config.tfr_baseline, mode=self.config.tfr_baseline_mode, verbose=self.config.DBG)
            print(f"power data shape: {combined_epochs.get_data().shape}")
        else:
            combined_epochs = combined_epochs.apply_baseline(baseline=(-0.2, 0), verbose=self.config.DBG)
            

        # From here on, combined_epochs MIGHT be a list (if TFR is computed).

        if self.config.DBG: print(f"\nCropping from {self.config.t_start}s to {self.config.t_end}s for subj-{subject_id}")
        combined_epochs = self._crop(combined_epochs)

        if self.config.ds_rate_avg is not None:
            if self.config.DBG: print(f"\nAveraging samples to match final sampling rate ({self.config.ds_rate_avg}) for subj-{subject_id}")
            combined_epochs = self._average_samples(combined_epochs)
        
        if self.config.ds_decim is not None:
            if self.config.DBG: print(f"\nDecimating samples by factor {self.config.ds_decim} for subj-{subject_id}")
            # decimate exists for Epochs, EpochsTFR and Epochs Array
            combined_epochs = combined_epochs.decimate(decim=self.config.ds_decim, verbose=self.config.DBG)

        if self.config.DBG:
            print(f"Final sampling rate: {combined_epochs.info['sfreq']}")
            print(f"Final epochs object: {combined_epochs}")

        return combined_epochs
    
    def _average_samples(self, epochs):
        current_sfreq = epochs.info['sfreq']
        
        factor = int(np.round(current_sfreq / self.config.ds_rate_avg))

        if self.config.DBG: print(f"Current sampling rate: {current_sfreq}, target: {self.config.ds_rate_avg}; Factor: {factor}")
        if factor <= 1:
            return epochs

        # TODO: 2*factor is arbitrary... Might be too much!
        window_size = 2*factor
        new_data = self._sliding_window_average(epochs.get_data().copy(), window_size=window_size, stride=factor)
        new_times = self._sliding_window_average(epochs.times, window_size=window_size, stride=factor)
        new_info = epochs.info.copy()
        with new_info._unlock():
            new_info['sfreq'] = self.config.ds_rate_avg
        
        # Scale event sample indices
        new_events = epochs.events.copy()
        offset = window_size // 2 # to center events on windows
        new_events[:, 0] = (new_events[:, 0] - offset) // factor
        sort_idx = np.argsort(new_events[:, 0])
        new_events = new_events[sort_idx]
        new_data = new_data[sort_idx]

        if self.config.DBG: print(f"Data shape after downsampling: {new_data.shape}")
        # making sure there are no duplicates
        for i in range(1, len(new_events)):
            if new_events[i, 0] <= new_events[i-1, 0]:
                new_events[i, 0] = new_events[i-1, 0] + 1
    
        new_metadata = epochs.metadata.iloc[sort_idx] if epochs.metadata is not None else None
        if self.config.test_type == "TIME":
            binned_epochs = mne.EpochsArray(
                data=new_data, 
                info=new_info, 
                events=new_events, 
                event_id=epochs.event_id, 
                metadata=new_metadata,
                tmin=new_times[0],  # Ensures the time axis starts correctly
                verbose=self.config.DBG
            )
        else:
            binned_epochs = mne.time_frequency.EpochsTFRArray(
                info=new_info,
                data=new_data,
                times=new_times,
                freqs=epochs.freqs,
                comment="Averaged Frequency Bands", 
                method=epochs.method,
                events=new_events,
                event_id=epochs.event_id,
                metadata=new_metadata,
            )
        return binned_epochs

    def _sliding_window_average(self, data, window_size, stride):
        # New shape: (..., n_windows, window_size)
        windows = sliding_window_view(data, window_shape=window_size, axis=-1)
        strided_windows = windows[..., ::stride, :]
        return strided_windows.mean(axis=-1) # mean on window dimension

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

            del condition_epochs
            del data
            del averaged_bin
            del new_events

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

        del final_data
        del final_events
        
        return averaged_epochs

    def _update_events(self, epochs: mne.Epochs, events: np.ndarray) -> mne.Epochs:
        new_events = events[:, 0:3].copy()
        new_events[:, 2] = (new_events[:, 1]) + (new_events[:, 2] + 1) * 10
        
        epochs.events = new_events
        epochs.event_id = self.event_id_map
        
        return epochs
    
    def _crop(self, epochs):
        epochs = epochs.crop(tmin=self.config.t_start, tmax=self.config.t_end)
        return epochs

    def _get_condition_epochs(self, epochs: mne.Epochs) -> mne.Epochs:
        target_keys = self.condition_map.get(self.config.test_condition)
        if not target_keys:
            raise ValueError(f"Unknown condition: {self.config.test_condition}\nPossible conditions are : {[key for key in self.condition_map.keys()]}")
        return epochs[target_keys]
    
    def _get_condition_keys(self) -> list[str]:
        target_keys = self.condition_map.get(self.config.test_condition)
        if not target_keys:
            raise ValueError(f"Unknown condition: {self.config.test_condition}\nPossible conditions are : {[key for key in self.condition_map.keys()]}")
        return target_keys

    def _compute_full_tfr(
        self,
        epochs: mne.Epochs,
        method: str = None,
        baseline: tuple = None,
        baseline_mode: str = None,
        picks: list = None,
        n_jobs: int = None,
        decim: int = None,
    ):
        method = method or self.config.tfr_method
        baseline = self.config.tfr_baseline if baseline is None else baseline
        baseline_mode = baseline_mode or self.config.tfr_baseline_mode
        n_jobs = self.config.tfr_n_jobs if n_jobs is None else n_jobs
        decim = self.config.tfr_decim if decim is None else decim

        freqs = np.linspace(self.fmin, self.fmax, int((self.fmax - self.fmin) + 1))
        n_cycles = freqs / 2
        if self.config.DBG: print(f"Wavelet length: {5/np.pi * (n_cycles * epochs.info['sfreq'] / freqs)}")
        if self.config.DBG: print(f"Computing TFR for {len(epochs)} epochs")

        if self.config.tfr_induced:
            induced_epochs_list = []
            for class_name in self.config.classes_per_condition[self.config.test_condition]:
                epochs_cond = epochs[class_name].copy()
                epochs_cond = epochs_cond.subtract_evoked()
                induced_epochs_list.append(epochs_cond)

            epochs = mne.concatenate_epochs(induced_epochs_list,
                                            verbose=self.config.DBG)
            # events order is lost above, getting it back:
            sort_indices = epochs.events[:, 0].argsort()
            epochs = epochs[sort_indices]
        
        power = epochs.compute_tfr(
            method=method,
            freqs=freqs,
            n_cycles=n_cycles,
            return_itc=False,
            decim=decim,
            average=False,
            picks=picks,
            n_jobs=n_jobs,
            verbose=self.config.DBG,
        )

        # Done at runtime to be able to change parameters:
        # if baseline is not None:
        #     power.apply_baseline(baseline=baseline, mode=baseline_mode, verbose=self.config.DBG)

        return power

    def _build_band_tfrs_from_power(self, power, method: str = None) -> mne.time_frequency.EpochsTFRArray:
        method = method or self.config.tfr_method
        full_data = power.get_data()
        freqs = np.asarray(power.freqs)

        band_data_list = []
        new_freqs = []
        for band_name, (f_min, f_max) in self.fbands.items():
            if self.config.DBG: print(f"Computing Band TFR for {band_name} band")
            freq_mask = (freqs >= f_min) & (freqs <= f_max)
            bp_data = full_data[:, :, freq_mask, :]
            band_power_avg_freq = bp_data.mean(axis=2, keepdims=True)

            band_data_list.append(band_power_avg_freq)
            new_freqs.append(np.mean([f_min, f_max]))

        combined_band_data = np.concatenate(band_data_list, axis=2)
        if self.config.DBG: print(f"Combined band data shape: {combined_band_data.shape}")
        combined_tfr = mne.time_frequency.EpochsTFRArray(
            info=power.info,
            data=combined_band_data,
            times=power.times,
            freqs=np.array(new_freqs),
            comment="Averaged Frequency Bands", 
            method=method,
            events=power.events,
            event_id=power.event_id,
            metadata=power.metadata,
        )

        del full_data
        return combined_tfr

    def _plot_tfr_grid(self, tfr_obj, condition_keys: list[str], title_prefix: str, picks: Optional[list] = None, baseline_applied: bool = False):

        fig, axes = plt.subplots(len(condition_keys), 1, figsize=(12, 3.5 * len(condition_keys)), squeeze=False)
        times = tfr_obj.times
        freqs = tfr_obj.freqs

        for row_index, condition_key in enumerate(condition_keys):
            ax = axes[row_index, 0]
            cond_tfr = tfr_obj[condition_key]
            cond_data = cond_tfr.get_data(picks=picks)

            if cond_data.size == 0:
                ax.set_title(f"{title_prefix} | {condition_key} (no data)")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Power")
                del cond_data
                del cond_tfr
                continue

            # TODO: Allow for epoch (0) or channel (1) specific display?
            # Currently averaging over both.
            mean_tfr = cond_data.mean(axis=(0, 1))
            norm = mcolors.CenteredNorm()
            if self.config.tfr_baseline_mode == "ratio" and baseline_applied:
                max_log_dev = max(abs(np.log10(mean_tfr.max())), abs(np.log10(mean_tfr.min())))
                norm = mcolors.LogNorm(vmin=10**(-max_log_dev), vmax=10**max_log_dev)

            if len(freqs) > 1:
                image = ax.imshow(
                    mean_tfr,
                    origin="lower",
                    aspect="auto",
                    extent=[times[0], times[-1], freqs[0], freqs[-1]],
                    cmap="RdBu_r",
                    norm=norm
                )
                fig.colorbar(image, ax=ax, pad=0.01)
                ax.set_ylabel("Frequency (Hz)")
                del image
            else:
                ax.plot(times, mean_tfr[0], color="tab:blue", linewidth=1.4)
                ax.axhline(0, color="black", linestyle=":", linewidth=0.9)
                ax.set_ylabel("Power")

            ax.axvline(self.config.stim_onset, color="black", linestyle="--", linewidth=1.0)
            ax.axvline(self.config.stim_offset, color="black", linestyle="--", linewidth=1.0)
            ax.set_title(f"{title_prefix} | {condition_key}")
            ax.set_xlabel("Time (s)")

            del mean_tfr
            del cond_data
            del cond_tfr

        fig.tight_layout()
        return fig

    def _visualize_tfr_debug(self, full_tfr, band_tfrs: list[mne.time_frequency.EpochsTFRArray], subject_id: int, picks: Optional[list] = None, show: bool = False, baseline_applied : bool = False):

        condition_keys = self._get_condition_keys()

        fig = self._plot_tfr_grid(full_tfr, condition_keys=condition_keys, title_prefix="Full TFR", picks=picks, baseline_applied=baseline_applied)
        self._save_figure(fig, f"S{subject_id:02d}_TFR_full", dpi=200)
        if show: plt.show()
        del fig
        gc.collect()
    
    def compute_tfr_from_epochs(self,
        epochs: mne.Epochs,
        subject_id: int,
        method: str = None,
        baseline: tuple = None,
        baseline_mode: str = None,
        picks: list = None,
        n_jobs: int = None,
        decim: int = None,
        visualize: bool = False,
        force_compute: bool = False) -> list[mne.time_frequency.EpochsTFRArray]:

        # Managing potentially cached data
        tfr_cache_path = self._get_subject_tfr_cache_path(subject_id)
        if tfr_cache_path.exists() and not force_compute:
            if self.config.DBG: print(f"Loading cached TFR for subj-{subject_id} from {tfr_cache_path}")
            full_tfr = self.load_subject_tfr(subject_id)
        else:
            if self.config.DBG: print(f"Computing TFR for subj-{subject_id} and caching to {tfr_cache_path}")
            full_tfr = self._compute_full_tfr(
                epochs,
                method=method,
                baseline=baseline,
                baseline_mode=baseline_mode,
                picks=picks,
                n_jobs=n_jobs,
                decim=decim,
            )
            # if self.config.DBG: print(full_tfr)
            self.save_subject_tfr(full_tfr, subject_id)

        if self.config.tfr_band_average:
            avg_band_powers = self._build_band_tfrs_from_power(full_tfr, method=method)

            if visualize:
                self._visualize_tfr_debug(
                    full_tfr,
                    band_tfrs=avg_band_powers,
                    subject_id=subject_id,
                    picks=picks,
                    show=False,
                )
                # DBG prints where baselined TFR is saved for subj+10
                baselined_tfr = full_tfr.apply_baseline(baseline=self.config.tfr_baseline, mode=self.config.tfr_baseline_mode, verbose=self.config.DBG)
                self._visualize_tfr_debug(baselined_tfr, None, subject_id+10, baseline_applied=True)

            del full_tfr
            gc.collect()
            
            return avg_band_powers
        else:
            return full_tfr

    def _build_tfr_cache_payload(self) -> dict:
        baseline = list(self.config.tfr_baseline) if self.config.tfr_baseline is not None else None
        freq_bands = [
            (name, float(band[0]), float(band[1]))
            for name, band in sorted(self.fbands.items(), key=lambda item: item[0])
        ]

        return {
            "avg_n_trials": self.config.avg_n_trials,
            "method": self.config.tfr_method,
            "fmin": float(self.config.tfr_fmin),
            "fmax": float(self.config.tfr_fmax),
            "baseline": baseline,
            "baseline_mode": self.config.tfr_baseline_mode,
            "decim": int(self.config.tfr_decim),
            "freq_bands": freq_bands,
        }

    def _get_subject_tfr_cache_path(self, subject_id: int) -> Path:
        subj_str = format_subject(subject_id)
        payload = self._build_tfr_cache_payload()
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        fingerprint = hashlib.sha1(payload_json.encode("utf-8")).hexdigest()[:12]

        avg_tag = f"avg-{self.config.avg_n_trials}" if self.config.avg_n_trials is not None else "avg-none"
        cond_tag = f"cond-{self.config.test_condition}"
        file_name = f"{subj_str}_TFR_{cond_tag}_{avg_tag}_cfg-{fingerprint}.h5"

        return Path(self.root_dir, "derivatives", self.config.data_type or "", subj_str, "tfr_cache", file_name)
    
    def save_subject_tfr(self, tfr_list: list[mne.time_frequency.EpochsTFRArray], subject_id: int):
        cache_path = self._get_subject_tfr_cache_path(subject_id)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        mne.time_frequency.write_tfrs(str(cache_path), tfr_list, overwrite=True)
    
    def load_subject_tfr(self, subject_id: int) -> list[mne.time_frequency.EpochsTFRArray]:
        cache_path = self._get_subject_tfr_cache_path(subject_id)
        return mne.time_frequency.read_tfrs(str(cache_path), verbose="ERROR")