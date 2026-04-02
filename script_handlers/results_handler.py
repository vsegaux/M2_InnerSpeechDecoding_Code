from sklearn.calibration import LabelEncoder
from script_handlers.config_handler import Configuration
# matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path
import numpy as np
from lib.utils import ensure_dir
import mne
from script_handlers.path_manager import build_subject_file, build_group_file
from mne.decoding import get_coef
from scipy.ndimage import gaussian_filter
from mne.stats import spatio_temporal_cluster_1samp_test
from scipy.spatial.distance import cosine
import shap
from mne.decoding import SlidingEstimator
import torch
from tqdm import tqdm
import pandas as pd

class ResultsHandler:
    def __init__(self, config: Configuration):
        self.config = config
        sns.set_theme(style="ticks")

    def _subject_label(self, subject) -> str:
        if isinstance(subject, (int, np.integer)) or str(subject).isdigit():
            return f"S{int(subject):02d}"
        return str(subject)

    def _context_suffix(self) -> str:
        fname = self.config._build_results_folder_name()
        fname = fname.replace("__", " | ")

        return fname

    def _full_title(self, main_title: str) -> str:
        return f"{main_title}\n{self._context_suffix()}"

    def _figures_dir(self) -> Path:
        save_dir = Path(self.config.results_path) / "figures"
        ensure_dir(save_dir)
        return save_dir

    def _figure_name(self, stem: str) -> str:
        return f"{stem}.png"

    def plot_group_results(self, df):
        fig, ax = plt.subplots(1, figsize=(12, 6))
        
        ax.axhline(y=(1.0/self.config.class_per_condition[self.config.test_condition]),
                   color="k", ls="--", label="Chance level")
        ax.axvline(x=self.config.stim_onset, color="k", ls="-") # plotting the stimulus onset
        ax.axvline(x=self.config.stim_offset, color="k", ls="-") # and offset
        ax.axvspan(self.config.stim_onset, self.config.stim_offset, alpha=0.1, color="black") # plotting the stimulus duration

        if self.config.DBG: print("\nComputing average decoding accuracy")
        # Checking if df contains frequency band information:
        if "band" in df.columns:
            # Plotting separate lines for each frequency band
            bands = df["band"].unique()
            for band in bands:
                band_df = df[df["band"] == band]
                sns.lineplot(
                    data=band_df,
                    x="time",
                    y="score",
                    ax=ax,
                    lw=2,
                    estimator="mean",
                    errorbar=("ci", 95),
                    n_boot=1000,
                    label=f"{band} ({self.config.tfr_freq_bands[band][0]}-{self.config.tfr_freq_bands[band][1]} Hz)"
                )
        else:
            sns.lineplot(
                data=df, 
                x="time", 
                y="score", 
                ax=ax,
                lw=2, 
                estimator="mean", 
                errorbar=("ci", 95),
                n_boot=1000,
                label="Average accuracy"
            )

        ax.set_title(
            self._full_title(f"Decoding Accuracy Over Time (Group)"),
            size=12,
            weight=700,
        )
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy (AUC)", size=12)
        plt.legend(loc="upper right")
        plt.tight_layout()

        if self.config.save_fig:
            self._save_figure(fig, "decoding_acc_over_time", dpi=200)
        else:
            plt.close()

    def _build_figure_stem(self, stem: str, subject=None, group_str=None) -> str:
        """Standardize figure filename stem with subject/group labels."""
        if group_str is not None:
            return f"{group_str}_{stem}"
        if subject is not None:
            label = self._subject_label(subject)
            return f"{label}_{stem}"
        return stem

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

    def _save_auxiliary_data(self, data, stem: str, subject=None, group_str=None, data_type='npy') -> Path:
        """Save auxiliary numpy arrays or other data alongside figures."""
        if group_str is not None or (subject is not None and not str(subject).isdigit()):
            pattern_path = build_group_file(self.config.results_path, f"{stem}.{data_type}", create_dir=True)
        else:
            pattern_path = build_subject_file(self.config.results_path, int(subject), f"{stem}.{data_type}", create_dir=True)

        if data_type == 'npy':
            np.save(pattern_path, data)
        else:
            raise ValueError(f"Unsupported data_type: {data_type}")

        return pattern_path
    
    def _load_auxiliary_data(self, stem: str, subject=None, group_str=None, data_type='npy'):
        """Load auxiliary numpy arrays or other data."""
        if group_str is not None or (subject is not None and not str(subject).isdigit()):
            pattern_path = build_group_file(self.config.results_path, f"{stem}.{data_type}", create_dir=True)
        else:
            pattern_path = build_subject_file(self.config.results_path, int(subject), f"{stem}.{data_type}", create_dir=True)

        if data_type == 'npy':
            return np.load(pattern_path)
        else:
            raise ValueError(f"Unsupported data_type: {data_type}")


    def _compute_AUC_above_and_below(self, results_df):
        mean_trace = results_df.groupby("time")["score"].mean()
        chance_threshold = 1.0 / self.config.class_per_condition[self.config.test_condition]

        above_chance = (mean_trace.values - chance_threshold).clip(min=0)
        auc_above = np.trapezoid(above_chance, mean_trace.index.values)
        below_chance = (chance_threshold - mean_trace.values).clip(min=0)
        auc_below = np.trapezoid(below_chance, mean_trace.index.values)

        return auc_above, auc_below
    
    def compute_metrics(self, results_df, run_idx=0):
        # results_df columns: # [time|score|subject|condition]
        # Computing metrics only during production phase
        action_phase_df = results_df[results_df["time"] >= self.config.stim_offset]
        baseline_df = results_df[results_df["time"] < self.config.stim_onset]

        # mean accros all subjects for each time point
        baseline_acc_mean = baseline_df.groupby("time")["score"].mean()
        baseline_acc_std = baseline_acc_mean.std()
        baseline_auc_above, baseline_auc_below = self._compute_AUC_above_and_below(baseline_df)
        baseline_max_acc = baseline_acc_mean.max()
        
        # mean accros all subjects for each time point
        action_phase_df_mean = action_phase_df.groupby("time")["score"].mean()

        if "band" in action_phase_df.columns:
            max_acc = []
            min_acc = []
            auc_above, auc_below = [], []
            acc_std = []
            snr = []
            rmssd = []
            auc_snr = []
            auc_snr_2 = []
            band_names = []

            bands = action_phase_df["band"].unique()
            for band in bands:
                band_df = action_phase_df[action_phase_df["band"] == band].drop(columns=["band"])
                band_df_mean = band_df.groupby("time")["score"].mean()
                band_max_acc = band_df_mean.max()
                band_min_acc = band_df_mean.min()
                band_auc_above, band_auc_below = self._compute_AUC_above_and_below(band_df)
                band_acc_std = band_df_mean.std()
                band_snr = band_max_acc / baseline_acc_std
                band_rmssd = np.sqrt(np.mean(np.diff(band_df_mean.values) ** 2))
                band_auc_snr = band_auc_above / band_auc_below if band_auc_below > 0 else np.inf
                band_auc_snr_2 = band_auc_above / baseline_auc_above
                band_names.append(band)
                max_acc.append(band_max_acc)
                min_acc.append(band_min_acc)
                auc_above.append(band_auc_above)
                auc_below.append(band_auc_below)
                acc_std.append(band_acc_std)
                snr.append(band_snr)
                rmssd.append(band_rmssd)
                auc_snr.append(band_auc_snr)
                auc_snr_2.append(band_auc_snr_2)
        else:
            max_acc = action_phase_df_mean.max()
            min_acc = action_phase_df_mean.min()
            auc_above, auc_below = self._compute_AUC_above_and_below(action_phase_df)
            acc_std = action_phase_df_mean.std()
            snr = max_acc / baseline_acc_std
            rmssd = np.sqrt(np.mean(np.diff(action_phase_df_mean.values) ** 2))

            auc_snr = auc_above / auc_below if auc_below > 0 else np.inf
            auc_snr_2 = auc_above / baseline_auc_above

        metrics = {
        # configuration
        "run": run_idx,
        "condition": self.config.test_condition,
        "data_type": self.config.data_type,
        "test_type": self.config.test_type,
        "classifier": self.config.classifier_type,
        "pca": self.config.pca_components,
        "cv_folds": self.config.cv_folds,
        "hilbert": self.config.hilbert,
        "avg_n_trials": self.config.avg_n_trials,
    }

        classifier = str(self.config.classifier_type).lower()
        if classifier == "logistic":
            metrics.update({
                "logistic_penalty": self.config.logistic_penalty,
                "logistic_C": self.config.logistic_C,
                "logistic_class_weight": self.config.logistic_class_weight,
            })
        elif classifier == "cnn":
            metrics.update({
                "cnn_out_chans": self.config.cnn_out_chans,
                "cnn_inner_features": self.config.cnn_inner_features,
                "cnn_lr": self.config.cnn_lr,
                "cnn_max_epochs": self.config.cnn_max_epochs,
                "cnn_batch_size": self.config.cnn_batch_size,
            })
        
        if self.config.test_type == "TFR":
            metrics.update({
                "tfr_method": self.config.tfr_method,
                "tfr_fmin": self.config.tfr_fmin,
                "tfr_fmax": self.config.tfr_fmax,
                "tfr_baseline": self.config.tfr_baseline,
                "tfr_baseline_mode": self.config.tfr_baseline_mode,
                "tfr_decim": self.config.tfr_decim,
            })
        
        metrics.update({
            # Results come after the configuration columns
            "baseline_acc_std": baseline_acc_std,
            "baseline_max_acc": baseline_max_acc,
        })


        if "band" in action_phase_df.columns:
            for i, band_name in enumerate(band_names):
                metrics.update({
                    f"{band_name}_max_acc": max_acc[i],
                    f"{band_name}_min_acc": min_acc[i],
                    f"{band_name}_acc_std": acc_std[i],
                    f"{band_name}_rmssd": rmssd[i],
                    f"{band_name}_AUC_above": auc_above[i],
                    f"{band_name}_SNR_MaxAcc_on_baselineAccStd": snr[i],
                    f"{band_name}_AUC_SNR_aucAbove_on_aucBelow": auc_snr[i],
                    f"{band_name}_AUC_SNR_aucAbove_on_BaselineAucAbove": auc_snr_2[i],
            })
        else:
            metrics.update({
                    "max_acc": max_acc,
                    "min_acc": min_acc,
                    "acc_std": acc_std,
                    "rmssd": rmssd,
                    "AUC_above": auc_above,
                    "SNR_MaxAcc_on_baselineAccStd": snr,
                    "AUC_SNR_aucAbove_on_aucBelow": auc_snr,
                    "AUC_SNR_aucAbove_on_BaselineAucAbove": auc_snr_2,
            })

        return metrics

    def get_sensor_contrib_wrapper(self, fitted_time_decoder, epochs, subject, force_recompute=False):
        if isinstance(fitted_time_decoder, list) and isinstance(epochs, list):
            patterns_list = []
            for i, (model, ep) in enumerate(zip(fitted_time_decoder, epochs)):
                band_name = list(self.config.tfr_freq_bands.keys())[i]
                p = self.get_sensor_contrib(model, ep, subject, force_recompute=force_recompute, band_name=band_name)
                patterns_list.append(p)
            return patterns_list
        else:
            return self.get_sensor_contrib(fitted_time_decoder, epochs, subject, force_recompute=force_recompute)

    def get_sensor_contrib(self, fitted_time_decoder : SlidingEstimator, epochs, subject, force_recompute=False, band_name=None):
        
        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing sensor contribution patterns for Subject {subject}...")
                return self._load_sensor_contrib_MNE(subject, band_name)
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing sensor contribution patterns found for Subject {subject}. Computing new ones...")

        # https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html
        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        if self.config.classifier_type.lower() in ["cnn", "mlp"]: # TODO !! Adapt to 4D, single epochs data!!
            # # Non-linera model used, computing patterns using Shapley Values based on
            # # https://braindecode.org/1.3/auto_examples/advanced_training/plot_temporal_generalization.html
            # if self.config.DBG: print("Computing Shapley values for sensor contribution...")
            # X = epochs.get_data() # Shape: (n_epochs, n_channels, n_freqs, n_times)
            # # Note: n_freqs = 1 since we should be passing only one frequency band at a time!
            # if self.config.test_type == "TFR":
            #     n_epochs, n_channels, n_freqs, n_times = X.shape
            # else:
            #     n_epochs, n_channels, n_times = X.shape
            #     n_freqs = 1
            # X = X.reshape(n_epochs, n_channels * n_freqs, n_times)

            # if self.config.hilbert and self.config.test_type == "TIME":
            #     real_part = np.real(X)
            #     imag_part = np.imag(X)
            #     X = np.concatenate([real_part, imag_part], axis=1)

            # patterns = np.zeros((n_channels, n_times))

            # estimators = fitted_time_decoder.estimators_
            # print(f"X: {X.shape}")
            # print(f"Number of estimators: {len(estimators)}")
            # # print(f"Estimator 0: {estimators[0]}")

            # try: 
            #     SHAP_values = self._load_auxiliary_data("SHAP_values", subject)
            #     y_pred_all = self._load_auxiliary_data("y_pred_all_EPOCH_TIME", subject)
            #     print(f"Loaded SHAP values for Subject {subject}")
            # except FileNotFoundError:
            #     SHAP_values = None
            #     all_epochs_shap = []
            #     y_pred_all = np.zeros((n_epochs, n_times), dtype=int)

            #     for epo_i in tqdm.tqdm(range(n_epochs), desc="Computing SHAP values", leave=False):
            #         # trying out with epoch 0, using all other epochs as background
            #         X_background = np.delete(X, epo_i, axis=0) # does not modify in-place
            #         X_target = X[epo_i:epo_i+1]
            #         # print(f"Processing epoch {epo_i}")
            #         # print(f"X_target: {X_target.shape}")
            #         # print(f"X_background: {X_background.shape}")
            #         shap_list = []
            #         for ei, this_est in enumerate(estimators):
            #             # ei also corresponds to the time index
            #             scaler = this_est.named_steps['standardscaler']
            #             nn_step = this_est.named_steps['neuralnetclassifier']
            #             pytorch_model = nn_step.module_

            #             # print(f"Condition order mapping: {nn_step.classes_}") # [0 1 2 3]

            #             X_bg_t = X_background[:, :, ei]
            #             X_tgt_t = X_target[:, :, ei]

            #             # Applying the pipeline's scaler manually
            #             X_bg_scaled = scaler.transform(X_bg_t)
            #             X_tgt_scaled = scaler.transform(X_tgt_t)

            #             bg_tensor = torch.tensor(X_bg_scaled, dtype=torch.float32)
            #             tgt_tensor = torch.tensor(X_tgt_scaled, dtype=torch.float32)

            #             e = shap.DeepExplainer(pytorch_model, bg_tensor)
            #             shap_values = e.shap_values(tgt_tensor)
            #             y_pred_all[epo_i][ei] = nn_step.predict(tgt_tensor)[0]
            #             # print(f"Predicted class for epoch {epo_i}, time {ei}: {y_pred_all[epo_i][ei]}")
            #             # TODO: FOR EACH EPOCH, Predicted class is SYSTEMATICALLY the same, AT ALL TIMES...
            #             # print(f"SHAP values for estimator {ei}: {shap_values.shape}")
            #             # SHAP shape: (1, 128, 4) for 4 conditions -> (1, n_channels, n_conditions)
            #             shap_list.append(shap_values[0, :]) # (n_channels, n_conditions)
            #         shap_list = np.asarray(shap_list) # (n_times, n_channels, n_conditions)
            #         all_epochs_shap.append(shap_list)

            #     SHAP_values = np.asarray(all_epochs_shap)
            #     print(f"all_epochs_shap.shape: {SHAP_values.shape}") # (n_epochs, n_times, n_channels, n_conditions)
            #     self._save_auxiliary_data(SHAP_values, "SHAP_values", subject)
            #     self._save_auxiliary_data(y_pred_all, "y_pred_all_EPOCH_TIME", subject)

            #     classes = nn_step.classes_
            #     print(f"Model classes: {classes}") # corresponding to up, down, right, left
            
            # classes = [0, 1, 2, 3]
            # events_ = LabelEncoder().fit_transform(epochs.events[:,-1])
            # classe_label = ["up", "down", "right", "left"]

            # patterns = []
            # for condition_idx, condition_label in enumerate(classes):
            #     epoch_indices = np.asarray(events_ == condition_label).nonzero()[0]
            #     # print(f"Epochs count for condition '{condition_label}': {len(epoch_indices)}")

            #     # fetch only the right epochs, with the right condition
            #     condition_shap = SHAP_values[epoch_indices, :, :, condition_idx] # selecting only the ones that were well predicted...
            #     # print(f"SHAP values for condition {condition_label}: {condition_shap.shape}")
            #     shap_mean = condition_shap.mean(axis=0) # Shape: (n_times, n_channels)
                
            #     # Transpose for MNE EvokedArray: needs (n_channels, n_times)
            #     patterns.append(np.transpose(shap_mean))
                
            #     # evoked_time_gen = mne.EvokedArray(shap_list_t, epochs.info, tmin=epochs.times[0])
            #     # joint_kwargs = dict(
            #     #     ts_args=dict(time_unit="s", scalings=1, units=dict(eeg="SHAP", grad="SHAP")),
            #     #     topomap_args=dict(time_unit="s", scalings=1),
            #     # )
                
            #     # fig = evoked_time_gen.plot_joint(
            #     #     times=np.arange(-0.5, 1.5, 0.100), title=f"SHAP patterns: Condition {classe_label[condition_label]}", **joint_kwargs
            #     # )
            #     # self._save_figure(fig, f"SHAP_patterns_condition_{classe_label[condition_label]}", subject=subject, dpi=200)

            # patterns = np.asarray(patterns)
            # patterns = np.transpose(patterns, (1, 0, 2)) # (channels, conditions, times)
            # print(f"Final patterns shape: {patterns.shape}")
            patterns = [] #TODO!!!
        else:
            # may have 128*2 rows because of Hilbert transform (real:imaginary)
            # handle vectorizer correcly
            patterns = get_coef(fitted_time_decoder, "patterns_", inverse_transform=True)
        
        print(f"Final patterns shape: {patterns.shape}")
        # TIME data: pattern shape (n_conditions, n_channels, n_times)
        # TFR data: pattern shape (n_freqs, n_channels, n_conditions, n_times)
        is_tfr = len(patterns.shape) == 4
        if is_tfr and patterns.shape[2] == len(np.unique(epochs.events[:, -1])):
            patterns = np.transpose(patterns, (2, 1, 0, 3))
        
        print(f"Transposed patterns shape: {patterns.shape}")

        n_expected_chans = epochs.info['nchan']
        current_chans = patterns.shape[1]
        if current_chans == 2 * n_expected_chans:
            if self.config.DBG: print("Recovering envelop from real+imaginary data")
            real_part = patterns[:, :n_expected_chans, ...]
            imag_part = patterns[:, n_expected_chans:, ...]
            patterns = np.sqrt(real_part**2 + imag_part**2) # still in sensor space

        if multi_class:
            classes = [0, 1, 2, 3]
            events_ = LabelEncoder().fit_transform(epochs.events[:,-1])
            classe_label = ["up", "down", "right", "left"]

            for condition_idx, condition_label in enumerate(classes):
                condition_data = patterns[condition_idx] # (n_chans, n_times) OR (n_chans, n_freqs, n_times)
                title_str = f"Sensor patterns: Condition {classe_label[condition_label]}"

                if is_tfr:
                    frequencies = np.asarray([(freqs[1] + freqs[0])/2 for key, freqs in self.config.tfr_freq_bands.items()])
                    print(f"Frequencies: {frequencies}")
                    print(f"Condition data shape: {condition_data.shape}")
                    mne_obj = mne.time_frequency.AverageTFRArray(
                        info=epochs.info, data=condition_data, times=epochs.times,
                        freqs=frequencies, nave=1, comment=classe_label[condition_label]
                    )
                    evoked_figure = mne_obj.plot_joint(
                        # Optionnal timefreqs arg. If left empty, computes a single sensor contrib plot at "peak" value
                        timefreqs=((0.16, frequencies[0]), (0.6, frequencies[1]), (1.2, frequencies[2])),
                        title=self._full_title(title_str), show=False
                    )
                else:
                    mne_obj = mne.EvokedArray(condition_data, epochs.info, tmin=epochs.times[0])
                    joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
                    evoked_figure = mne_obj.plot_joint(
                        times=np.arange(epochs.times[0], epochs.times[-1], 0.200),
                        title=self._full_title(title_str), show=False, **joint_kwargs
                    )

                main_ax = None
                for ax in evoked_figure.axes:
                    if ax.get_xlabel() == 'Time (s)':
                        main_ax = ax
                        print("FOUND TIME AXIS")
                        break
                main_ax.axvspan(self.config.tfr_baseline[0], self.config.tfr_baseline[1], color='gray', alpha=0.3)
                main_ax.axvline(x=self.config.stim_onset, color='k', linestyle='--', linewidth=1.5)
                main_ax.axvline(x=self.config.stim_offset, color='k', linestyle='--', linewidth=1.5)

                figure_stem = f"sensor_contrib_patterns_{classe_label[condition_label]}" if band_name is None else f"sensor_contrib_patterns_{band_name}_{classe_label[condition_label]}"
                patterns_stem = f"sensor_contrib_MNE_patterns_{classe_label[condition_label]}" if band_name is None else f"sensor_contrib_MNE_patterns_{band_name}_{classe_label[condition_label]}"
                self._save_figure(evoked_figure, figure_stem, subject=subject, dpi=200)
                self._save_auxiliary_data(patterns, patterns_stem, subject=subject)
        
            patterns = np.mean(patterns, axis=0)

        title_str = f"Sensor Patterns ({self._subject_label(subject)})"

        if is_tfr:
            mne_obj_avg = mne.time_frequency.AverageTFRArray(
                info=epochs.info, data=patterns, times=epochs.times,
                freqs=frequencies, nave=self.config.class_per_condition[self.config.test_condition], comment="Average"
            )
            evoked_figure = mne_obj_avg.plot_joint(
                timefreqs=((0.16, frequencies[0]), (0.6, frequencies[1]), (1.2, frequencies[2])),
                title=self._full_title(title_str), show=False)
        else:
            mne_obj_avg = mne.EvokedArray(patterns, epochs.info, tmin=epochs.times[0])
            evoked_figure = mne_obj_avg.plot_joint(
                times=np.arange(epochs.times[0], epochs.times[-1], 0.200),
                title=self._full_title(title_str), show=False, **joint_kwargs
            )
        
        main_ax = None
        for ax in evoked_figure.axes:
            if ax.get_xlabel() == 'Time (s)':
                main_ax = ax
                print("FOUND TIME AXIS")
                break
        main_ax.axvspan(self.config.tfr_baseline[0], self.config.tfr_baseline[1], color='gray', alpha=0.3)
        main_ax.axvline(x=self.config.stim_onset, color='k', linestyle='--', linewidth=1.5)
        main_ax.axvline(x=self.config.stim_offset, color='k', linestyle='--', linewidth=1.5)

        figure_stem = f"sensor_contrib_patterns" if band_name is None else f"sensor_contrib_patterns_{band_name}"
        patterns_stem = f"sensor_contrib_MNE_patterns" if band_name is None else f"sensor_contrib_MNE_patterns_{band_name}"
        self._save_figure(evoked_figure, figure_stem, subject=subject, dpi=200)
        self._save_auxiliary_data(patterns, patterns_stem, subject=subject)

        return patterns

    def _load_sensor_contrib_MNE(self, subject, band_name=None):
        if band_name is not None:
            filename = f"sensor_contrib_MNE_patterns_{band_name}.npy"
        else:
            filename = "sensor_contrib_MNE_patterns.npy"

        path = build_subject_file(self.config.results_path, subject, filename)
        if self.config.DBG: print(f"\nLoading sensor contribution patterns from: {path}")
        if path.exists():
            return np.load(path)

        legacy_path = Path(self.config.results_path) / f"S{subject}_sensor_contrib_MNE_patterns.npy"
        return np.load(legacy_path)

    def average_rotation_angles(self, angles_list, times):
        stacked_angles = np.stack(angles_list, axis=0) # (n_subjects, n_times, n_times)
        avg_angles = np.mean(stacked_angles, axis=0) # (n_times, n_times)

        x_ticks_extent = times[[0, -1, 0, -1]]
        fig, ax = plt.subplots(1, figsize=[12, 9])
        im = ax.imshow(
            avg_angles,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
        )
        ax.set_xlabel("Time 2 (s)")
        ax.set_ylabel("Time 1 (s)")
        ax.set_title(self._full_title("Rotation Angle Matrix (Group Average)"), fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Rotation angle (degrees)")
        plt.tight_layout()
        self._save_figure(fig, "rotation_angles", group_str="AVERAGE", dpi=200)

    def average_sensor_contrib(self, patterns_list, epochs_info, epoch_times):
        # patterns_list is a list of arrays with shape (n_sensors, n_times) for each subject
        # we want to average across subjects to get a single array of shape (n_sensors, n_times)
        stacked_patterns = np.stack(patterns_list, axis=0) # shape: (n_subjects, n_sensors, n_times)
        avg_patterns = np.mean(stacked_patterns, axis=0) # shape: (n_sensors, n_times)

        title_str = f"Sensor Patterns GROUP)"
        is_tfr = len(avg_patterns.shape) == 3
        if is_tfr:
            frequencies = np.asarray([(freqs[1] + freqs[0])/2 for key, freqs in self.config.tfr_freq_bands.items()])
            mne_obj_avg = mne.time_frequency.AverageTFRArray(
                info=epochs_info, data=avg_patterns, times=epoch_times,
                freqs=frequencies, nave=self.config.class_per_condition[self.config.test_condition], comment="Average"
            )
            evoked_figure = mne_obj_avg.plot_joint(
                timefreqs=((0.16, frequencies[0]), (0.6, frequencies[1]), (1.2, frequencies[2])),
                title=self._full_title(title_str), show=False)
        else:
            mne_obj_avg = mne.EvokedArray(avg_patterns, epochs_info, tmin=epoch_times[0])
            joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
            evoked_figure = mne_obj_avg.plot_joint(
                times=np.arange(epoch_times[0], epoch_times[-1], 0.200),
                title=self._full_title(title_str), show=False, **joint_kwargs
            )
        # evoked_avg = mne.EvokedArray(avg_patterns, epochs_info, tmin=epoch_start_time)
        # joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
        # avg_fig = evoked_avg.plot_joint(
        #     times=np.arange(0.4, 1.00, 0.100),
        #     title=self._full_title("Sensor Patterns (Group Average)"),
        #     show=False,
        #     **joint_kwargs
        # )
        self._save_figure(evoked_figure, "sensor_contrib_patterns", group_str="AVERAGE", dpi=200)
        self._save_auxiliary_data(avg_patterns, "sensor_contrib_MNE_patterns", group_str="AVERAGE")

    def stats(self, X):
        # https://github.com/kingjr/decod_unseen_maintenance/blob/master/notebook/method_statistics.ipynb
        # """Statistical test applied across subjects"""
        # check input
        X = np.array(X)
        X = X[:, :, None] if X.ndim == 2 else X
        
        # stats function report p_value for each cluster
        T_obs_, clusters, p_values, _ = spatio_temporal_cluster_1samp_test(
            X, out_type='mask', n_permutations=2**12, n_jobs=4, verbose=False)
        
        # format p_values to get same dimensionality as X
        p_values_ = np.ones_like(X[0]).T
        for cluster, pval in zip(clusters, p_values):
            p_values_[cluster.T] = pval

        return np.squeeze(p_values_).T
    
    def get_rotation_angle_matrix_wrapper(self, patterns, times, subject):
        if isinstance(patterns, list):
            rot_list = []
            for i, pattern in enumerate(patterns):
                band_name = list(self.config.tfr_freq_bands.keys())[i]
                p = self.get_rotation_angle_matrix(pattern, times, subject, band_name=band_name)
                rot_list.append(p)
            return rot_list
        else:
            return self.get_rotation_angle_matrix(patterns, times, subject)

    def get_rotation_angle_matrix(self, patterns, times, subject, band_name=None):
        # Credits: https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py L168
        # """
        # Compute cosine distance between each pair of patterns,
        # Parameters:
        # - patterns: array of shape (n_sensors, n_times)
        # Returns:
        # - angle_matrix: rotation angles between each pair of patterns
        # """

        # Setting patterns shape to (n_times, n_sensors), since computed patterns are (n_sensors, n_times) initially
        patterns = patterns.T

        if patterns.ndim == 2:
            n_times, n_sensors = patterns.shape
            n_classes = 2
        else:
            raise ValueError("patterns with more than 2 dimensions not supported yet.")

        angle_matrix = np.zeros((n_times, n_times))
        for t1 in range(n_times):
            w1 = patterns[t1]
            for t2 in range(n_times):
                w2 = patterns[t2]           
                cos_dist = cosine(w1, w2)
                angle = np.arccos(1 - cos_dist)
                angle_matrix[t1, t2] = np.degrees(angle)

        # plotting the angle matrix
        x_ticks_extent = times[[0, -1, 0, -1]]
        fig, ax = plt.subplots(1, figsize=[12, 9])
        im = ax.imshow(
            angle_matrix,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
        )
        ax.axhline(self.config.stim_onset, color="k")
        ax.axvline(self.config.stim_onset, color="k")
        ax.axhline(self.config.stim_offset, color="k")
        ax.axvline(self.config.stim_offset, color="k")
        ax.set_xlabel("Time 2 (s)")
        ax.set_ylabel("Time 1 (s)")
        title_stem = f"Rotation Angle Matrix ({self._subject_label(subject)})" if band_name is None else f"Rotation Angle Matrix ({self._subject_label(subject)} - {band_name})"
        ax.set_title(self._full_title(title_stem), fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Rotation angle (degrees)")
        plt.tight_layout()
        fig_stem = f"rotation_angles" if band_name is None else f"rotation_angles_{band_name}"
        self._save_figure(fig, fig_stem, subject=subject, dpi=200)

        return angle_matrix

    def average_generalization(self, generalization_scores_list, epoch_times):

        chance = 1.0 / self.config.class_per_condition[self.config.test_condition]
        p_values = self.stats(np.array(generalization_scores_list) - chance)

        x_ticks_extent = epoch_times[[0, -1, 0, -1]]

        time_gen_avg_scores = np.mean(generalization_scores_list, axis=0)

        acc_min, acc_max = np.min(time_gen_avg_scores), np.max(time_gen_avg_scores)
        if self.config.DBG: print("Scores min and max:", acc_min, acc_max)
        max_range = max(np.abs(acc_min - chance), np.abs(acc_max - chance))
        
        clim = (chance - max_range, chance + max_range)

        # Plot mean effect size, and cluster corrected significant time points
        fig, ax = plt.subplots(1, figsize=[12, 9])
        im = ax.imshow(
            time_gen_avg_scores,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
            cmap="RdBu_r",
            vmin=clim[0],
            vmax=clim[1]
        )
        ax.set_xlabel('Test time')
        ax.set_ylabel('Train time')
        ax.set_title(self._full_title("Temporal Generalization Matrix (Group Average)"))
        # ax.set_xticks([])
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Decoding accuracy (AUC)")

        significant_mask = p_values < .05
        ax.contour(epoch_times, epoch_times, significant_mask)

        plt.tight_layout()
        self._save_figure(fig, "GROUP_generalization_matrix_with_p_value", dpi=200, facecolor="white", transparent=False, close_after=False)

    def plot_TGM(self, subject, time_gen_avg_scores, epochs: mne.Epochs = None, group_str=None, train_cond = "", test_cond = ""):

        stim_onset = self.config.stim_onset
        stim_offset = self.config.stim_offset
        chance_level = 1.0 / self.config.class_per_condition[self.config.test_condition]

        smoothing_factor = 2
        # Arbitrary setting for now
        acc_threshold = chance_level + 0.2

        if smoothing_factor is not None:

            # applying uniform filter for smoothing
            # time_gen_avg_scores = uniform_filter(time_gen_avg_scores, size=smoothing_factor)
            
            # applying Gaussian filter for smoothing
            time_gen_avg_scores = gaussian_filter(time_gen_avg_scores, sigma=smoothing_factor)
            
            
        # plotting the full (temporal generalisation) matrix
        fig, ax = plt.subplots(1, figsize=[12, 9])

        acc_min, acc_max = np.min(time_gen_avg_scores), np.max(time_gen_avg_scores)
        if self.config.DBG: print("Scores min and max:", acc_min, acc_max)
        max_range = max(np.abs(acc_min - chance_level), np.abs(acc_max - chance_level))
        
        clim = (chance_level - max_range, chance_level + max_range)

        x_ticks_extent = epochs.times[[0, -1, 0, -1]]

        # showing the matrix
        im = ax.imshow(
            time_gen_avg_scores,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
            cmap="RdBu_r",
            vmin=clim[0],
            vmax=clim[1]
            )
        

        ax.set_xlabel(f"{test_cond} Testing time (s)")
        ax.set_ylabel(f"{train_cond} Training time (s)")

        scope_label = group_str if group_str is not None else self._subject_label(subject)
        ax.set_title(self._full_title(f"Temporal Generalization Matrix ({scope_label})"), fontweight="bold")
        ax.axhline(stim_onset, color="k")
        ax.axvline(stim_onset, color="k")
        ax.axhline(stim_offset, color="k")
        ax.axvline(stim_offset, color="k")

        # Showing diagonal
        ax.axline((stim_offset, stim_offset), slope=1, color="k")

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Decoding accuracy (AUC)")


        if acc_threshold is not None:
            significant_mask = time_gen_avg_scores > acc_threshold
            ax.contour(epochs.times, epochs.times, significant_mask)
        
        # polishing the layout
        plt.tight_layout()
        self._save_figure(fig, "generalization_matrix", subject=subject, group_str=group_str, dpi=200, facecolor="white", transparent=False)


    def save_sensor_contrib_fig(self, scores, epochs, subject):
        evoked_scores = mne.EvokedArray(
            np.transpose(scores),
            epochs.info,
            tmin=epochs.times[0]
        )

        # defining the colorbar with clipping below chance_threshold
        chance_threshold = 1.0 / self.config.class_per_condition[self.config.test_condition]
        print(f"Min: {np.min(scores)}, Max: {np.max(scores)}")
        vmin, vcenter, vmax = chance_threshold, (np.max(scores)+ chance_threshold)/2.0, np.max(scores)+0.01
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        fig = evoked_scores.plot_topomap(
            times=np.arange(0.0, 2.0, 0.100),
            ch_type="eeg",
            ncols=10,
            nrows="auto",
            scalings=dict(eeg=1),
            colorbar=True,
            show=False,
            cmap="RdBu_r",
            vlim=(0.5, np.max(scores)),
            units="AUC",
            cnorm=norm,
            size=2,
            res=128
        )

        # manually adjusting colorbar limits to remove gaps
        cbar = fig.get_axes()[-1]
        cbar.set_ylim(chance_threshold, vmax)
        cbar.set_yticks(np.linspace(chance_threshold, 0.75, 7))
        cbar.set_yticklabels([f"{tick:.2f}" for tick in np.linspace(chance_threshold, 0.75, 7)])

        fig.suptitle(
            self._full_title(f"Sensor Contribution Topomaps ({self._subject_label(subject)})"),
            y=1.02,
            fontsize=11,
            fontweight="bold",
        )

        self._save_figure(fig, "sensors_contribution_to_decoding_norm", subject=subject, dpi=200, facecolor="white", transparent=False)


    def get_model_predictions_wrapper(self, fitted_time_decoder, epochs, subject, force_recompute=False):
        if isinstance(fitted_time_decoder, list) and isinstance(epochs, list):
            results = []
            for i, (model, ep) in enumerate(zip(fitted_time_decoder, epochs)):
                band_name = list(self.config.tfr_freq_bands.keys())[i]
                p = self.get_model_predictions(model, ep, subject, force_recompute=force_recompute, band_name=band_name)
                results.append(p)
            return results
        else:
            return self.get_model_predictions(fitted_time_decoder, epochs, subject, force_recompute=force_recompute)

    def get_model_predictions(self, fitted_time_decoder : SlidingEstimator, epochs, subject, force_recompute=False, band_name=None):
        file_stem = f"prediction_all_epochs"
        file_stem += f"_{band_name}" if band_name else ""
        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing results for {subject}...")
                return self._load_auxiliary_data(file_stem, subject=subject)
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing results found for Subject {subject}. Computing new ones...")

        if self.config.DBG: print("Computing model results...")
        X = epochs.get_data()
        # Note: n_freqs = 1 since we should be passing only one frequency band at a time!
        # if self.config.test_type == "TFR":
        #     n_epochs, n_channels, n_freqs, n_times = X.shape
        # else:
        #     n_epochs, n_channels, n_times = X.shape
        #     n_freqs = 1
        # X = X.reshape(n_epochs, n_channels * n_freqs, n_times)
    
        if self.config.hilbert and self.config.test_type == "TIME":
            real_part = np.real(X)
            imag_part = np.imag(X)
            X = np.concatenate([real_part, imag_part], axis=1)

        y_pred_all = fitted_time_decoder.predict(X) # equivalent to the following loops:

        # y_pred_all = np.zeros((n_epochs, n_times), dtype=int)

        # estimators = fitted_time_decoder.estimators_

        # if self.config.classifier_type.lower() in ["cnn", "mlp"]:
        #     for epo_i in tqdm(range(n_epochs), desc="Computing accuracy values", leave=False):
        #         X_target = X[epo_i:epo_i+1]
        #         for ei, this_est in enumerate(estimators):
        #             # ei also corresponds to the time index
        #             scaler = this_est.named_steps['standardscaler']
        #             nn_step = this_est.named_steps['neuralnetclassifier']

        #             X_tgt_t = X_target[:, :, ei]
        #             X_tgt_scaled = scaler.transform(X_tgt_t)
        #             tgt_tensor = torch.tensor(X_tgt_scaled, dtype=torch.float32)

        #             y_pred_all[epo_i][ei] = nn_step.predict(tgt_tensor)[0]
        #             # tqdm.write(f"Predicted class for epoch {epo_i}, time {ei}: {y_pred_all[epo_i][ei]}")
        # else: # LinearModel
        #     for epo_i in tqdm(range(n_epochs), desc="Computing accuracy values", leave=False):
        #         X_target = X[epo_i:epo_i+1]
        #         for ei, this_est in enumerate(estimators):
        #             # ei also corresponds to the time index
        #             scaler = this_est.named_steps['standardscaler']
        #             nn_step = this_est.named_steps['linearmodel']

        #             X_tgt_t = X_target[:, :, ei]
        #             X_tgt_scaled = scaler.transform(X_tgt_t)
        #             # tgt_tensor = torch.tensor(X_tgt_scaled, dtype=torch.float32)

        #             y_pred_all[epo_i][ei] = nn_step.predict(X_tgt_scaled)[0]
        #             # tqdm.write(f"Predicted class for epoch {epo_i}, time {ei}: {y_pred_all[epo_i][ei]}")

        self._save_auxiliary_data(y_pred_all, file_stem, subject=subject)

        return y_pred_all
    

    def results_to_csv(self, results, epochs, subject_id):
        # results: (n_epochs, n_times)
        y_corr = LabelEncoder().fit_transform(epochs.events[:,-1])
        scores = []
        full_epo_res = []
        for t in range(len(epochs.times)):
            y_pred = results[:, t]
            acc = np.count_nonzero(y_pred == y_corr) / len(y_corr)
            scores.append(acc)
            epo_res_df_single = pd.DataFrame({
                "prediction": y_pred,
                "target": y_corr,
                "time": t
            })
            full_epo_res.append(epo_res_df_single)
        res_df = pd.DataFrame({
            "time": epochs.times,
            "score": scores,
            "subject": subject_id,
            "condition": self.config.test_condition,
        })
        epo_res_df = pd.concat(full_epo_res, ignore_index=True)

        file_name = build_subject_file(self.config.results_path, int(subject_id), f"_eval_results.csv", create_dir=True)
        res_df.to_csv(file_name, index=False)
        file_name = build_subject_file(self.config.results_path, int(subject_id), f"_per_epoch_results.csv", create_dir=True)
        epo_res_df.to_csv(file_name, index=False)

        return res_df

    def evaluate_results(self, results_df):
        self.plot_group_results(results_df)
        metrics = self.compute_metrics(results_df)

        if self.config.test_type == "TIME":
            print(f"AUC_above: {metrics['AUC_above']:.3f} | Max Accuracy: {metrics['max_acc']:.2f}") 
        # else: # TFR
        #     for band_name, (f_min, f_max) in self.config.tfr_freq_bands.items():
        #         print(f"{band_name} | AUC_above: {metrics[f'{band_name}_AUC_above']:.3f} | Max Accuracy: {metrics[f'{band_name}_max_acc']:.2f}") 

        # converting from dict to dataframe:
        metrics_df = pd.DataFrame([metrics])
        file_name = build_group_file(self.config.results_path, f"group_eval_metrics.csv", create_dir=True)
        metrics_df.to_csv(file_name, index=False)

        # fetching per-subject results
        all_epo_dfs = []
        for subject_id in self.config.subjects:
            file_name = build_subject_file(self.config.results_path, int(subject_id), f"_per_epoch_results.csv", create_dir=True)
            epo_res_df = pd.read_csv(file_name) # concatenation of the following (prediction and target as many as there was epochs):
            epo_res_df['subject'] = subject_id # Track which subject is which
            all_epo_dfs.append(epo_res_df)
            # pd.DataFrame({
            #     "prediction": y_pred,
            #     "target": y_corr,
            #     "time": t
            # })

            # self.plot_confusion_matrix(epo_res_df, subject_id, str_suffix="action_window",
            #                                         time_window=(self.config.stim_offset, self.config.t_end))
            # self.plot_confusion_matrix(epo_res_df, subject_id, str_suffix="baseline",
            #                                           time_window=(self.config.t_start, self.config.stim_onset))

        group_epo_df = pd.concat(all_epo_dfs, ignore_index=True)

        action_window = (self.config.stim_offset, self.config.t_end)

        # if "band" in group_epo_df.columns:
        #     # TFR
        #     unique_bands = group_epo_df["band"].unique()
        #     for band in unique_bands:                
        #         band_subset = group_epo_df[group_epo_df["band"] == band]
                
        #         self.plot_group_prediction_distribution(
        #             band_subset, 
        #             time_window=action_window, 
        #             str_suffix=f"_{band}"
        #         )
                
        #         self.plot_confusion_matrix(
        #             band_subset, 
        #             subject_id="GROUP", 
        #             str_suffix=f"_{band}", 
        #             time_window=action_window
        #         )
        # else:
        # TIME
        self.plot_group_prediction_distribution(group_epo_df, time_window=action_window)
        self.plot_confusion_matrix(group_epo_df, subject_id="GROUP", str_suffix="", time_window=action_window)

        return 
    
    def plot_confusion_matrix(self, epo_res_df, subject_id=None, str_suffix="", time_window=None):
        df = epo_res_df.copy()
        
        if time_window is not None:
            df = df[(df['time'] >= time_window[0]) & (df['time'] <= time_window[1])]

        y_true = df['target']
        y_pred = df['prediction']
        
        labels = ["up", "down", "right", "left"]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
        
        # Normalize by row (true class) to show percentages
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm_perc, annot=True, fmt='.2f', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels, ax=ax)
        
        ax.set_title(f"Confusion Matrix - Subject {subject_id}\n(Window: {time_window if time_window else 'Full'})")
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        save_path = self._save_figure(fig, f"confusion_matrix_{str_suffix}", subject=subject_id)
        return cm

    def plot_group_prediction_distribution(self, group_epo_df, str_suffix="", time_window=None):
        if time_window is not None:
            df = group_epo_df[(group_epo_df['time'] >= time_window[0]) & (group_epo_df['time'] <= time_window[1])]
        labels = ["up", "down", "right", "left"]
        
        group_counts = df.groupby(['target', 'prediction']).size().reset_index(name='counts')
        group_counts['percentage'] = group_counts.groupby('target')['counts'].transform(lambda x: x / x.sum() * 100)
        group_counts['True Condition'] = group_counts['target'].map(lambda x: labels[int(x)])
        group_counts['Predicted Class'] = group_counts['prediction'].map(lambda x: labels[int(x)])

        fig, ax = plt.subplots(figsize=(12, 7))
        sns.barplot(
            data=group_counts,
            x='True Condition',
            y='percentage',
            hue='Predicted Class',
            hue_order=labels,
            palette="viridis",
            alpha=0.8,
            ax=ax
        )

        for i, bar in enumerate(ax.patches):
            # Seaborn draws all 'Up' predictions, then all 'Down' predictions, etc.
            # Predicted Class index is i // 4, True Condition index is i % 4
            pred_idx = i // 4 
            true_idx = i % 4
            
            if pred_idx == true_idx:
                bar.set_edgecolor('black')
                bar.set_linewidth(3)
                bar.set_hatch('///')
                bar.set_alpha(1.0)

        ax.axhline(25, ls='--', color='gray', alpha=0.5, label='Chance (25%)')
        ax.set_title("Group Prediction Profile (All Subjects Aggregated)", fontsize=14, fontweight='bold')
        ax.set_ylabel("Percentage of Total Time Points (%)")
        ax.set_ylim(0, 100) # Full scale
        plt.legend(title="Model Predicted as...", loc='upper right')
        plt.tight_layout()

        self._save_figure(fig, f"group_prediction_profile_highlighted_{str_suffix}", group_str="AVERAGE")