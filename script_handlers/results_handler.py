from script_handlers.config_handler import Configuration
import matplotlib
matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import seaborn as sns
from pathlib import Path
import numpy as np
from lib.utils import ensure_dir
import mne
from script_handlers.path_manager import build_subject_file, build_group_file
from mne.decoding import get_coef
from scipy.ndimage import gaussian_filter
from mne.stats import spatio_temporal_cluster_1samp_test
from scipy.spatial.distance import cosine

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

    def _compute_AUC_above_and_below(self, results_df):
        mean_trace = results_df.groupby("time")["score"].mean()
        chance_threshold = 1.0 / self.config.class_per_condition[self.config.test_condition]

        above_chance = (mean_trace.values - chance_threshold).clip(min=0)
        auc_above = np.trapezoid(above_chance, mean_trace.index.values)
        below_chance = (chance_threshold - mean_trace.values).clip(min=0)
        auc_below = np.trapezoid(below_chance, mean_trace.index.values)

        return auc_above, auc_below
    
    def compute_metrics(self, results_df, run_idx):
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

    def get_sensor_contrib(self, fitted_time_decoder, epochs, subject, force_recompute=False):
        
        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing sensor contribution patterns for Subject {subject}...")
                return self._load_sensor_contrib_MNE(subject)
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing sensor contribution patterns found for Subject {subject}. Computing new ones...")

        # https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html
        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        # may have 128*2 rows because of Hilbert transform (real:imaginary)
        patterns = get_coef(fitted_time_decoder, "patterns_", inverse_transform=True)

        if patterns.shape[0] > 128:
            if self.config.DBG: print("Recovering envelop from real+imaginary data")
            real_part = patterns[:128, :]
            imag_part = patterns[128:, :]
            patterns = np.sqrt(real_part**2 + imag_part**2) # still in sensor space

        if multi_class: patterns = np.mean(patterns, axis=1)

        evoked_time_gen = mne.EvokedArray(patterns, epochs.info, tmin=epochs.times[0])
        joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))

        # plotting the patterns
        evoked_figure = evoked_time_gen.plot_joint(
            times=np.arange(0.5, 2.00, 0.200),
            title=self._full_title(f"Sensor Patterns ({self._subject_label(subject)})"),
            show=False,
            **joint_kwargs
        )
        self._save_figure(evoked_figure, "sensor_contrib_patterns", subject=subject, dpi=200)
        self._save_auxiliary_data(patterns, "sensor_contrib_MNE_patterns", subject=subject)

        return patterns

    def _load_sensor_contrib_MNE(self, subject):
        path = build_subject_file(self.config.results_path, subject, "sensor_contrib_MNE_patterns.npy")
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

    def average_sensor_contrib(self, patterns_list, epochs_info, epoch_start_time):
        # patterns_list is a list of arrays with shape (n_sensors, n_times) for each subject
        # we want to average across subjects to get a single array of shape (n_sensors, n_times)
        stacked_patterns = np.stack(patterns_list, axis=0) # shape: (n_subjects, n_sensors, n_times)
        avg_patterns = np.mean(stacked_patterns, axis=0) # shape: (n_sensors, n_times)

        # and then we can plot the average patterns
        evoked_avg = mne.EvokedArray(avg_patterns, epochs_info, tmin=epoch_start_time)
        joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
        avg_fig = evoked_avg.plot_joint(
            times=np.arange(0.4, 1.00, 0.100),
            title=self._full_title("Sensor Patterns (Group Average)"),
            show=False,
            **joint_kwargs
        )
        self._save_figure(avg_fig, "sensor_contrib_patterns", group_str="AVERAGE", dpi=200)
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
    
    def get_rotation_angle_matrix(self, patterns, times, subject):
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
        ax.set_title(self._full_title(f"Rotation Angle Matrix ({self._subject_label(subject)})"), fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Rotation angle (degrees)")
        plt.tight_layout()
        self._save_figure(fig, "rotation_angles", subject=subject, dpi=200)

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

    def plot_TGM(self, subject, time_gen_avg_scores, epochs: mne.Epochs = None, group_str=None):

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
        

        ax.set_xlabel("Testing time (s)")
        ax.set_ylabel("Training time (s)")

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
            times=np.arange(0.5, 2.0, 0.100),
            ch_type="eeg",
            ncols=8,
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
