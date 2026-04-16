from sklearn.calibration import LabelEncoder
# matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path
import numpy as np
import mne
from mne.decoding import get_coef
from scipy.ndimage import gaussian_filter
from mne.stats import spatio_temporal_cluster_1samp_test
from scipy.spatial.distance import cosine
from mne.decoding import SlidingEstimator
import pandas as pd
import scipy.stats
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mne.viz import plot_compare_evokeds

from handlers.config import Configuration
from handlers.path import build_subject_file, build_group_file
from handlers.figures import FigureHandler

class ResultsHandler:
    def __init__(self, config: Configuration):
        self.config = config
        self.fig_handler = FigureHandler(config)
        sns.set_theme(style="ticks")

    def plot_decoding_results(self, subj_df : pd.DataFrame, sig_clusters=None):
        self.fig_handler.plot_decoding_scores(subj_df, sig_clusters=sig_clusters)

    def plot_generalization_results(self, df : pd.DataFrame, p_values=None):
        self.fig_handler.plot_generalization_scores(df, p_values=p_values)

    def get_generalization_p_values(self, group_df : pd.DataFrame):        
        # Reconstruct a 3D array (n_subjects, n_train_times, n_test_times) for stats
        scores_3d = []
        for subj in group_df['subject'].unique():
            subj_df = group_df[group_df['subject'] == subj]
            subj_pivot = subj_df.pivot(index="train_time", columns="test_time", values="score")
            scores_3d.append(subj_pivot.values)
            
        scores_3d = np.array(scores_3d)

        chance = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]

        p_values = self.stats(scores_3d - chance)

        return p_values

    def get_decoding_time_significant_mask(self, group_df : pd.DataFrame, significance_level=0.05):
        score_matrix = group_df.pivot(index="subject", columns="time", values="score").values
        times = group_df["time"].unique()
        times.sort()
        
        chance_level = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        
        X = score_matrix - chance_level
        
        cluster_forming_p_threshold = 0.05 # TODO: change that?
        degrees_of_freedom = X.shape[0] - 1
        t_thresh = scipy.stats.t.ppf(1 - cluster_forming_p_threshold, df=degrees_of_freedom)
        t_obs, clusters, cluster_p_values, H0 = mne.stats.permutation_cluster_1samp_test(
            X, 
            n_permutations=1000,
            threshold=t_thresh,
            tail=1, # greater than chance only
            n_jobs=-1,
            verbose=self.config.DBG
        )
        
        sig_clusters = []
        if clusters is not None:
            # 'clusters' is a list of tuples containing arrays of indices
            for c, p_val in zip(clusters, cluster_p_values):
                if p_val < significance_level:
                    idx = c[0] # Get the time indices for this cluster
                    sig_clusters.append({
                        'start': times[idx[0]],
                        'end': times[idx[-1]],
                        'p_val': p_val
                    })
                    
        return times, sig_clusters
    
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

    def vizualize_clusters(self, cluster_stats, epochs):
        F_obs, clusters, p_values, _ = cluster_stats

        print(f"Found {len(clusters)} clusters.")
        print(f"P values: {p_values}")


        # We subselect clusters that we consider significant at an arbitrarily
        # picked alpha level: "p_accept".
        # NOTE: remember the caveats with respect to "significant" clusters that
        # we mentioned in the introduction of this tutorial!
        p_accept = 0.002
        good_cluster_inds = np.where(p_values < p_accept)[0]

        print(f"Found {len(good_cluster_inds)} significant clusters (p_accept={p_accept}).")

        print(f"First significant cluster: {clusters[good_cluster_inds[0]]}")

        # configure variables for visualization
        colors = {"pronounced/up": "crimson", "pronounced/down": "steelblue"}
        linestyles = None # {"pronounced/up": "-", "pronounced/down": "--"}

        # organize data for plotting
        evokeds = {cond: epochs[cond].average() for cond in epochs.event_id}

        # loop over clusters
        for i_clu, clu_idx in enumerate(good_cluster_inds):
            # unpack cluster information, get unique indices
            time_inds, space_inds = np.where(clusters[clu_idx])
            ch_inds = np.unique(space_inds)
            time_inds = np.unique(time_inds)

            # get topography for F stat
            f_map = F_obs[time_inds, ...].mean(axis=0)

            # get signals at the sensors contributing to the cluster
            sig_times = epochs.times[time_inds]

            # create spatial mask
            mask = np.zeros((f_map.shape[0], 1), dtype=bool)
            mask[ch_inds, :] = True

            # initialize figure
            fig, ax_topo = plt.subplots(1, 1, figsize=(10, 3), layout="constrained")

            # plot average test statistic and mark significant sensors
            f_evoked = mne.EvokedArray(f_map[:, np.newaxis], epochs.info, tmin=0)
            f_evoked.plot_topomap(
                times=0,
                mask=mask,
                axes=ax_topo,
                cmap="Reds",
                vlim=(np.min, np.max),
                show=False,
                colorbar=False,
                mask_params=dict(markersize=10),
            )
            image = ax_topo.images[0]

            # remove the title that would otherwise say "0.000 s"
            ax_topo.set_title("")

            # create additional axes (for ERF and colorbar)
            divider = make_axes_locatable(ax_topo)

            # add axes for colorbar
            ax_colorbar = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(image, cax=ax_colorbar)
            ax_topo.set_xlabel(
                "Averaged T-map ({:0.3f} - {:0.3f} s)".format(*sig_times[[0, -1]])
            )

            # add new axis for time courses and plot time courses
            ax_signals = divider.append_axes("right", size="300%", pad=1.2)
            title = f"Cluster #{i_clu + 1}, {len(ch_inds)} sensor"
            if len(ch_inds) > 1:
                title += "s (mean)"
            plot_compare_evokeds(
                evokeds,
                title=title,
                picks=ch_inds,
                axes=ax_signals,
                colors=colors,
                linestyles=linestyles,
                show=False,
                split_legend=True,
                truncate_yaxis="auto",
            )

            # plot temporal cluster extent
            ymin, ymax = ax_signals.get_ylim()
            ax_signals.fill_betweenx(
                (ymin, ymax), sig_times[0], sig_times[-1], color="orange", alpha=0.3
            )

        if len(good_cluster_inds) > 0:
            self.fig_handler.save_figure(fig, f"cluster_Tmap", group_str="GROUP")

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
        chance_threshold = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]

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
        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True

        if self.config.classifier_type.lower() in ["cnn", "mlp"]: # TODO !! Adapt to 4D, single epochs data!!
            # # Non-linera model used, computing patterns using Shapley Values based on
            # # https://braindecode.org/1.3/auto_examples/advanced_training/plot_temporal_generalization.html
            patterns = []
        else:
            # may have 128*2 rows because of Hilbert transform (real:imaginary)
            # handle vectorizer correcly
            patterns = get_coef(fitted_time_decoder, "patterns_", inverse_transform=True)
        
        print(f"Final patterns shape: {patterns.shape}")
        # TIME data: pattern shape (n_conditions, n_channels, n_times)
        # TIME data with 2 conditions: (n_channels, n_times)
        # TFR data: pattern shape (n_freqs, n_channels, n_conditions, n_times)
        # TFR data with 2 conditions: pattern shape (n_channels, n_freqs, n_times)
        is_tfr = len(patterns.shape) == 4
        if is_tfr and patterns.shape[2] == len(np.unique(epochs.events[:, -1])):
            patterns = np.transpose(patterns, (2, 1, 0, 3))

        if (len(patterns.shape) == 3) and patterns.shape[0] != len(np.unique(epochs.events[:, -1])):
            # Transpose for TFR data with 2 conditions (n_freqs != uniques events)
            # expecting (n_channels, n_freqs, n_times), should already be fine
            is_tfr = True
        
        print(f"Transposed patterns shape: {patterns.shape}")

        n_expected_chans = epochs.info['nchan']
        current_chans = patterns.shape[1] if len(patterns.shape) > 2 else patterns.shape[0]
        if current_chans == 2 * n_expected_chans:
            print("Recovering envelop from real+imaginary data")
            real_part = patterns[:, :n_expected_chans, ...] if len(patterns.shape) > 2 else patterns[:n_expected_chans, ...]
            imag_part = patterns[:, n_expected_chans:, ...] if len(patterns.shape) > 2 else patterns[n_expected_chans:, ...]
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
                        title=self.fig_handler.make_full_title(title_str), show=False
                    )
                else:
                    mne_obj = mne.EvokedArray(condition_data, epochs.info, tmin=epochs.times[0])
                    joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s", size=4.0))
                    evoked_figure = mne_obj.plot_joint(
                        times=np.arange(0, epochs.times[-1], 0.200),
                        title=self.fig_handler.make_full_title(title_str), show=False, **joint_kwargs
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
                self.fig_handler.save_figure(evoked_figure, figure_stem, subject=subject, dpi=200)
                self._save_auxiliary_data(patterns, patterns_stem, subject=subject)
        
            patterns = np.mean(patterns, axis=0)
        else:
            joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s", size=4.0))

        title_str = f"Sensor Patterns ({self._subject_label(subject)})"

        if is_tfr:
            frequencies = np.asarray([(freqs[1] + freqs[0])/2 for key, freqs in self.config.tfr_freq_bands.items()])
            mne_obj_avg = mne.time_frequency.AverageTFRArray(
                info=epochs.info, data=patterns, times=epochs.times,
                freqs=frequencies, nave=self.config.num_class_per_test_cond[self.config.test_condition], comment="Average"
            )
            evoked_figure = mne_obj_avg.plot_joint(
                timefreqs=((0.16, frequencies[0]), (0.6, frequencies[1]), (1.2, frequencies[2])),
                title=self.fig_handler.make_full_title(title_str), show=False)
        else:
            mne_obj_avg = mne.EvokedArray(patterns, epochs.info, tmin=epochs.times[0])
            evoked_figure = mne_obj_avg.plot_joint(
                times=np.arange(0, epochs.times[-1], 0.200),
                title=self.fig_handler.make_full_title(title_str), show=False, **joint_kwargs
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
        self.fig_handler.save_figure(evoked_figure, figure_stem, subject=subject, dpi=200)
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
        ax.set_title(self.fig_handler.make_full_title("Rotation Angle Matrix (Group Average)"), fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Rotation angle (degrees)")
        plt.tight_layout()
        self.fig_handler.save_figure(fig, "rotation_angles", group_str="AVERAGE", dpi=200)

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
                freqs=frequencies, nave=self.config.num_class_per_test_cond[self.config.test_condition], comment="Average"
            )
            evoked_figure = mne_obj_avg.plot_joint(
                timefreqs=((0.16, frequencies[0]), (0.6, frequencies[1]), (1.2, frequencies[2])),
                title=self.fig_handler.make_full_title(title_str), show=False)
        else:
            mne_obj_avg = mne.EvokedArray(avg_patterns, epochs_info, tmin=epoch_times[0])
            joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
            evoked_figure = mne_obj_avg.plot_joint(
                times=np.arange(epoch_times[0], epoch_times[-1], 0.200),
                title=self.fig_handler.make_full_title(title_str), show=False, **joint_kwargs
            )
        # evoked_avg = mne.EvokedArray(avg_patterns, epochs_info, tmin=epoch_start_time)
        # joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))
        # avg_fig = evoked_avg.plot_joint(
        #     times=np.arange(0.4, 1.00, 0.100),
        #     title=self.fig_handler.make_full_title("Sensor Patterns (Group Average)"),
        #     show=False,
        #     **joint_kwargs
        # )
        self.fig_handler.save_figure(evoked_figure, "sensor_contrib_patterns", group_str="AVERAGE", dpi=200)
        self._save_auxiliary_data(avg_patterns, "sensor_contrib_MNE_patterns", group_str="AVERAGE")
   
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
        ax.set_title(self.fig_handler.make_full_title(title_stem), fontweight="bold")
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Rotation angle (degrees)")
        plt.tight_layout()
        fig_stem = f"rotation_angles" if band_name is None else f"rotation_angles_{band_name}"
        self.fig_handler.save_figure(fig, fig_stem, subject=subject, dpi=200)

        return angle_matrix

    def save_sensor_contrib_fig(self, scores, epochs, subject):
        evoked_scores = mne.EvokedArray(
            np.transpose(scores),
            epochs.info,
            tmin=epochs.times[0]
        )

        chance_threshold = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        print(f"Min: {np.min(scores)}, Max: {np.max(scores)}")
        vmin, vcenter, vmax = np.min(scores), chance_threshold, np.max(scores)
        if vmin >= vcenter: vmin = vcenter - 0.01
        # norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        fig = evoked_scores.plot_topomap(
            times=np.arange(0.0, 2.0, 0.100),
            ch_type="eeg",
            ncols=10,
            nrows="auto",
            scalings=dict(eeg=1),
            colorbar=True,
            show=False,
            cmap="RdBu_r",
            # vlim=(0.5, np.max(scores)),
            units="AUC",
            cnorm=norm,
            image_interp='nearest',
            size=2,
            res=128,
            contours=0
        )

        # manually adjusting colorbar limits to remove gaps
        cbar = fig.get_axes()[-1]
        cbar.set_ylim(vmin, vmax)
        cbar.set_yticks(np.linspace(vmin, vmax, 7))
        cbar.set_yticklabels([f"{tick:.2f}" for tick in np.linspace(vmin, vmax, 7)])

        fig.suptitle(
            self.fig_handler.make_full_title(f"Sensor Contribution Topomaps ({self._subject_label(subject)})"),
            y=1.02,
            fontsize=11,
            fontweight="bold",
        )

        self.fig_handler.save_figure(fig, "sensors_contribution_to_decoding_norm", subject=subject, dpi=200, facecolor="white", transparent=False)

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