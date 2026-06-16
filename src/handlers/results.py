from sklearn.calibration import LabelEncoder
# matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import seaborn as sns
from mne.channels import find_ch_adjacency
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

    def plot_scores_over_time(self, subj_df : pd.DataFrame, curve_labels="Decoding AUC", metric_name="Decoding AUC", sig_clusters=None, freq_label=None, chance_level=None):
        if chance_level is None:
            chance_level = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        self.fig_handler.plot_scores(subj_df, curve_labels=curve_labels, metric_name=metric_name, chance_level=chance_level, sig_clusters=sig_clusters, freq_label=freq_label)

    def plot_generalization_results(self, df : pd.DataFrame, p_values=None, freq_label=None, chance_level=None):
        if chance_level is None:
            chance_level = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        self.fig_handler.plot_generalization_scores(df, p_values=p_values, freq_label=freq_label, chance_level=chance_level)

    def plot_MNE_patterns(self, patterns, epochs, subject, clusters_and_pvals=None, no_shape_standarization=False):
        # Patterns should be averaged over participants if clusters_and_pvals is not None
        #     Patterns shape can be:
        #         - (n_channels, n_times) for TIME, 2-class
        #         - (n_conditions, n_channels, n_times) for TIME, multi-class
        #         - (n_channels, n_freqs, n_times) for TFR, 2-class
        #         - (n_conditions, n_channels, n_freqs, n_times) for TFR, multi-class
        
        # Standardize the shape to always iterate over a conditions dimension
        if self.config.num_class_per_test_cond[self.config.test_condition] == 2 or no_shape_standarization:
            patterns_iter = patterns[np.newaxis, ...]
            condition_names = [self.config.test_condition]
        else:
            patterns_iter = patterns
            le = LabelEncoder()
            events_ = le.fit_transform(epochs.events[:, -1])
            inv_event_id = {v: k for k, v in epochs.event_id.items()}
            condition_names = [inv_event_id[code] for code in le.classes_]

        tmax = epochs.times[-1]
        if tmax > 0:
            plot_times = np.arange(epochs.times[0], tmax, 0.100)
        else:
            plot_times = "auto"

        joint_kwargs = dict(
            ts_args=dict(time_unit="s"), 
            topomap_args=dict(nrows=2, time_unit="s", size=4.0)
        )

        for idx, condition_data in enumerate(patterns_iter):
            cond_name = condition_names[idx]
            cond_name = cond_name.split('/')[-1] if '/' in cond_name else cond_name

            if self.config.test_type == "TFR_SEP" and condition_data.ndim == 3:
                print(f"Condition data shape for {condition_data.shape}")
                # condition_data = np.mean(condition_data, axis=1)
                for idx, (key, val) in enumerate(self.config.tfr_freq_bands.items()):
                    curr_data = condition_data[:, idx, :]
                    cur_name = f"{cond_name}_{key}"

                    evoked_data = curr_data
                    mask = None
                    mask_params = None

                    with mne.use_log_level('WARNING'):
                        mne_obj = mne.EvokedArray(evoked_data, epochs.info, tmin=epochs.times[0])

                    self.fig_handler.plot_MNE_patterns(mne_obj, plot_times, joint_kwargs, mask, mask_params, subject, cond_name=cur_name, clusters=clusters_and_pvals)
            else:
                evoked_data = condition_data
                mask = None
                mask_params = None

                with mne.use_log_level('WARNING'):
                    mne_obj = mne.EvokedArray(evoked_data, epochs.info, tmin=epochs.times[0])

                self.fig_handler.plot_MNE_patterns(mne_obj, plot_times, joint_kwargs, mask, mask_params, subject, cond_name=cond_name, clusters=clusters_and_pvals)

    def plot_pattern_hist(self, patterns, epochs, subject=None, bins=50):
            import numpy as np
            from sklearn.preprocessing import LabelEncoder

            # Standardize the shape to always iterate over a conditions dimension
            if self.config.num_class_per_test_cond[self.config.test_condition] == 2:
                patterns_iter = patterns[np.newaxis, ...]
                condition_names = [self.config.test_condition]
            else:
                patterns_iter = patterns
                le = LabelEncoder()
                events_ = le.fit_transform(epochs.events[:, -1])
                inv_event_id = {v: k for k, v in epochs.event_id.items()}
                condition_names = [inv_event_id[code] for code in le.classes_]

            # print(patterns_iter.shape) # condition, sensor, time

            time_baseline_start_idx = np.searchsorted(epochs.times, self.config.baseline[0])
            time_baseline_end_idx = np.searchsorted(epochs.times, self.config.baseline[1])
            time_stim_onset_idx = np.searchsorted(epochs.times, self.config.stim_onset)
            baseline_patterns = patterns_iter[:, :, time_baseline_start_idx:time_baseline_end_idx]
            sensor_patterns = patterns_iter[:, :, time_stim_onset_idx::]

            # self.fig_handler.plot_mne_hist(patterns_iter, condition_names, bins=bins, subject=subject)
            self.fig_handler.plot_mne_hist(baseline_patterns, condition_names, bins=bins, subject=subject, is_baseline=True)
            self.fig_handler.plot_mne_hist(sensor_patterns, condition_names, bins=bins, subject=subject, is_baseline=False)

    def plot_similarity_matrix(self, cosine_matrix, times, subject, name="cosine_similarity", p_values=None, chance_level=90.0):
        self.fig_handler.plot_similarity_matrix(cosine_matrix, times, subject, name=name, p_values=p_values, chance_level=chance_level)


    def _p_values_for_3D_array(self, X, chance_level):
        p_values = self.stats(X - chance_level)
        return p_values

    def get_pattern_significant_clusters(self, all_patterns, epochs):
        #     Patterns shape can be:
        #         - n_subject * (n_channels, n_times) for TIME, 2-class
        #         - n_subject * (n_conditions, n_channels, n_times) for TIME, multi-class
        #         - n_subject * (n_channels, n_freqs, n_times) for TFR, 2-class
        #         - n_subject * (n_conditions, n_channels, n_freqs, n_times) for TFR, multi-class

        if self.config.num_class_per_test_cond[self.config.test_condition] == 2:
            patterns_iter = all_patterns[np.newaxis, ...]
            condition_names = [self.config.test_condition]
        else:
            patterns_iter = np.swapaxes(all_patterns, 0, 1) # making it (n_conditions, n_subjects, n_channels, (n_freqs,) n_times)
            le = LabelEncoder()
            events_ = le.fit_transform(epochs.events[:, -1])
            inv_event_id = {v: k for k, v in epochs.event_id.items()}
            condition_names = [inv_event_id[code] for code in le.classes_]

        clusters_and_pvals = []
        for idx, condition_data in enumerate(patterns_iter):
            cond_name = condition_names[idx]

            if condition_data.ndim == 4: # TFR (n_subjects, n_channels, n_freqs, n_times)
                # TODO: work for each freq band, ideally on the same plot
                if self.config.DBG: print(f"Averaging across frequencies for plot: {cond_name}")
                # sanity check:
                if condition_data.shape[2] != len(self.config.tfr_freq_bands):
                    raise ValueError("Mismatch between TFR frequencies and data shape")

                condition_data = np.mean(condition_data, axis=2)

            # X shape expected: (n_subjects, n_times, n_channels)
            X = np.swapaxes(condition_data, 2, 1)

            # sanity check
            # print("X shape:", X.shape)

            # defining sensor's adjacency
            sensor_adjacency, ch_names = find_ch_adjacency(info=epochs.info, ch_type="eeg")
            adjacency = mne.stats.combine_adjacency(
                # sensor_adjacency, X.shape[2]
                X.shape[1], sensor_adjacency
                )

            cluster_forming_p_threshold = 0.0001
            degrees_of_freedom = X.shape[0] - 1
            t_thresh = scipy.stats.t.ppf(1 - cluster_forming_p_threshold / 2, df=degrees_of_freedom)
            # t_thresh = 8

            T_obs, clusters, cluster_p_values, H0 = mne.stats.spatio_temporal_cluster_1samp_test(
                X,
                n_permutations=10000,
                tail=0,
                #tail=1,
                threshold=t_thresh,
                adjacency=adjacency,
                max_step=1,
                out_type="mask",
                verbose=True,
                n_jobs=10
                )
            clusters_and_pvals.append((T_obs, clusters, cluster_p_values))
        
        return clusters_and_pvals
        

    def get_generalization_p_values(self, group_df : pd.DataFrame, chance_level: float = None):
        if chance_level is None:
            chance_level =  1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        # Reconstruct a 3D array (n_subjects, n_train_times, n_test_times) for stats
        scores_3d = []
        for subj in group_df['subject'].unique():
            subj_df = group_df[group_df['subject'] == subj]
            subj_pivot = subj_df.pivot(index="train_time", columns="test_time", values="score")
            scores_3d.append(subj_pivot.values)
            
        scores_3d = np.array(scores_3d)
        return self._p_values_for_3D_array(scores_3d, chance_level)

    def get_decoding_time_significant_mask(self, group_df : pd.DataFrame, significance_level=0.05, chance_level=None):
        score_matrix = group_df.pivot(index="subject", columns="time", values="score").values
        times = group_df["time"].unique()
        times.sort()

        # cue_onset_time = self.config.stim_onset
        # score_matrix = score_matrix[:, times >= cue_onset_time]
        # times = times[times >= cue_onset_time]

        if chance_level is None:
            chance_level = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]
        
        X = score_matrix - chance_level
        
        cluster_forming_p_threshold = 0.05 # TODO: change that?
        degrees_of_freedom = X.shape[0] - 1
        t_thresh = scipy.stats.t.ppf(1 - cluster_forming_p_threshold, df=degrees_of_freedom)
        threshold_tfce = dict(start=0, step=0.1)
        t_obs, clusters, cluster_p_values, H0 = mne.stats.permutation_cluster_1samp_test(
            X, 
            n_permutations=10000,
            threshold=t_thresh,
            tail=1, # greater than chance only
            n_jobs=-1,
            verbose=self.config.DBG
        )

        # significant_points = cluster_p_values.reshape(t_obs.shape).T < 0.05
        # print("empty")
        # print("ff" + str(significant_points.sum()) + " points selected by TFCE ...")
        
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
        
        # print(sig_clusters)
                    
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
            import os
            if os.path.exists(pattern_path):
                return np.load(pattern_path)
            else:
                raise FileNotFoundError(f"File not found at: {pattern_path}")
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
        
        if "TFR" in self.config.test_type:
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

    def get_MNE_patterns(self, fitted_time_decoder : SlidingEstimator, epochs, subject, force_recompute=False):
        # https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html
        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing sensor contribution patterns for Subject {subject}...")
                return self._load_auxiliary_data(f"MNE_patterns", subject=subject)
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing sensor contribution patterns found for Subject {subject}. Computing new ones...")
        
        
        if self.config.test_type == "TFR_SEP":
            # given estimator is actually a list of estimators
            patterns = []
            # for key, freqs in self.config.tfr_freq_bands.items()])
            for idx, (key, val) in enumerate(self.config.tfr_freq_bands.items()):
                patterns.append(get_coef(fitted_time_decoder[idx], "patterns_", inverse_transform=True))
                # self._save_auxiliary_data(patterns, f"MNE_patterns_{key}", subject=subject)
            patterns = np.stack(patterns, axis=1)
            self._save_auxiliary_data(patterns, f"MNE_patterns", subject=subject)

        # may have 128*2 rows because of Hilbert transform (real:imaginary)
        # handle vectorizer correcly
        else:
            patterns = get_coef(fitted_time_decoder, "patterns_", inverse_transform=True)

        # n_conditions = len(np.unique(epochs.events[:, -1]))
        
        # if self.config.DBG: print(f"Obtained patterns shape: {patterns.shape}")
        # # TIME data: pattern shape (n_conditions, n_channels, n_times)
        # # TIME data with 2 conditions: (n_channels, n_times)
        # # TFR data: pattern shape (n_freqs, n_channels, n_conditions, n_times)
        # # TFR data with 2 conditions: pattern shape (n_channels, n_freqs, n_times)
        # if (self.config.test_type == "TFR") and patterns.shape[2] == n_conditions:
        #     patterns = np.transpose(patterns, (2, 1, 0, 3))
        #     if self.config.DBG: print(f"Transposed TFR patterns shape: {patterns.shape}")
        # # TODO: Handle TFR_SEP case

        # n_expected_chans = epochs.info['nchan']
        # current_chans = patterns.shape[1] if len(patterns.shape) > 2 else patterns.shape[0]
        # if current_chans == 2 * n_expected_chans:
        #     if self.config.DBG: print("Recovering envelop from real+imaginary data")
        #     real_part = patterns[:, :n_expected_chans, ...] if len(patterns.shape) > 2 else patterns[:n_expected_chans, ...]
        #     imag_part = patterns[:, n_expected_chans:, ...] if len(patterns.shape) > 2 else patterns[n_expected_chans:, ...]
        #     patterns_magnitude  = np.sqrt(real_part**2 + imag_part**2)
        #     pattern_phase = np.arctan2(imag_part, real_part)
        #     patterns = patterns_magnitude
        
        # if self.config.DBG: print(f"Final patterns shape: {patterns.shape}")

            self._save_auxiliary_data(patterns, f"MNE_patterns", subject=subject)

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
   

    def focus_on_decision_subspace(self,
        subject_patterns: np.ndarray,
        times: np.ndarray,
        alpha: float = 0.05, # Desbordes 2026
        correction: str | None = 'fdr', # Desbordes 2026
        return_indices: bool = False,
    ):
        # https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py#L7
        from scipy.stats import ttest_rel
        from statsmodels.stats.multitest import fdrcorrection
        """
        Standalone helper to select sensors ("decision subspace") and return patterns restricted
        to those sensors. Average patterns per subject are compared before and after the baseline
        with paired t-test across subjects. Only sensors with significant difference are kept.

        Parameters
        ----------
        subject_patterns : np.ndarray
            3D array of shape (n_subjects, n_times, n_sensors).
        alpha : float
            Significance threshold.
        correction : {None, "fdr", "bonferroni"}
            Multiple-comparison correction across sensors.
        return_indices : bool
            If True, also return selected sensor indices (and corrected p-values).

        Returns
        -------
        focused_patterns : np.ndarray
            Array of shape (n_subjects, n_times, n_selected_sensors).
        (optional) selected_idx : np.ndarray
            1D int array of selected sensor indices.
        (optional) pvals_corr : np.ndarray
            1D float array of p-values (corrected if correction is not None).
        """
        x = np.asarray(subject_patterns)
        if x.ndim != 3:
            raise ValueError(f"`subject_patterns` must be 3D (subjects, times, sensors), got shape {x.shape}.")
        
        # input shape is actually (n_subjects, n_sensors, n_times), transposing it:
        x = x.transpose(0, 2, 1)

        time_baseline_start_idx = np.searchsorted(times, self.config.baseline[0])
        time_baseline_end_idx = np.searchsorted(times, self.config.baseline[1])
        time_stim_onset_idx = np.searchsorted(times, self.config.stim_onset)

        n_subjects, n_times, n_sensors = x.shape
        if n_subjects < 2:
            raise ValueError("Paired t-test across subjects requires at least 2 subjects.")
        # if not isinstance(t_baseline, (int, np.integer)):
        #     raise TypeError(f"`t_baseline` must be an int, got {type(t_baseline).__name__}.")
        # if not (1 <= t_baseline < n_times):
        #     raise ValueError(f"`t_baseline` must satisfy 1 <= t_baseline < n_times. Got {t_baseline}, n_times={n_times}.")

        # --- Selection rule (as given) ---
        baseline_avg = x[:, time_baseline_start_idx:time_baseline_end_idx, :].mean(axis=1)  # (subjects, sensors)
        sensor_avgs = x[:, time_stim_onset_idx::, :].mean(axis=1)  # (subjects, sensors)

        # Paired t-test across subjects
        t_vals, pvals = ttest_rel(sensor_avgs, baseline_avg, axis=0, nan_policy="omit")
        # Replace NaNs with non-significant p=1.0
        pvals = np.where(np.isfinite(pvals), pvals, 1.0)

        # --- Multiple comparisons ---
        if correction is None:
            pvals_corr = pvals
            passed = pvals_corr <= alpha

        elif correction.lower() == "bonferroni":
            pvals_corr = pvals  # keep raw p-values; threshold changes
            passed = pvals <= (alpha / n_sensors)

        elif correction.lower() == "fdr":
            passed, pvals_corr = fdrcorrection(pvals, alpha=alpha)

        else:
            raise ValueError("`correction` must be one of: None, 'fdr', 'bonferroni'.")

        selected_idx = np.where(passed)[0]

        if selected_idx.size == 0:
            # warn and return empty array with correct shape
            print("No sensors selected (empty decision subspace). "
                "Try alpha=0.1, correction=None, or verify patterns differ from baseline.")
            focused = x[..., :0]
            return (focused, selected_idx, pvals_corr) if return_indices else focused

        focused = x[..., selected_idx]

        print(f"\nInput shape: {x.shape}, Focused shape: {focused.shape}")
        focused = focused.transpose(0, 2, 1) # back to original shape for later functions
        return (focused, selected_idx, pvals_corr) if return_indices else focused

    def compute_feature_density(self, 
        subject_patterns: np.ndarray,
        times: np.ndarray,
        alpha: float = 0.01, # Desbordes 2026
        correction: str | None = 'fdr', # Desbordes 2026
        return_mask: bool = False,
        return_pvals: bool = False
    ):
        from scipy.stats import ttest_1samp, ttest_rel
        from statsmodels.stats.multitest import fdrcorrection
        # Credits: https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py L90
        """
        Compute feature density over time = proportion of significant sensors at each timepoint,

        Parameters
        ----------
        subject_patterns : np.ndarray
            3D array of shape (n_subjects, n_times, n_sensors).
        alpha : float
            Significance threshold.
        correction : {None, "fdr", "bonferroni"}
            Multiple-comparison correction across sensors at each timepoint.
        return_mask : bool
            If True, also return a boolean array (n_times, n_sensors) indicating significance.
        return_pvals : bool
            If True, also return p-values (corrected if correction == "fdr"; otherwise raw).

        Returns
        -------
        density : np.ndarray
            Shape (n_times,), fraction of significant sensors at each timepoint.
        (optional) sig_mask : np.ndarray
            Shape (n_times, n_sensors), boolean significance mask.
        (optional) p_values : np.ndarray
            Shape (n_times, n_sensors), p-values (raw or FDR-adjusted as noted above).
        """

        x = np.asarray(subject_patterns)
        if x.ndim != 3:
            raise ValueError(f"`subject_patterns` must be 3D (subjects, times, sensors), got shape {x.shape}.")
        
        # input shape is actually (n_subjects, n_sensors, n_times), transposing it:
        x = x.transpose(0, 2, 1)

        from scipy.ndimage import gaussian_filter1d
        x = gaussian_filter1d(x, sigma=2, axis=1) # smoothing on time axis like they do with the data in Desbordes et al.

        time_baseline_start_idx = np.searchsorted(times, self.config.baseline[0])
        time_baseline_end_idx = np.searchsorted(times, self.config.baseline[1])
        baseline_avg = x[:, time_baseline_start_idx:time_baseline_end_idx, :].mean(axis=1)

        n_subjects, n_times, n_sensors = x.shape
        if n_subjects < 2:
            raise ValueError("One-sample t-test across subjects requires at least 2 subjects.")

        # p-values per timepoint & sensor
        p_values = np.empty((n_times, n_sensors), dtype=float)
        sig_mask = np.zeros((n_times, n_sensors), dtype=bool)

        for t in range(n_times):
            _, pvals = ttest_rel(x[:, t, :], baseline_avg, axis=0, nan_policy="omit")
            pvals = np.where(np.isfinite(pvals), pvals, 1.0)

            if correction is None:
                passed = pvals <= alpha
                p_values[t] = pvals

            else:
                c = correction.lower()
                if c == "bonferroni":
                    passed = pvals <= (alpha / n_sensors)
                    p_values[t] = pvals  # keep raw pvals; threshold changes

                elif c == "fdr":
                    passed, pvals_adj = fdrcorrection(pvals, alpha=alpha)
                    p_values[t] = pvals_adj

                else:
                    raise ValueError("`correction` must be one of: None, 'fdr', 'bonferroni'.")

            sig_mask[t] = passed

        # 128 hardcoded as total number of sensors
        density = sig_mask.sum(axis=1) / 128  # proportion significant sensors per timepoint

        outputs = [density]
        if return_mask:
            outputs.append(sig_mask)
        if return_pvals:
            outputs.append(p_values)

        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def get_cosine_similarity_matrix(self, patterns):
        # Credits: https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py L168
        # """
        # Compute cosine distance between each pair of patterns,
        # Parameters:
        # - patterns: array of shape (n_sensors, n_times)
        # Returns:
        # - cosine_matrix: cosine similarities between each pair of patterns
        # """

        # Setting patterns shape to (n_times, n_sensors), since computed patterns are (n_sensors, n_times) initially
        patterns = patterns.T

        if patterns.ndim == 2:
            n_times, n_sensors = patterns.shape
        else:
            raise ValueError("patterns with more than 2 dimensions not supported yet.")

        cosine_matrix = np.zeros((n_times, n_times))
        for t1 in range(n_times):
            w1 = patterns[t1]
            for t2 in range(n_times):
                w2 = patterns[t2]           
                cos_dist = cosine(w1, w2)
                # angle = np.arccos(1 - cos_dist)
                cosine_matrix[t1, t2] = 1 - cos_dist # np.degrees(angle) # 

        return cosine_matrix
    
    def get_cosine_similarity_matrix_double_pattern(self, patternsA, patternsB):
        # Credits: https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py L168
        # """
        # Compute cosine distance between each pair of patterns,
        # Parameters:
        # - patterns: array of shape (n_sensors, n_times)
        # Returns:
        # - cosine_matrix: cosine similarities between each pair of patterns
        # """

        # Setting patterns shape to (n_times, n_sensors), since computed patterns are (n_sensors, n_times) initially
        patternsA = patternsA.T
        patternsB = patternsB.T

        if patternsA.ndim == 2 and patternsB.ndim == 2:
            n_times, n_sensors = patternsA.shape
        else:
            raise ValueError("patterns with more than 2 dimensions not supported yet.")

        cosine_matrix = np.zeros((n_times, n_times))
        for t1 in range(n_times):
            w1 = patternsA[t1]
            for t2 in range(n_times):
                w2 = patternsB[t2]           
                cos_dist = cosine(w1, w2)
                # angle = np.arccos(1 - cos_dist)
                cosine_matrix[t1, t2] = 1 - cos_dist # np.degrees(angle) # 

        return cosine_matrix
    
    def get_spearman_similarity_matrix(self, patterns):
        # Setting patterns shape to (n_times, n_sensors), since computed patterns are (n_sensors, n_times) initially
        patterns = patterns.T

        if patterns.ndim != 2:
            raise ValueError("patterns with more than 2 dimensions not supported yet.")

        # spearman_matrix_slow = np.zeros((n_times, n_times))
        # for t1 in range(n_times):
        #     w1 = patterns[t1]
        #     for t2 in range(n_times):
        #         w2 = patterns[t2]
        #         spearman_corr = scipy.stats.spearmanr(w1, w2)[0]
        #         spearman_matrix_slow[t1, t2] = spearman_corr
            
        spearman_matrix_fast = scipy.stats.spearmanr(patterns, axis=1)
        spearman_matrix_fast = spearman_matrix_fast.statistic

        # print(f"Diff: {np.max(np.abs(spearman_matrix_slow - spearman_matrix_fast))}") -> 0.0

        return spearman_matrix_fast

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