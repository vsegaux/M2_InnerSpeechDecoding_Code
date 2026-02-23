from script_handlers.config_handler import Configuration
import matplotlib
# matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from lib.utils import ensure_dir
import datetime
import mne
from mne.decoding import get_coef
from mne.minimum_norm import apply_inverse_epochs, read_inverse_operator

class ResultsHandler:
    def __init__(self, config: Configuration):
        self.config = config
        sns.set_theme(style="ticks")

    def plot_group_results(self, df):
        fig, ax = plt.subplots(1, figsize=(12, 6))
        
        ax.axhline(y=(1.0/self.config.class_per_condition[self.config.test_condition]),
                   color="k", ls="--", label="Chance level")
        ax.axvline(x=self.config.stim_onset, color="k", ls="-") # plotting the stimulus onset
        ax.axvline(x=self.config.stim_offset, color="k", ls="-") # and offset
        ax.axvspan(self.config.stim_onset, self.config.stim_offset, alpha=0.1, color="black") # plotting the stimulus duration

        # Per-subject plots
        # sns.lineplot(
        #     data=all_subj_df, x="time", y="score", units="subject", 
        #     estimator=None, color="gray", alpha=0.3, ax=ax, lw=1,
        # )
        if self.config.DBG: print("\nComputing average decoding accuracy")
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

        ax.set_title(f"{self.config.test_condition} - {self.config.classifier_type} - {f"PCA {str(self.config.pca_components)}" if self.config.pca_components is not None else ""} - {"hilbert" if self.config.hilbert else ""}", size=14, weight=800)
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy (AUC)", size=12)
        plt.legend(loc="upper right")
        plt.tight_layout()

        if self.config.save_fig:
            self._save_plot(fig)

        plt.close()

    def _save_plot(self, fig):
        save_dir = Path(self.config.results_path) / "figures"
        ensure_dir(save_dir)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"decoding_acc_over_time_{timestamp}.png"
        path = save_dir / filename
        
        if self.config.DBG: print(f"\nSaving figure to: {path}")
        fig.savefig(path, dpi=200)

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
        max_acc = action_phase_df_mean.max()
        min_acc = action_phase_df_mean.min()
        auc_above, auc_below = self._compute_AUC_above_and_below(action_phase_df)
        acc_std = action_phase_df_mean.std()
        snr = max_acc / baseline_acc_std
        rmssd = np.sqrt(np.mean(np.diff(action_phase_df_mean.values) ** 2))

        auc_snr = auc_above / auc_below if auc_below > 0 else np.inf
        auc_snr_2 = auc_above / baseline_auc_above

        return {
        # configuration
        "run": run_idx,
        "condition": self.config.test_condition,
        "data_type": self.config.data_type,
        "classifier": self.config.classifier_type,
        "pca": self.config.pca_components,
        "cv_folds": self.config.cv_folds,
        "hilbert": self.config.hilbert,
        "avg_n_trials": self.config.avg_n_trials,
        # Results
        "baseline_acc_std": baseline_acc_std,
        "baseline_max_acc": baseline_max_acc,
        "max_acc": max_acc,
        "min_acc": min_acc,
        "acc_std": acc_std,
        "rmssd": rmssd,
        "AUC_above": auc_above,
        "SNR_MaxAcc_on_baselineAccStd": snr,
        "AUC_SNR_aucAbove_on_aucBelow": auc_snr,
        "AUC_SNR_aucAbove_on_BaselineAucAbove": auc_snr_2,
    }

    def get_sensor_contrib(self, fitted_time_decoder, epochs, subject):
        # https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html
        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        # may have 128*2 rows because of Hilbert transform (real:imaginary)
        patterns = get_coef(fitted_time_decoder, "patterns_", inverse_transform=True)

        if patterns.shape[0] > 128:
            if self.config.DBG: print("Recovering envelop from real+imaginary data")
            real_part = patterns[:128, :, :]
            imag_part = patterns[128:, :, :]
            patterns = np.sqrt(real_part**2 + imag_part**2) # still in sensor space

        if multi_class: patterns = np.mean(patterns, axis=1)

        evoked_time_gen = mne.EvokedArray(patterns, epochs.info, tmin=epochs.times[0])
        joint_kwargs = dict(ts_args=dict(time_unit="s"), topomap_args=dict(nrows=2, time_unit="s"))

        # plotting the patterns
        evoked_figure = evoked_time_gen.plot_joint(
            times=np.arange(0.5, 2.00, 0.250), title="patterns", **joint_kwargs
        )
        self._save_sensor_contrib(evoked_figure, subject)

        input()
        return evoked_figure
    
    def _save_sensor_contrib(self, fig, subject):
        save_dir = Path(self.config.results_path) / "figures"
        ensure_dir(save_dir)
        
        filename = f"S{subject}_sensor_contrib.png"
        path = save_dir / filename
        
        if self.config.DBG: print(f"\nSaving figure to: {path}")
        fig.savefig(path, dpi=200)