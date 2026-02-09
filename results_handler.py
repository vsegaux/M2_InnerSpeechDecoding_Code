from config_handler import Configuration
import matplotlib
matplotlib.use("Agg") # To prevent the .close() from crashing when not in main thread
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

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

        ax.set_title(f"{self.config.test_condition} - {self.config.classifier_type} - {f"LP {str(self.config.lp_filter)}" if self.config.lp_filter is not None else ""} - {f"PCA {str(self.config.pca_components)}" if self.config.pca_components is not None else ""} - {"hilbert" if self.config.hilbert else ""}", size=14, weight=800)
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy (AUC)", size=12)
        plt.legend(loc="upper right")
        plt.tight_layout()

        if self.config.save_fig:
            self._save_plot(fig)

        plt.close()

    def _save_plot(self, fig):
        save_dir = Path(self.config.results_path) / "figures"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{self.config.test_condition}_{self.config.classifier_type}_LP_{self.config.lp_filter}_{f"PCA {str(self.config.pca_components)}" if self.config.pca_components is not None else ""}_{"hilbert" if self.config.hilbert else ""}.png"
        path = save_dir / filename
        
        if self.config.DBG: print(f"\nSaving figure to: {path}")
        fig.savefig(path, dpi=200)

    def compute_AUC_above(self, results_df):
        mean_trace = results_df.groupby("time")["score"].mean()
        above_chance = (mean_trace.values - (1.0/self.config.class_per_condition[self.config.test_condition])).clip(min=0)
        auc_above = np.trapezoid(above_chance, mean_trace.index.values)
        return auc_above