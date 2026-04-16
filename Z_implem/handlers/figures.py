from pathlib import Path
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import handlers.path as PathLib
from handlers.config import Configuration


class FigureHandler:

    def __init__(self, config: Configuration):
        self.config = config

    def _subject_label(self, subject) -> str:
        if isinstance(subject, (int, np.integer)) or str(subject).isdigit():
            return f"S{int(subject):02d}"
        return str(subject)

    def _context_suffix(self, ) -> str:
        fname = self.config._build_full_parametric_path()
        fname = fname.replace("__", " | ")

        return fname

    def make_full_title(self, main_title: str) -> str:
        return f"{main_title}\n{self._context_suffix()}"

    def _figures_dir(self, ) -> Path:
        save_dir = Path(self.config.results_path) / "figures"
        PathLib.ensure_dir(save_dir)
        return save_dir

    def _figure_name(self, stem: str) -> str:
        return f"{stem}.png"

    def _build_figure_stem(self, stem: str, subject=None, group_str=None) -> str:
        if group_str is not None:
            return f"{group_str}_{stem}"
        if subject is not None:
            label = self._subject_label(subject)
            return f"{label}_{stem}"
        return stem
    
    def save_figure(self, fig: Figure, stem: str, subject=None, group_str=None, dpi=200,
                    facecolor='white', transparent=True) -> Path:
        figname_stem = self._build_figure_stem(stem, subject=subject, group_str=group_str)
        save_dir = self._figures_dir()
        path = save_dir / self._figure_name(figname_stem)

        fig.savefig(path, dpi=dpi, facecolor=facecolor, transparent=transparent)

        plt.close(fig)

        return path
    
    def plot_decoding_scores(self, scores, subject, times, fig_title_base):
        fig, ax = plt.subplots(1, figsize=(12, 6))

        ax.axhline(y=(1.0/self.config.num_class_per_test_cond[self.config.test_condition]),
                   color="k", ls="--", label="Chance level")
        ax.axvspan(self.config.stim_onset, self.config.stim_offset, color="gray", alpha=0.15, label="Cue Interval")

        ax.plot(times, scores, color="C0", lw=2, label="Decoding accuracy")

        ax.set_title(
            self.make_full_title(fig_title_base), 
            size=12,
            weight=700,
        )
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy", size=12)
        plt.legend(loc="upper right")
        plt.tight_layout()
        self.save_figure(fig, "decoding_accuracy", subject=subject)
        plt.close()

    def plot_group_decoding_scores(self, df):
        fig, ax = plt.subplots(1, figsize=(12, 6))
        
        ax.axhline(y=(1.0/self.config.num_class_per_test_cond[self.config.test_condition]),
                   color="k", ls="--", label="Chance level")
        ax.axvspan(self.config.stim_onset, self.config.stim_offset, color="gray", alpha=0.15, label="Cue Interval")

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
            self.make_full_title(f"Decoding Accuracy Over Time (Group)"),
            size=12,
            weight=700,
        )
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy", size=12)
        plt.legend(loc="upper right")
        plt.tight_layout()

        self.save_figure(fig, "decoding_accuracy", group_str="AVG")
        plt.close()