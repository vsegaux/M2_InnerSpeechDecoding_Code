from typing import Union, List, Dict, Optional
from pathlib import Path
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_context("talk")
import pandas as pd
from mne_rsa import plot_rdms

import handlers.path as PathLib
from handlers.config import Configuration


AXIS_LABEL_FONT_SIZE = 16
TICK_LABEL_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 16
COLORBAR_LABEL_FONT_SIZE = 16
COLORBAR_TICK_FONT_SIZE = 16


class FigureHandler:

    def __init__(self, config: Configuration):
        self.config = config

    def _subject_label(self, subject) -> str:
        if isinstance(subject, (int, np.integer)) or str(subject).isdigit():
            return f"S{int(subject):02d}"
        if subject is None: return ""
        return str(subject)

    def _context_suffix(self, ) -> str:
        fname = self.config._build_full_parametric_path()
        fname = fname.replace("_", " | ")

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
    
    def save_figure(self, fig: Figure, stem: str, subject=None, group_str=None, freq=None, dpi=200,
                    facecolor='white', transparent=True, dir_override=None) -> Path:
        figname_stem = self._build_figure_stem(stem, subject=subject, group_str=group_str)
        if freq is not None: figname_stem += f"_{freq}"
        save_dir = self._figures_dir() if dir_override is None else dir_override
        path = Path(save_dir) / Path(self._figure_name(figname_stem))

        fig.savefig(path, dpi=dpi, facecolor=facecolor, transparent=transparent)

        plt.close(fig)

        return path

    def plot_generalization_scores(self, df: pd.DataFrame, p_values=None, freq_label=None, chance_level=None):
        
        times = np.sort(df['train_time'].unique())
        
        scores_3d = []
        subjects = df['subject'].unique()
        for subj in subjects:
            subj_df = df[df['subject'] == subj]
            subj_pivot = subj_df.pivot(index="train_time", columns="test_time", values="score")
            scores_3d.append(subj_pivot.values)
            
        scores_3d = np.array(scores_3d)
        # Average accross subjects (does nothing if just one)
        scores = np.mean(scores_3d, axis=0)

        stim_onset = self.config.stim_onset
        stim_offset = self.config.stim_offset
        if chance_level is None:
            chance_level = 1.0 / self.config.num_class_per_test_cond[self.config.test_condition]

        x_ticks_extent = [times[0], times[-1], times[0], times[-1]]

        acc_min, acc_max = np.min(scores), np.max(scores)
        if self.config.DBG: print(f"Scores min and max: {acc_min}, {acc_max}")
            
        max_range = max(np.abs(acc_min - chance_level), np.abs(acc_max - chance_level))
        clim = (chance_level - max_range, chance_level + max_range)

        fig, ax = plt.subplots(1, figsize=[12, 9])
        im = ax.imshow(
            scores,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
            cmap="RdBu_r",
            vmin=clim[0],
            vmax=clim[1]
        )
        
        ax.set_xlabel('Testing time (s)', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel('Training time (s)', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)

        if len(subjects) == 1:
            subject_id = subjects[0]
            scope_label = self._subject_label(subject_id)
            title = f"Temporal Generalization Matrix ({scope_label})"
            save_kwargs = {"subject": subject_id}
        else:
            title = "Temporal Generalization Matrix (Group Average)"
            save_kwargs = {"group_str": "AVG"}

        if freq_label is not None:
            title += f" | {freq_label}"
            save_kwargs["freq"] = freq_label

        # ax.set_title(self.make_full_title(title), fontweight="bold")

        ax.axhline(stim_onset, color="k")
        ax.axvline(stim_onset, color="k")
        ax.axhline(stim_offset, color="k")
        ax.axvline(stim_offset, color="k")
        ax.axline((stim_offset, stim_offset), slope=1, color="k")

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Decoding accuracy (AUC)", fontsize=COLORBAR_LABEL_FONT_SIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)

        if p_values is not None:
            significant_mask = p_values < .05
            ax.contour(times, times, significant_mask, colors="black", linewidths=1)

        plt.tight_layout()
        
        self.save_figure(fig, "generalization_matrix", facecolor="white", transparent=False, **save_kwargs)
        plt.close()

    def plot_MNE_patterns(self, mne_obj, plot_times, joint_kwargs, mask=None, mask_params=None, subject=None, cond_name=None, clusters=None):
        import mne
        figname_stem = self._build_figure_stem(f"mne_patterns_{cond_name}", subject=subject)
        save_dir = self._figures_dir()
        path = Path(save_dir) / Path(self._figure_name(figname_stem))
        import os
        if os.path.exists(path):
            print(f"Figure already exists at {path}")
            return

        averages = None
        mid_points = plot_times
        nrows = 6
        ncols = 6
    
        if clusters is not None:
                # sig_clusters.append({
                #         'start': times[idx[0]],
                #         'end': times[idx[-1]],
                #         'p_val': p_val
                #     })
            mid_points = []
            averages = []
            for cluster in clusters:
                mid_points.append((cluster['end'] + cluster['start'])/2)
                averages.append(cluster['end'] - cluster['start'])
            # # for cluster in clusters:
            # mid_points.append((clusters[-1]['end'] + clusters[0]['start'])/2)
            # averages.append(clusters[-1]['end'] - clusters[0]['start'])
            mid_points = np.asarray(mid_points)
            averages = np.asarray(averages)

            if len(mid_points) == 0:
                return

            nrows = round(np.sqrt(len(mid_points))) + 1
            ncols = round(len(mid_points) / nrows)

        with mne.use_log_level('WARNING'):
            # if mask is None:
            #     # evoked_figure = mne_obj.plot_joint(
            #     #     times=plot_times,
            #     #     title=self.make_full_title(f"MNE Patterns {self._subject_label(subject)} | {cond_name}"), 
            #     #     show=False, 
            #     #     **joint_kwargs
            #     # )
            evoked_figure = mne_obj.plot_topomap(
                times=mid_points,
                average=averages,
                time_unit="s",
                time_format="%0.3f s",
                ch_type="eeg",
                scalings=1e6 if self.config.test_type == "TIME" else 1e3,
                units="AU",
                image_interp="nearest",
                contours=False,
                outlines="head",
                extrapolate="head",
                sensors=False,
                show_names=True,
                nrows=nrows,
                ncols=ncols,
                res=512,
                size=2,
                show=False,
                )

        save_kwargs = {"subject": subject}

        self.save_figure(evoked_figure, f"mne_patterns_{cond_name}", facecolor="white", transparent=False, **save_kwargs)

    def plot_mne_hist(self, patterns_iter, condition_names, subject=None, bins=50, is_baseline=False):
        fig, ax = plt.subplots(figsize=(10, 6))

        for idx, condition_data in enumerate(patterns_iter):
            cond_name = condition_names[idx]
            
            flat_patterns = condition_data.flatten()
            
            ax.hist(flat_patterns, bins=bins, alpha=0.6, label=str(cond_name))

        title_str = self.make_full_title(f"MNE Patterns Distribution {self._subject_label(subject)}")
            
        # ax.set_title(title_str)
        ax.set_xlabel("Pattern Weights", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Count", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.legend(fontsize=LEGEND_FONT_SIZE)
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()

        save_kwargs = {"subject": subject}
        self.save_figure(fig, f"mne_patterns_hist{'' if not is_baseline else '_baseline'}", facecolor="white", transparent=False, **save_kwargs)
        
        plt.close(fig)
        
    def plot_similarity_matrix(self, cosine_matrix, times, subject, name="cosine_similarity", p_values=None, chance_level=90.0):
        x_ticks_extent = times[[0, -1, 0, -1]]

        score_min, score_max = np.min(cosine_matrix), np.max(cosine_matrix)            
        max_range = max(np.abs(score_min - chance_level), np.abs(score_max - chance_level))
        clim = (chance_level - max_range, chance_level + max_range)

        fig, ax = plt.subplots(1, figsize=[12, 9])
        im = ax.imshow(
            cosine_matrix,
            interpolation="lanczos",
            origin="lower",
            extent=x_ticks_extent,
            cmap="RdBu_r",
            vmin=clim[0],
            vmax=clim[1]
        )

        ax.set_xlabel('Testing time (s)', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel('Training time (s)', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)

        ax.axhline(self.config.stim_onset, color="k")
        ax.axvline(self.config.stim_onset, color="k")
        ax.axhline(self.config.stim_offset, color="k")
        ax.axvline(self.config.stim_offset, color="k")
        # ax.axline((self.config.stim_offset, self.config.stim_offset), slope=1, color="k")

        title_stem = f"{name.replace('_', ' ').title()} Matrix ({self._subject_label(subject)})"
        # ax.set_title(self.make_full_title(title_stem), fontweight="bold")

        if p_values is not None:
            significant_mask = p_values < .05
            ax.contour(times, times, significant_mask, colors="black", linewidths=1)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(name.replace('_', ' ').title(), fontsize=COLORBAR_LABEL_FONT_SIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)
        plt.tight_layout()
        fig_stem = f"{name}"
        self.save_figure(fig, fig_stem, subject=subject, dpi=200)

        return cosine_matrix

    def plot_rdm(self, rdm, items=None, rdm_type_str=None, subject=None, dir_override=None):
        # fig = plot_rdms(rdm, title=f"{rdm_type_str} RDM {self._subject_label(subject)}", items=items)
        fig = plt.figure(figsize=(5, 4))

        sns.heatmap(
            rdm,
            xticklabels=items,
            yticklabels=items,
            annot=True,
            cmap="viridis",
            square=True,
            cbar_kws={"label": "Dissimilarity"},
            annot_kws={"size": ANNOTATION_FONT_SIZE},
            vmin=0,
            vmax=1 # np.max(rdm) if np.max(rdm) > 0 else 1
            )
        title = f"{rdm_type_str} RDM {self._subject_label(subject)}"
        # plt.title(title)
        plt.tight_layout()

        self.save_figure(fig, f"{rdm_type_str.lower()}_rdm", subject=subject, dpi=200, dir_override=dir_override)

    def plot_rdm_over_time(self, rdm, times, words=None, subject=None, title=None, bin_size=0.1, bin_avg=True, dir_override=None):
        if words is None:
            words = ["arriba (U)", "abajo (D)", "derecha (R)", "izquierda (L)"]

        # rmd.shape = (4, 4, n_times)
        min_t, max_t = times.min(), times.max()
        bin_edges = np.arange(min_t, max_t + bin_size, bin_size)

        binned_rdms = []
        bin_labels = []
        for i in range(len(bin_edges) - 1):
                start_t = bin_edges[i]
                end_t = bin_edges[i+1]
                
                # Mask indices falling within the current 100ms window
                mask = (times >= start_t) & (times < end_t)
                
                # Catch the final data point if it perfectly hits the upper edge
                if i == len(bin_edges) - 2:
                    mask = (times >= start_t) & (times <= max_t)

                if np.any(mask):
                    # Average along the time dimension (axis=2)
                    if bin_avg:
                        bin_rdm = np.mean(rdm[:, :, mask], axis=2)
                    else:
                        first_idx_in_bin = np.where(mask)[0][0]
                        bin_rdm = rdm[:, :, first_idx_in_bin]
                    binned_rdms.append(bin_rdm)
                    # Format label as milliseconds (e.g., "0-100 ms")
                    bin_labels.append(f"[{start_t*1000:.0f}; {end_t*1000:.0f}] ms")
        
        n_bins = len(binned_rdms)
        cols = 8
        rows = int(np.ceil(n_bins / cols))

        # constrained_layout handles the global colorbar spacing nicely
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4), constrained_layout=True)
        axes = np.atleast_1d(axes).flatten() # Flatten in case of 1D array to iterate easily

        # Find global max across all bins for consistent color scaling
        vmax = np.max(binned_rdms) if np.max(binned_rdms) > 0 else 1.0
        vmin = 0.0 

        for i, (avg_rdm, label) in enumerate(zip(binned_rdms, bin_labels)):
            ax = axes[i]
            sns.heatmap(
                avg_rdm,
                ax=ax,
                xticklabels=words,
                yticklabels=words,
                annot=True,
                annot_kws={"size": ANNOTATION_FONT_SIZE},
                cmap="viridis",
                square=True,
                vmin=vmin,
                vmax=vmax,
                cbar=False # Turn off individual colorbars
            )
            # ax.set_title(label, pad=10)
        # to hide unused plots
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.03, pad=0.02, aspect=30)
        cbar.set_label("Dissimilarity", fontsize=COLORBAR_LABEL_FONT_SIZE)
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)

        safe_title = title.lower().replace(' ', '_') if title else "rdm"
        self.save_figure(fig, safe_title, subject=subject, dpi=200, dir_override=dir_override)


    # TODO: significant clusters for multiple score dataframes..?
    def plot_scores(
        self, 
        data: Union[pd.DataFrame, List[pd.DataFrame]], 
        curve_labels: Union[str, List[str]],
        chance_level: float,
        metric_name: str = "Decoding AUC",
        sig_clusters: Optional[List[Dict]] = None, 
        freq_label: Optional[str] = None,
        make_full_title: Optional[bool] = True,
        dir_override: Optional[str] = None
    ):
        fig, ax = plt.subplots(1, figsize=(12, 6))

        if isinstance(data, pd.DataFrame):
            data = [data]
        if isinstance(curve_labels, str):
            curve_labels = [curve_labels]


        subjects = data[0]['subject'].unique()
        is_single_subject = len(subjects) == 1

        if len(data) != len(curve_labels):
            raise ValueError("The number of DataFrames must match the number of curve labels provided.")
        
        if chance_level >= 0.0:
            ax.axhline(y=chance_level, color="k", ls="--", label="Chance level")
        ax.axvspan(self.config.stim_onset, self.config.stim_offset, color="gray", alpha=0.15, label="Cue Interval")

        colors = sns.color_palette("tab10", n_colors=len(data))

        for df, label, color in zip(data, curve_labels, colors):
            sns.lineplot(
                data=df, 
                x="time", 
                y="score", 
                ax=ax,
                lw=2, 
                estimator="mean",
                errorbar=("ci", 95), 
                n_boot=1000,
                color=color,
                label=label
            )

        if is_single_subject:
            subject_id = subjects[0]
            scope_label = self._subject_label(subject_id)
            title = f"{metric_name} Over Time({scope_label})"
            save_kwargs = {"subject": subject_id}
        else:
            title = f"{metric_name} Over Time (Group Average)"
            save_kwargs = {"group_str": "AVG"}

        if freq_label is not None:
            title += f" | {freq_label}"
            save_kwargs["freq"] = freq_label

        if sig_clusters:
            ymin, ymax = ax.get_ylim()
            
            line_y = ymin + 0.05 * (ymax - ymin)  # 5% up from the bottom
            text_y = ymin + 0.08 * (ymax - ymin)  # Above the line
            
            for i, cluster in enumerate(sig_clusters):
                ax.plot(
                    [cluster['start'], cluster['end']], [line_y, line_y], 
                    color="k", lw=3.5, solid_capstyle='round',
                    label="Significant cluster" if i == 0 else "" # Label only the first cluster
                )
                
                p_str = "p < 0.001" if cluster['p_val'] < 0.001 else f"p = {cluster['p_val']:.3f}"
                
                mid_time = (cluster['start'] + cluster['end']) / 2.0
                pos_mult = 0.02 if i % 2 == 0 else -0.02
                ax.text(
                    mid_time, text_y + pos_mult * (ymax - ymin),
                    p_str, 
                    ha='center', va='bottom', 
                    fontsize=ANNOTATION_FONT_SIZE, weight='bold', color="k"
                )

        # ax.set_title(
        #     self.make_full_title(title) if make_full_title else title,
        #     size=12,
        #     weight=700,
        # )
        ax.set_xlabel("Time (s)", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel(metric_name, fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        
        # Ensure legend doesn't show duplicate entries
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=LEGEND_FONT_SIZE)
        
        plt.tight_layout()

        save_filename = metric_name.lower().replace(" ", "_")
        self.save_figure(fig, save_filename, dir_override=dir_override, **save_kwargs)
        plt.close()

    def plot_rdm_movie(self, rdm_list, times, subject=None, condition=None, dir_override=None):
        movie = plot_rdms(rdm_list[::10], names=[f"t={t:.2f}" for t in times[::10]])
        save_filename = f"{condition}_rdm_movie"
        self.save_figure(movie, save_filename, subject=subject, dir_override=dir_override)