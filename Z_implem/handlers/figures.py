from pathlib import Path
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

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