import numpy as np
import epitran
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import squareform
from mne_rsa import rsa, rdm_epochs, plot_rdms
import mne
from tqdm import tqdm

from handlers.config import Configuration
from handlers.figures import FigureHandler
from handlers.path import build_common_cfg_file, build_common_cfg_dir
# from handlers.analysis import AnalysisHandler
# from handlers.results import ResultsHandler
# import gc
# from tqdm import tqdm
# import argparse
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns


class RDMHandler:
    def __init__(self, config: Configuration):
        self.config = config

        self.common_dir = Path(self.config.results_path).parent / "RDM"

        self.fig_handler = FigureHandler(config)

        self.words_es = ["arriba", "abajo", "derecha", "izquierda"]
        self.words_en = ["up", "down", "right", "left"]

        self.overt_conditions = ["PUD", "PUL", "PUR","PDL", "PDR", "PLR"]
        self.covert_conditions = ["IUD", "IUL", "IUR", "IDL", "IDR", "ILR"]

        self.axis_category = {
            "arriba": "vertical",
            "abajo": "vertical",
            "derecha": "horizontal",
            "izquierda": "horizontal"
            }

    def _normalized_levenshtein(self, a: str, b: str, method: str = "distance") -> float:
        from rapidfuzz.distance import Levenshtein
        """
        Normalized Levenshtein distance in [0, 1].
        0 = identical, 1 = maximally different relative to string length.
        """
        
        if method == "distance":
            return Levenshtein.distance(a, b) / (len(a) + len(b))
            # return Levenshtein.distance(a, b) / (max(len(a), len(b)))
            # return Levenshtein.normalized_distance(a, b)
        elif method == "similarity":
            return 1.0 - Levenshtein.normalized_similarity(a, b)
        else:
            raise ValueError("Invalid method. Use 'distance' or 'similarity'.")

    def _build_rdm_from_strings(self, items, method="distance"):
        """
        Build an NxN RDM from a list of strings using normalized Levenshtein distance.
        """

        n = len(items)
        rdm = np.zeros((n, n), dtype=float)
        
        for i in range(n):
            for j in range(n):
                rdm[i, j] = self._normalized_levenshtein(items[i], items[j], method=method)

        return rdm
        
    def _build_semantic_rdm(self, items):
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        # Installed manually since download is failing every time...
        model_path = "handlers/paraphrase-multilingual-MiniLM-L12-v2"
        model = SentenceTransformer(model_path)

        embeddings = model.encode(items, convert_to_numpy=True)
        sim = cosine_similarity(embeddings)
        semantic_rdm = 1.0 - sim

        np.fill_diagonal(semantic_rdm, 0.0)
        return semantic_rdm

    def _build_axis_rdm(self, axis_dict):
        n = len(self.words_es)
        axis_rdm = np.zeros((n, n), dtype=float)

        for i, wi in enumerate(self.words_es):
            for j, wj in enumerate(self.words_es):
                axis_rdm[i, j] = 0.0 if axis_dict[wi] == axis_dict[wj] else 1.0

        return axis_rdm
    
    def _build_phonological_rdm(self, items):
        epi = epitran.Epitran("spa-Latn")
        # Convert each word to IPA / phonological string
        phon_strings = [epi.transliterate(w) for w in items]
        return self._build_rdm_from_strings(phon_strings, method="distance")

    def get_reference_RDMs(self) -> tuple:
        try:
            orthographic_df = pd.read_csv(build_common_cfg_file(self.common_dir, "orthographic", ".csv", new_repo="ref"), index_col=0)
            phonological_df = pd.read_csv(build_common_cfg_file(self.common_dir, "phonological", ".csv", new_repo="ref"), index_col=0)
            semantic_df = pd.read_csv(build_common_cfg_file(self.common_dir, "semantic", ".csv", new_repo="ref"), index_col=0)
            axis_df = pd.read_csv(build_common_cfg_file(self.common_dir, "axis", ".csv", new_repo="ref"), index_col=0)

            dir_override = build_common_cfg_dir(self.common_dir, new_repo="ref")
            self.fig_handler.plot_rdm(orthographic_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Orthographic", dir_override=dir_override)
            self.fig_handler.plot_rdm(phonological_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Phonological", dir_override=dir_override)
            self.fig_handler.plot_rdm(semantic_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Semantic", dir_override=dir_override)
            self.fig_handler.plot_rdm(axis_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Axis", dir_override=dir_override)
            return orthographic_df, phonological_df, semantic_df, axis_df
        except FileNotFoundError:
            pass

        orthographic_rdm = self._build_rdm_from_strings(self.words_es)
        phonological_rdm = self._build_phonological_rdm(self.words_es)
        semantic_rdm = self._build_semantic_rdm(self.words_es)
        axis_rdm = self._build_axis_rdm(self.axis_category)

        orthographic_df = pd.DataFrame(orthographic_rdm, index=self.words_es, columns=self.words_es)
        phonological_df = pd.DataFrame(phonological_rdm, index=self.words_es, columns=self.words_es)
        semantic_df = pd.DataFrame(semantic_rdm, index=self.words_es, columns=self.words_es)
        axis_df = pd.DataFrame(axis_rdm, index=self.words_es, columns=self.words_es)

        orthographic_df.to_csv(build_common_cfg_file(self.common_dir, "orthographic", ".csv", new_repo="ref"))
        phonological_df.to_csv(build_common_cfg_file(self.common_dir, "phonological", ".csv", new_repo="ref"))
        semantic_df.to_csv(build_common_cfg_file(self.common_dir, "semantic", ".csv", new_repo="ref"))
        axis_df.to_csv(build_common_cfg_file(self.common_dir, "axis", ".csv", new_repo="ref"))

        dir_override = build_common_cfg_dir(self.common_dir, new_repo="ref")
        self.fig_handler.plot_rdm(orthographic_rdm, items=self.words_es, rdm_type_str="Orthographic", dir_override=dir_override)
        self.fig_handler.plot_rdm(phonological_rdm, items=self.words_es, rdm_type_str="Phonological", dir_override=dir_override)
        self.fig_handler.plot_rdm(semantic_rdm, items=self.words_es, rdm_type_str="Semantic", dir_override=dir_override)
        self.fig_handler.plot_rdm(axis_rdm, items=self.words_es, rdm_type_str="Axis", dir_override=dir_override)

        return orthographic_df, phonological_df, semantic_df, axis_df
    
    def get_res_fig_dir_override(self):
        return build_common_cfg_dir(self.common_dir, new_repo="fig")


    def build_decoding_rdm(self, pair_dict : dict):
        # pair_dict[condition] => (time, score, subject, condition)

        # A bit dirty...
        subjects = np.sort(pair_dict["PUD"]["subject"].unique())
        n_times = len(np.sort(pair_dict["PUD"]["time"].unique()))
        n_subs = len(subjects)

        vect_inner_subj = np.zeros((n_subs, len(self.covert_conditions), n_times))
        vect_pron_subj = np.zeros((n_subs, len(self.overt_conditions), n_times))
        
        for i, pair in enumerate(self.covert_conditions):
            for s_idx, subj in enumerate(subjects):
                subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
                vect_inner_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values
            
        for i, pair in enumerate(self.overt_conditions):
            for s_idx, subj in enumerate(subjects):
                subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
                vect_pron_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values

        inner_rdms = np.zeros((n_subs, len(self.words_es), len(self.words_es), n_times))
        pron_rdms = np.zeros((n_subs, len(self.words_es), len(self.words_es), n_times))
        
        # Dirty again...
        # ["UD", "UL", "UR","DL", "DR", "LR"]
        row_idx, col_idx = [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]

        inner_rdms[:, row_idx, col_idx, :] = vect_inner_subj # Upper triangle
        inner_rdms[:, col_idx, row_idx, :] = vect_inner_subj # Lower triangle
        pron_rdms[:, row_idx, col_idx, :] = vect_pron_subj
        pron_rdms[:, col_idx, row_idx, :] = vect_pron_subj

        return inner_rdms, pron_rdms


    def compute_rsa_timecourse(self, decoding_rdm_3d, model_rdm_2d, metric='spearman'):
        # decoding_rdm_3d.shape = (n_classes, n_classes, n_times)
        # model_rdm_2d.shape = (n_classes, n_classes) or (n_classes, n_classes, n_times)
        n_times = decoding_rdm_3d.shape[-1]

        rsa_scores = np.zeros(n_times)
        for t in tqdm(range(n_times), leave=False):
            data_t = decoding_rdm_3d[:, :, t]
            model_data_t = model_rdm_2d[:, :, t] if model_rdm_2d.ndim == 3 else model_rdm_2d
            
            # Back to vectors
            model_condensed = squareform(model_data_t, checks=False)
            data_condensed = squareform(data_t, checks=False)

            rsa_scores[t] = rsa(data_condensed, model_condensed, metric=metric)

        return rsa_scores

    def compute_epochs_rdms(self, epochs, subject, condition, dist_metric="sqeuclidean"):

        with mne.use_log_level("WARNING"):
            eeg_rdm_gen = rdm_epochs(
                epochs=epochs,
                labels=epochs.events[:, 2],
                n_folds=5,
                dist_metric=dist_metric,
                # not using noise covariance with dist_metric="sqeuclidean", as it seems to make the results worse...
                # noise_cov=noise_cov,
                spatial_radius=None,
                temporal_radius=0.001
                )
        times = epochs.times
        neural_rdms_list = list(tqdm(eeg_rdm_gen, total=len(times)))
        condensed_rdms = np.array(neural_rdms_list).T
        n_classes = len(np.unique(epochs.events[:, 2]))
        n_times = len(times)
        full_rdm_3d = np.zeros((n_classes, n_classes, n_times))
        row_idx, col_idx = [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]
        full_rdm_3d[row_idx, col_idx, :] = condensed_rdms # Upper triangle
        full_rdm_3d[col_idx, row_idx, :] = condensed_rdms # Lower triangle

        # MNE style
        # self.fig_handler.plot_rdm_movie(neural_rdms_list, times, subject=subject, condition=condition, dir_override=self.get_res_fig_dir_override())
        # Personalized style
        # self.fig_handler.plot_rdm_over_time(full_rdm_3d, times, subject=subject, bin_avg=False, title=f"{condition} RDM SELF", dir_override=self.get_res_fig_dir_override())

        return full_rdm_3d
