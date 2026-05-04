from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import pandas as pd
import gc
from tqdm import tqdm
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

# Training loop, saving all estimators
for run_idx, cfg in enumerate(tqdm(configs, desc="Configuration loop")):
    tqdm.write(f"Processing for {cfg.test_condition} | {cfg.test_type} ...")

    data_loader = NietoDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_patterns = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        times = epochs.times

        # Saves estimator internally
        decoding_estimator = analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
        patterns = results_class.get_MNE_patterns(decoding_estimator, epochs, subject)
        results_class.plot_MNE_patterns(patterns, epochs, subject)
        results_class.plot_pattern_hist(patterns, epochs, subject)
        all_patterns.append(patterns)

        if len(all_patterns) == len(cfg.subjects):
            all_patterns = np.asarray(all_patterns)
            # focused_patterns = results_class.focus_on_decision_subspace(all_patterns, times=times)
            # clusters_and_pvals = results_class.get_pattern_significant_clusters(all_patterns, epochs)
            avg_patterns = np.mean(all_patterns, axis=0)
            results_class.plot_MNE_patterns(avg_patterns, epochs, "AVG", clusters_and_pvals=None)#clusters_and_pvals)

            if cfg.num_class_per_test_cond[cfg.test_condition] == 2 and cfg.test_type == "TIME":
                all_co_matrixes = []
                # all_sp_matrixes = []
                for sub_idx, subject in enumerate(cfg.subjects):
                    cosine_matrix = results_class.get_cosine_similarity_matrix(all_patterns[sub_idx])
                    # spearman_matrix = results_class.get_spearman_similarity_matrix(all_patterns[sub_idx])
                    results_class.plot_similarity_matrix(cosine_matrix, epochs.times, subject, name="cosine_similarity")
                    # results_class.plot_similarity_matrix(spearman_matrix, epochs.times, subject, name="spearman_similarity")
                    all_co_matrixes.append(cosine_matrix)
                    # all_sp_matrixes.append(spearman_matrix)

                all_co_matrixes = np.asarray(all_co_matrixes)
                p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=90.0) # chance-level is 90 degrees (random unrelated patterns as per Desbordes et al. 2026)
                results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name="cosine_similarity", p_values=p_values)

                # all_sp_matrixes = np.asarray(all_sp_matrixes)
                # p_values = results_class._p_values_for_3D_array(all_sp_matrixes, chance_level=0.0)
                # results_class.plot_similarity_matrix(np.mean(all_sp_matrixes, axis=0), epochs.times, "AVG", name="spearman_similarity", p_values=p_values)

                feature_density = results_class.compute_feature_density(all_patterns, times=times)
                results_class.plot_scores_over_time(pd.DataFrame({
                    "time": times,
                    "score": feature_density,
                    "subject": 'avg',
                    "condition": cfg.test_condition
                }), curve_labels="Feature Density", metric_name="Feature Density", chance_level=-1)

        del epochs
        gc.collect()
        
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
