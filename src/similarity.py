from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import pandas as pd
import gc
from tqdm import tqdm
import argparse
import numpy as np
import copy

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

    decoding_config: Configuration = copy.deepcopy(cfg)
    decoding_config.hilbert = True
    decoding_config.recompute()
    decoding_analysis_class = AnalysisHandler(decoding_config)
    decoding_results_class = ResultsHandler(decoding_config)

    all_patterns = []
    all_decoding_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        times = epochs.times

        # Saves estimator internally
        decoding_estimator = analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
        # Fetching existing results
        decoding_results = decoding_analysis_class.run_decoding(None, subject, is_generalizing=False)
        all_decoding_scores.append(decoding_results)
        patterns = results_class.get_MNE_patterns(decoding_estimator, epochs, subject)
        results_class.plot_MNE_patterns(patterns, epochs, subject)
        # results_class.plot_pattern_hist(patterns, epochs, subject)
        all_patterns.append(patterns)

        if len(all_patterns) == len(cfg.subjects):
            full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
            all_patterns = np.asarray(all_patterns)
            avg_patterns = np.mean(all_patterns, axis=0)

            if cfg.test_type == "TFR_SEP":
                unique_freqs = full_decoding_df["freq"].unique()
                for idx, freq in enumerate(unique_freqs):
                    curr_patterns = avg_patterns[:, idx, :]
                    # Decoding
                    freq_df = full_decoding_df[full_decoding_df["freq"] == freq]
                    times, sig_clusters = results_class.get_decoding_time_significant_mask(freq_df, significance_level=0.05)
                    results_class.plot_MNE_patterns(curr_patterns, epochs, f"AVG_{freq}", clusters_and_pvals=sig_clusters)
            else:
                times, sig_clusters = decoding_results_class.get_decoding_time_significant_mask(full_decoding_df, significance_level=0.05)
                results_class.plot_MNE_patterns(avg_patterns, epochs, "AVG", clusters_and_pvals=sig_clusters)#clusters_and_pvals)

            if cfg.num_class_per_test_cond[cfg.test_condition] == 2:
                if cfg.test_type == "TFR_SEP":
                    for idx, (key, val) in enumerate(cfg.tfr_freq_bands.items()):
                        all_co_matrixes = []
                        curr_patterns = all_patterns[..., idx, :]
                        print(f"Pattern shape for {key}: {curr_patterns.shape}")

                        for sub_idx, subject in enumerate(cfg.subjects):
                            cosine_matrix = results_class.get_cosine_similarity_matrix(curr_patterns[sub_idx])
                            all_co_matrixes.append(cosine_matrix)

                        all_co_matrixes = np.asarray(all_co_matrixes)
                        p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
                        results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"cosine_similarity_{key}", p_values=p_values, chance_level=0.0)

                        feature_density = results_class.compute_feature_density(curr_patterns, times=times)
                        results_class.plot_scores_over_time(pd.DataFrame({
                            "time": times,
                            "score": feature_density,
                            "subject": 'avg',
                            "condition": cfg.test_condition
                        }), curve_labels=f"Feature Density {key}", metric_name=f"Feature Density {key}", chance_level=-1)
                else:
                        
                    all_co_matrixes = []
                    # all_sp_matrixes = []
                    for sub_idx, subject in enumerate(cfg.subjects):
                        cosine_matrix = results_class.get_cosine_similarity_matrix(all_patterns[sub_idx])
                        # results_class.plot_similarity_matrix(cosine_matrix, epochs.times, subject, name="cosine_similarity")

                        # spearman_matrix = results_class.get_spearman_similarity_matrix(all_patterns[sub_idx])
                        # results_class.plot_similarity_matrix(spearman_matrix, epochs.times, subject, name="spearman_similarity")
                        all_co_matrixes.append(cosine_matrix)
                        # all_sp_matrixes.append(spearman_matrix)

                    all_co_matrixes = np.asarray(all_co_matrixes)
                    p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
                    results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name="cosine_similarity", p_values=p_values, chance_level=0.0)

                    # all_sp_matrixes = np.asarray(all_sp_matrixes)
                    # p_values = results_class._p_values_for_3D_array(all_sp_matrixes, chance_level=0.0)
                    # results_class.plot_similarity_matrix(np.mean(all_sp_matrixes, axis=0), epochs.times, "AVG", name="spearman_similarity", p_values=p_values, chance_level=0.0)

                    feature_density = results_class.compute_feature_density(all_patterns, times=times)
                    results_class.plot_scores_over_time(pd.DataFrame({
                        "time": times,
                        "score": feature_density,
                        "subject": 'avg',
                        "condition": cfg.test_condition
                    }), curve_labels="Feature Density", metric_name="Feature Density", chance_level=-1)

        del epochs
        gc.collect()

    # full_patterns.append(all_patterns)
        
    del data_loader
    del analysis_class
    del results_class
    gc.collect()

# full_patterns = np.asarray(full_patterns)
# print("Full patterns shape : ", full_patterns.shape)
# np.save("full_patterns.npy", full_patterns)


# cfg = configs[0]
# full_patterns = np.load("full_patterns.npy")

# ove_patterns = full_patterns[0]
# cov_patterns = full_patterns[1]

# cfg.recompute(dir_override=f"cc_simi_4cond/cc")
# print(cfg.results_path)
# results_class = ResultsHandler(cfg)
# condition_matrixes = [[], [], [], []]
# for idx, (freq, interval) in enumerate(cfg.tfr_freq_bands.items()):
#     cosin_matrixes = []
#     print(idx)
#     for subj in range(np.asarray(ove_patterns).shape[0]):
#         print("Subject:", subj)
#         for condition in range(np.asarray(ove_patterns).shape[1]):
#             cosine_matrix = results_class.get_cosine_similarity_matrix_double_pattern(ove_patterns[subj, condition, idx, :], cov_patterns[subj, condition, idx, :])
#             condition_matrixes[condition].append(cosine_matrix)
    
#     for condition in range(np.asarray(ove_patterns).shape[1]):
#         all_co_matrixes = np.asarray(condition_matrixes[condition])
#         p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
#         results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), times, "AVG", name=f"CC_cosine_similarity_{freq}_{condition}", p_values=p_values, chance_level=0.0)

#     all_co_matrixes = np.mean(np.asarray(condition_matrixes), axis=0)
#     p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
#     results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), times, "AVG", name=f"CC_cosine_similarity_{freq}_AVG_condition", p_values=p_values, chance_level=0.0)
