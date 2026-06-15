from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import gc
from tqdm import tqdm
import argparse
import pandas as pd
import numpy as np
import copy

do_generalize = False
do_similarity = True
do_cove = True

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
base_config = Configuration.from_json(args.cfg_path)

ove_pairs = ["PUD", "PUL", "PUR","PDL", "PDR", "PLR"]
cov_pairs = ["IUD", "IUL", "IUR","IDL", "IDR", "ILR"]

res_folder_override = "pairs2global"

epochs = None

ove_dfs = []
ove_g_dfs = []
ove_patterns = []
for run_idx, test_cond_ in enumerate(tqdm(ove_pairs, desc="Overt pairs loop")):
    cur_conf = copy.deepcopy(base_config)
    cur_conf.test_condition = test_cond_
    cur_conf.recompute()

    no_hil_conf = copy.deepcopy(cur_conf)
    no_hil_conf.hilbert = False
    no_hil_conf.recompute()
    no_hil_results_class = ResultsHandler(no_hil_conf)

    data_loader = NietoDataLoader(cur_conf)
    analysis_class = AnalysisHandler(cur_conf)
    results_class = ResultsHandler(cur_conf)

    all_decoding_scores = []
    all_generalization_scores = []
    all_patterns = []
    for subject in tqdm(cur_conf.subjects, desc=f"Subject loop", leave=False):
        if epochs is None:
            epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        # times = epochs.times

        # Similarity
        # decoding_estimator = no_hil_analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
        patterns = no_hil_results_class.get_MNE_patterns(None, None, subject)
        all_patterns.append(patterns)

        # Decoding
        subj_decoding_df = analysis_class.run_decoding(None, subject, is_generalizing=False, use_cache=True)
        all_decoding_scores.append(subj_decoding_df)

        if do_generalize:
            subj_generalization_df = analysis_class.run_decoding(None, subject, is_generalizing=True, use_cache=True)
            all_generalization_scores.append(subj_generalization_df)

        # del epochs
        # gc.collect()

        if len(all_decoding_scores) == len(cur_conf.subjects):
            # Similarity
            ove_patterns.append(np.array(all_patterns)) #NO avg patterns accros subjects for each condition

            # Decoding
            full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
            ove_dfs.append(full_decoding_df)

            # Generalization
            if do_generalize:
                    full_generalization_df = pd.concat(all_generalization_scores, ignore_index=True)
                    ove_g_dfs.append(full_generalization_df)
    del all_decoding_scores
    del all_generalization_scores
    del data_loader
    del analysis_class
    del results_class
    gc.collect()

if do_cove:
    cov_dfs = []
    cov_g_dfs = []
    cov_patterns = []
    for run_idx, test_cond_ in enumerate(tqdm(cov_pairs, desc="Covered pairs loop")):
        cur_conf = copy.deepcopy(base_config)
        cur_conf.test_condition = test_cond_
        cur_conf.recompute()

        no_hil_conf = copy.deepcopy(cur_conf)
        no_hil_conf.hilbert = False
        no_hil_conf.recompute()
        no_hil_results_class = ResultsHandler(no_hil_conf)

        data_loader = NietoDataLoader(cur_conf)
        analysis_class = AnalysisHandler(cur_conf)
        results_class = ResultsHandler(cur_conf)

        all_decoding_scores = []
        all_generalization_scores = []
        all_patterns = []
        for subject in tqdm(cur_conf.subjects, desc=f"Subject loop", leave=False):
            # epochs = data_loader.load_subject_epochs(subject, force_compute=True)
            # times = epochs.times

            # Similarity
            # decoding_estimator = no_hil_analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
            patterns = no_hil_results_class.get_MNE_patterns(None, None, subject)
            all_patterns.append(patterns)

            # Decoding
            subj_decoding_df = analysis_class.run_decoding(None, subject, is_generalizing=False, use_cache=True)
            all_decoding_scores.append(subj_decoding_df)

            # Generalization
            if do_generalize:
                subj_generalization_df = analysis_class.run_decoding(None, subject, is_generalizing=True, use_cache=True)
                all_generalization_scores.append(subj_generalization_df)

            # del epochs
            # gc.collect()

            if len(all_decoding_scores) == len(cur_conf.subjects):
                # Similarity
                cov_patterns.append(np.array(all_patterns)) #NO avg patterns accros subjects for each condition

                # Decoding
                full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
                cov_dfs.append(full_decoding_df)

                # Generalization
                if do_generalize:
                    full_generalization_df = pd.concat(all_generalization_scores, ignore_index=True)
                    cov_g_dfs.append(full_generalization_df)

        del all_decoding_scores
        del all_generalization_scores
        del data_loader
        del analysis_class
        del results_class
        gc.collect()


# Averaging both overt and covert DFs into one res DF for each:
def average_score_dfs(df_list, new_condition_label):
    combined_df = pd.concat(df_list, ignore_index=True)
    
    # working for ['subject', 'time'] or ['subject', 'time', 'freq']
    group_cols = [col for col in combined_df.columns if col not in ['score', 'condition']]
    
    avg_df = combined_df.groupby(group_cols, as_index=False)['score'].mean()
    
    avg_df['condition'] = new_condition_label
    
    return avg_df

print(f"Overt Average Shape: {np.asarray(ove_patterns).shape}")

sep_subj_ove_patterns = np.asarray(ove_patterns).mean(axis=0) # just avg 6 conditions
ove_avg_patterns = sep_subj_ove_patterns.mean(axis=0) # Average 6 condition pairs AND subjects
if do_cove:
    sep_subj_cov_patterns = np.asarray(cov_patterns).mean(axis=0)
    cov_avg_patterns = np.asarray(sep_subj_cov_patterns).mean(axis=0)

ove_avg_dfs = average_score_dfs(ove_dfs, new_condition_label="Overt_AVG")
if do_cove: cov_avg_dfs = average_score_dfs(cov_dfs, new_condition_label="Covert_AVG")

if do_generalize:
    ove_g_avg_dfs = average_score_dfs(ove_g_dfs, new_condition_label="Overt_AVG")
    if do_cove: cov_g_avg_dfs = average_score_dfs(cov_g_dfs, new_condition_label="Covert_AVG")

print(f"Overt Average Shape: {ove_avg_dfs.shape}")
if do_cove:
    print(f"Covert Average Shape: {cov_avg_dfs.shape}")

# Display figures
ove_cfg = copy.deepcopy(base_config)
ove_cfg.test_condition = "PUDLR"
ove_cfg.recompute(dir_override=f"{res_folder_override}/PUDLR_{base_config.test_type}")
print(ove_cfg.results_path)
results_class = ResultsHandler(ove_cfg)
if ove_cfg.test_type == "TFR_SEP":
    unique_freqs = ove_avg_dfs["freq"].unique()
    for i, freq in enumerate(unique_freqs):
        cosin_matrixes = []
        for subj in range(np.asarray(sep_subj_ove_patterns).shape[0]):
            cosine_matrix = results_class.get_cosine_similarity_matrix(sep_subj_ove_patterns[subj, i, :])
            cosin_matrixes.append(cosine_matrix)
        
        all_co_matrixes = np.asarray(cosin_matrixes)
        p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
        results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"cosine_similarity_{freq}", p_values=p_values, chance_level=0.0)

        freq_df = ove_avg_dfs[ove_avg_dfs["freq"] == freq]
        times, sig_clusters = results_class.get_decoding_time_significant_mask(freq_df, significance_level=0.05, chance_level=0.5)
        results_class.plot_scores_over_time(freq_df, sig_clusters=sig_clusters, freq_label=f"{freq}", chance_level=0.5)
        results_class.plot_MNE_patterns(ove_avg_patterns[:,i,:], epochs, f"{freq}", clusters_and_pvals=sig_clusters, no_shape_standarization=True)
        if do_generalize:
            freq_generalization_df = ove_g_avg_dfs[ove_g_avg_dfs["freq"] == freq]
            p_values = results_class.get_generalization_p_values(freq_generalization_df, chance_level=0.5)
            results_class.plot_generalization_results(freq_generalization_df, p_values=p_values, freq_label=f"{freq}", chance_level=0.5)
    
    # avg for all frequencies
    avg_dec_df = ove_avg_dfs.groupby(["subject", "time", "condition"], as_index=False)["score"].mean()
    times, sig_clusters_avg = results_class.get_decoding_time_significant_mask(avg_dec_df, significance_level=0.05, chance_level=0.5)
    results_class.plot_scores_over_time(avg_dec_df, sig_clusters=sig_clusters_avg, freq_label="AVG_TFR", chance_level=0.5)

    if do_generalize:
        avg_gen_df = ove_g_avg_dfs.groupby(["subject", "train_time", "test_time"], as_index=False)["score"].mean()
        p_values_avg = results_class.get_generalization_p_values(avg_gen_df, chance_level=0.5)
        results_class.plot_generalization_results(avg_gen_df, p_values=p_values_avg, freq_label="AVG_TFR", chance_level=0.5)

else:
    times, sig_clusters = results_class.get_decoding_time_significant_mask(ove_avg_dfs, significance_level=0.05, chance_level=0.5)
    results_class.plot_scores_over_time(ove_avg_dfs, sig_clusters=sig_clusters, chance_level=0.5)
    results_class.plot_MNE_patterns(ove_avg_patterns, epochs, "AVG", clusters_and_pvals=sig_clusters, no_shape_standarization=True)

    cosin_matrixes = []
    for subj in range(np.asarray(sep_subj_ove_patterns).shape[0]):
        cosine_matrix = results_class.get_cosine_similarity_matrix(sep_subj_ove_patterns[subj, :])
        cosin_matrixes.append(cosine_matrix)
    
    all_co_matrixes = np.asarray(cosin_matrixes)
    p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
    results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"cosine_similarity", p_values=p_values, chance_level=0.0)

    if do_generalize:
        p_values = results_class.get_generalization_p_values(ove_g_avg_dfs, chance_level=0.5)
        results_class.plot_generalization_results(ove_g_avg_dfs, p_values=p_values, chance_level=0.5)

if do_cove:
    cov_cfg = copy.deepcopy(base_config)
    cov_cfg.test_condition = "IUDLR"
    cov_cfg.recompute(dir_override=f"{res_folder_override}/IUDLR_{base_config.test_type}")
    print(cov_cfg.results_path)
    results_class = ResultsHandler(cov_cfg)
    if cov_cfg.test_type == "TFR_SEP":
        unique_freqs = cov_avg_dfs["freq"].unique()
        for i, freq in enumerate(unique_freqs):
            cosin_matrixes = []
            for subj in range(np.asarray(sep_subj_cov_patterns).shape[0]):
                cosine_matrix = results_class.get_cosine_similarity_matrix(sep_subj_cov_patterns[subj, i, :])
                cosin_matrixes.append(cosine_matrix)
            
            all_co_matrixes = np.asarray(cosin_matrixes)
            p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
            results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"cosine_similarity_{freq}", p_values=p_values, chance_level=0.0)

            freq_df = cov_avg_dfs[cov_avg_dfs["freq"] == freq]
            times, sig_clusters = results_class.get_decoding_time_significant_mask(freq_df, significance_level=0.05, chance_level=0.5)
            results_class.plot_scores_over_time(freq_df, sig_clusters=sig_clusters, freq_label=f"{freq}", chance_level=0.5)
            results_class.plot_MNE_patterns(cov_avg_patterns[:,i,:], epochs, f"{freq}", clusters_and_pvals=sig_clusters, no_shape_standarization=True)
            if do_generalize:
                freq_generalization_df = cov_g_avg_dfs[cov_g_avg_dfs["freq"] == freq]
                p_values = results_class.get_generalization_p_values(freq_generalization_df, chance_level=0.5)
                results_class.plot_generalization_results(freq_generalization_df, p_values=p_values, freq_label=f"{freq}", chance_level=0.5)
        
        # avg for all frequencies
        avg_dec_df = cov_avg_dfs.groupby(["subject", "time", "condition"], as_index=False)["score"].mean()
        times, sig_clusters_avg = results_class.get_decoding_time_significant_mask(avg_dec_df, significance_level=0.05, chance_level=0.5)
        results_class.plot_scores_over_time(avg_dec_df, sig_clusters=sig_clusters_avg, freq_label="AVG_TFR", chance_level=0.5)

        if do_generalize:
            avg_gen_df = cov_g_avg_dfs.groupby(["subject", "train_time", "test_time"], as_index=False)["score"].mean()
            p_values_avg = results_class.get_generalization_p_values(avg_gen_df, chance_level=0.5)
            results_class.plot_generalization_results(avg_gen_df, p_values=p_values_avg, freq_label="AVG_TFR", chance_level=0.5)

    else:
        times, sig_clusters = results_class.get_decoding_time_significant_mask(cov_avg_dfs, significance_level=0.05, chance_level=0.5)
        results_class.plot_scores_over_time(cov_avg_dfs, sig_clusters=sig_clusters, chance_level=0.5)
        results_class.plot_MNE_patterns(cov_avg_patterns, epochs, "AVG", clusters_and_pvals=sig_clusters, no_shape_standarization=True)

        cosin_matrixes = []
        for subj in range(np.asarray(sep_subj_cov_patterns).shape[0]):
            cosine_matrix = results_class.get_cosine_similarity_matrix(sep_subj_cov_patterns[subj, :])
            cosin_matrixes.append(cosine_matrix)
        
        all_co_matrixes = np.asarray(cosin_matrixes)
        p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
        results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"cosine_similarity", p_values=p_values, chance_level=0.0)


        if do_generalize:
            p_values = results_class.get_generalization_p_values(cov_g_avg_dfs, chance_level=0.5)
            results_class.plot_generalization_results(cov_g_avg_dfs, p_values=p_values, chance_level=0.5)


# Cross-cond cosine similarity matrix:
cov_cfg = copy.deepcopy(base_config)
cov_cfg.test_condition = "IUDLR"
cov_cfg.recompute(dir_override=f"{res_folder_override}/IUDLR_{base_config.test_type}")
print(cov_cfg.results_path)
results_class = ResultsHandler(cov_cfg)
if cov_cfg.test_type == "TFR_SEP":
    unique_freqs = cov_avg_dfs["freq"].unique()
    for i, freq in enumerate(unique_freqs):
        cosin_matrixes = []
        for subj in range(np.asarray(sep_subj_cov_patterns).shape[0]):
            cosine_matrix = results_class.get_cosine_similarity_matrix_double_pattern(sep_subj_ove_patterns[subj, i, :], sep_subj_cov_patterns[subj, i, :])
            cosin_matrixes.append(cosine_matrix)
        
        all_co_matrixes = np.asarray(cosin_matrixes)
        p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
        results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"CC_cosine_similarity_{freq}", p_values=p_values, chance_level=0.0)

else:
    cosin_matrixes = []
    for subj in range(np.asarray(sep_subj_cov_patterns).shape[0]):
        cosine_matrix = results_class.get_cosine_similarity_matrix_double_pattern(sep_subj_ove_patterns[subj, :], sep_subj_cov_patterns[subj, :])
        cosin_matrixes.append(cosine_matrix)
    
    all_co_matrixes = np.asarray(cosin_matrixes)
    p_values = results_class._p_values_for_3D_array(all_co_matrixes, chance_level=0.0)
    results_class.plot_similarity_matrix(np.mean(all_co_matrixes, axis=0), epochs.times, "AVG", name=f"CC_cosine_similarity", p_values=p_values, chance_level=0.0)
