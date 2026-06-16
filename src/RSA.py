from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.rdm import RDMHandler
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import copy
from tqdm import tqdm
import argparse
import pandas as pd
import numpy as np

metric = 'spearman' # 'spearman'

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

# computing/loading 'reference' RDMs
rdm_handler = RDMHandler(configs[0]) # Dirty hack, but saving them in a 'common' repository in the results folder
orthographic_df, phonological_df, semantic_df, axis_df, visual_dfs = rdm_handler.get_reference_RDMs()
print(f"Visual RDMs extracted: {len(visual_dfs)}")
ref_rdms = []
# ref_rdms.append(orthographic_df)
# ref_rdms.append(semantic_df)
# ref_rdms.append(axis_df)
# ref_rdms.append(phonological_df)
for i, visual_df in enumerate(visual_dfs):
    ref_rdms.append(visual_df)
print(f"Reference RDMs (flattened): {len(ref_rdms)}")

ref_labels = [ "Visual_V1", "Visual_V2", "Visual_V4", "Visual_IT", "Visual_decoder"]
# ref_labels = ["Orthographic", "Semantic", "Axis", "Phonological"]#, "Visual_IT", "Visual_decoder"]


# triu_indices = np.triu_indices_from(semantic_df.to_numpy(dtype=float), k=1)
# sem_flat = semantic_df.to_numpy(dtype=float)[triu_indices]
# vis_flat = visual_dfs[-1].to_numpy(dtype=float)[triu_indices]
# from scipy.stats import spearmanr
# correlation, p_value = spearmanr(sem_flat, vis_flat)

# print(f"Spearman correlation between Semantic and Visual Decoder RDMs: rho = {correlation:.4f} (p = {p_value:.4e})")
# print(f"Semantic upper triangle values: {sem_flat}")
# print(f"Visual upper triangle values: {vis_flat}")

#################################################################################################################
#################################################################################################################
#################################################################################################################
print("Loading EEG data...")
covert_cfg = copy.deepcopy(configs[0])
covert_cfg.test_condition = "IUDLR"
overt_cfg = copy.deepcopy(configs[0])
overt_cfg.test_condition = "PUDLR"

covert_data_class = NietoDataLoader(covert_cfg)
overt_data_class = NietoDataLoader(overt_cfg)

all_subj_covert_rdms = []
all_subj_overt_rdms = []
# for subject in tqdm(covert_cfg.subjects, desc="Subject", leave=False):
#     c_epochs = covert_data_class.load_subject_epochs(subject, force_compute=True)
#     o_epochs = overt_data_class.load_subject_epochs(subject, force_compute=True)
#     times = c_epochs.times

#     covert_rdms = rdm_handler.compute_epochs_rdms(c_epochs, subject, covert_cfg.test_condition)
#     overt_rdms = rdm_handler.compute_epochs_rdms(o_epochs, subject, overt_cfg.test_condition)
#     all_subj_covert_rdms.append(covert_rdms)
#     all_subj_overt_rdms.append(overt_rdms)

# eeg_covert_rdms = np.asarray(all_subj_covert_rdms)
# eeg_overt_rdms = np.asarray(all_subj_overt_rdms)
# eeg_X_rdms.shape = (n_subjects, 4, 4, n_times)

#################################################################################################################
#################################################################################################################
#################################################################################################################
pair_dict = {}
times = None
for run_idx, cfg in enumerate(tqdm(configs, desc="Decoding scores formating")):
    # computing/loading 'decoding' RDMs
    data_loader = NietoDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)

    all_subj_df = []
    print(f"Running decoding analysis for {cfg.test_condition}")
    for subject in tqdm(cfg.subjects, desc="Subject", leave=False):
        if times is None:
            epochs = data_loader.load_subject_epochs(subject, force_compute=True)
            times = epochs.times
        # No epochs loading since results should exist already
        subj_decoding_df = analysis_class.run_decoding(None, subject, is_generalizing=False, use_cache=True)
        all_subj_df.append(subj_decoding_df)

    pair_dict[f"{cfg.test_condition}"] = pd.concat(all_subj_df, ignore_index=True)

# pair_dict[condition] => (time, score, subject, condition)
decoding_covert_rdms, decoding_overt_rdms = rdm_handler.build_decoding_rdm(pair_dict)
# X_rdms = (n_subject, (3 freq bands,) 4, 4, n_times)
has_freq = decoding_covert_rdms.ndim == 5

#################################################################################################################
#################################################################################################################
#################################################################################################################

# Comparing decoding RDMs
dec_overt_comparison_dfs = []
dec_covert_comparison_dfs = []
eeg_overt_comparison_dfs = []
eeg_covert_comparison_dfs = []
for idx, ref_rdm in enumerate(tqdm(ref_rdms, desc="Reference RDMs comparison")):
    ref_label = ref_labels[idx]

    dec_covert_subj_scores = []
    dec_overt_subj_scores = []
    eeg_covert_subj_scores = []
    eeg_overt_subj_scores = []
    for subject_idx, _ in enumerate(tqdm(configs[0].subjects, desc="Subject", leave=False)):

        if has_freq:
            for f_idx, (freq, _) in enumerate(configs[0].tfr_freq_bands.items()):
                print(f"Processing frequency band: {freq}")
                # Slice to get (n_words, n_words, n_times) for this specific frequency
                cur_dec_covert_rdms = decoding_covert_rdms[subject_idx, f_idx]
                cur_dec_overt_rdms = decoding_overt_rdms[subject_idx, f_idx]

                # Compute RSA and append for Covert
                covert_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_covert_rdms, ref_rdm, metric=metric)
                dec_covert_subj_scores.append(pd.DataFrame({
                    "time": times, 
                    "score": covert_vs_ref_scores, 
                    "subject": subject_idx, 
                    "freq": freq
                }))
                
                # Compute RSA and append for Overt
                overt_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_overt_rdms, ref_rdm, metric=metric)
                dec_overt_subj_scores.append(pd.DataFrame({
                    "time": times, 
                    "score": overt_vs_ref_scores, 
                    "subject": subject_idx, 
                    "freq": freq
                }))

        else:
            cur_dec_covert_rdms = decoding_covert_rdms[subject_idx]
            cur_dec_overt_rdms = decoding_overt_rdms[subject_idx]
            # cur_eeg_covert_rdms = eeg_covert_rdms[subject_idx]
            # cur_eeg_overt_rdms = eeg_overt_rdms[subject_idx]

            # RSA for Decoding RDMs
            covert_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_covert_rdms, ref_rdm, metric=metric)
            dec_covert_subj_scores.append(pd.DataFrame({"time": times, "score": covert_vs_ref_scores, "subject": subject_idx}))
            overt_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_overt_rdms, ref_rdm, metric=metric)
            dec_overt_subj_scores.append(pd.DataFrame({"time": times, "score": overt_vs_ref_scores, "subject": subject_idx}))
            # RSA for EEG RDMs
            # eeg_covert_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_covert_rdms, ref_rdm, metric=metric)
            # eeg_covert_subj_scores.append(pd.DataFrame({"time": times, "score": eeg_covert_vs_ref_scores, "subject": subject_idx}))
            # eeg_overt_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_overt_rdms, ref_rdm, metric=metric)
            # eeg_overt_subj_scores.append(pd.DataFrame({"time": times, "score": eeg_overt_vs_ref_scores, "subject": subject_idx}))

    dec_covert_comparison_dfs.append(pd.concat(dec_covert_subj_scores, ignore_index=True))
    dec_overt_comparison_dfs.append(pd.concat(dec_overt_subj_scores, ignore_index=True))
    # eeg_covert_comparison_dfs.append(pd.concat(eeg_covert_subj_scores, ignore_index=True))
    # eeg_overt_comparison_dfs.append(pd.concat(eeg_overt_subj_scores, ignore_index=True))


#################################################################################################################
#################################################################################################################
#################################################################################################################

# Comparing Overt VS Covert
# all_eeg_covert_overt_scores = []
# all_dec_covert_overt_scores = []
# for subject_idx, _ in enumerate(tqdm(configs[0].subjects, desc="Subject", leave=False)):
#     cur_dec_covert_rdms = decoding_covert_rdms[subject_idx]
#     cur_dec_overt_rdms = decoding_overt_rdms[subject_idx]
#     # cur_eeg_covert_rdms = eeg_covert_rdms[subject_idx]
#     # cur_eeg_overt_rdms = eeg_overt_rdms[subject_idx]

#     # eeg_covert_overt_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_covert_rdms, cur_eeg_overt_rdms, metric=metric)
#     # all_eeg_covert_overt_scores.append(pd.DataFrame({"time": times, "score": eeg_covert_overt_scores, "subject": subject_idx}))
#     dec_covert_overt_scores = rdm_handler.compute_rsa_timecourse(cur_dec_covert_rdms, cur_dec_overt_rdms, metric=metric)
#     all_dec_covert_overt_scores.append(pd.DataFrame({"time": times, "score": dec_covert_overt_scores, "subject": subject_idx}))

# # eeg_covert_overt_df = pd.concat(all_eeg_covert_overt_scores, ignore_index=True)
# dec_covert_overt_df = pd.concat(all_dec_covert_overt_scores, ignore_index=True)

#################################################################################################################
#################################################################################################################
#################################################################################################################

print("Saving figures...")

dec_covert_labels = [f"Covert - {label}" for label in ref_labels]
dec_overt_labels = [f"Overt - {label}" for label in ref_labels]
covert_r_handler = ResultsHandler(covert_cfg)
overt_r_handler = ResultsHandler(overt_cfg)
if has_freq:
    for f_idx, (freq, _) in enumerate(configs[0].tfr_freq_bands.items()):
        
        freq_covert_dfs = [df[df["freq"] == freq] for df in dec_covert_comparison_dfs]
        freq_overt_dfs = [df[df["freq"] == freq] for df in dec_overt_comparison_dfs]

        cov_sig_clusters = []
        for ref_df in freq_covert_dfs:
            times, clusters = covert_r_handler.get_decoding_time_significant_mask(ref_df, significance_level=0.05, chance_level=0.0)
            cov_sig_clusters.extend(clusters)
        
        ov_sig_clusters = []
        for label, ref_df in enumerate(freq_overt_dfs): 
            times, clusters = overt_r_handler.get_decoding_time_significant_mask(ref_df, significance_level=0.05, chance_level=0.0)
            if len(clusters) > 0:
                print(f"Significant clusters found for frequency {freq} in overt condition. {ref_labels[label]}")
            ov_sig_clusters.extend(clusters)

        rdm_handler.fig_handler.plot_scores(
            freq_covert_dfs, 
            dec_covert_labels, 
            chance_level=0.0, 
            metric_name=f"Decoding Covert RSA ({metric})_{freq}", 
            make_full_title=False, 
            sig_clusters=cov_sig_clusters,
            dir_override=rdm_handler.get_res_fig_dir_override()
        )
        rdm_handler.fig_handler.plot_scores(
            freq_overt_dfs, 
            dec_overt_labels, 
            chance_level=0.0, 
            metric_name=f"Decoding Overt RSA ({metric})_{freq}", 
            make_full_title=False, 
            sig_clusters=ov_sig_clusters,
            dir_override=rdm_handler.get_res_fig_dir_override()
        )
else:

    cov_sig_clusters = []
    for ref_df in dec_covert_comparison_dfs:
        times, clusters = covert_r_handler.get_decoding_time_significant_mask(ref_df, significance_level=0.05, chance_level=0.0)
        cov_sig_clusters.extend(clusters)
    
    ov_sig_clusters = []
    for ref_df in dec_overt_comparison_dfs: 
        times, clusters = overt_r_handler.get_decoding_time_significant_mask(ref_df, significance_level=0.05, chance_level=0.0)
        ov_sig_clusters.extend(clusters)
    rdm_handler.fig_handler.plot_scores(
        dec_covert_comparison_dfs, 
        dec_covert_labels, 
        chance_level=0.0, 
        metric_name=f"Decoding Covert RSA ({metric})", 
        make_full_title=False, 
        sig_clusters=cov_sig_clusters,
        dir_override=rdm_handler.get_res_fig_dir_override()
    )
    
    rdm_handler.fig_handler.plot_scores(
        dec_overt_comparison_dfs, 
        dec_overt_labels, 
        chance_level=0.0, 
        metric_name=f"Decoding Overt RSA ({metric})", 
        make_full_title=False, 
        sig_clusters=ov_sig_clusters,
        dir_override=rdm_handler.get_res_fig_dir_override()
    )

# eeg_covert_labels = [f"EEG Covert - {label}" for label in ref_labels]
# eeg_overt_labels = [f"EEG Overt - {label}" for label in ref_labels]
# rdm_handler.fig_handler.plot_scores(eeg_covert_comparison_dfs, eeg_covert_labels, chance_level=0.0, metric_name=f"EEG Covert RSA ({metric})", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())
# rdm_handler.fig_handler.plot_scores(eeg_overt_comparison_dfs, eeg_overt_labels, chance_level=0.0, metric_name=f"EEG Overt RSA ({metric})", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())

# rdm_handler.fig_handler.plot_scores(eeg_covert_overt_df, "EEG Covert vs Overt", chance_level=0.0, metric_name=f"EEG Covert vs Overt RSA ({metric})", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())
# rdm_handler.fig_handler.plot_scores(dec_covert_overt_df, "DECODING Covert vs Overt", chance_level=0.0, metric_name=f"DECODING Covert vs Overt RSA ({metric})", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())

print("Done.")
