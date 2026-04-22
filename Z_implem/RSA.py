from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.rdm import RDMHandler
from handlers.analysis import AnalysisHandler
import copy
from tqdm import tqdm
import argparse
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

# computing/loading 'reference' RDMs
rdm_handler = RDMHandler(configs[0]) # Dirty hack, but saving them in a 'common' repository in the results folder
ref_rdms = rdm_handler.get_reference_RDMs()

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
for subject in tqdm(covert_cfg.subjects, desc="Subject", leave=False):
    c_epochs = covert_data_class.load_subject_epochs(subject, force_compute=True)
    o_epochs = overt_data_class.load_subject_epochs(subject, force_compute=True)
    times = c_epochs.times

    covert_rdms = rdm_handler.compute_epochs_rdms(c_epochs, subject, covert_cfg.test_condition)
    overt_rdms = rdm_handler.compute_epochs_rdms(o_epochs, subject, overt_cfg.test_condition)
    all_subj_covert_rdms.append(covert_rdms)
    all_subj_overt_rdms.append(overt_rdms)

eeg_covert_rdms = np.asarray(all_subj_covert_rdms)
eeg_overt_rdms = np.asarray(all_subj_overt_rdms)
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
# X_rdms = (n_subject, 4, 4, n_times)

#################################################################################################################
#################################################################################################################
#################################################################################################################

# Comparing decoding RDMs
ref_labels = ["Orthographic", "Semantic", "Axis", "Phonological"]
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
        cur_dec_covert_rdms = decoding_covert_rdms[subject_idx]
        cur_dec_overt_rdms = decoding_overt_rdms[subject_idx]
        cur_eeg_covert_rdms = eeg_covert_rdms[subject_idx]
        cur_eeg_overt_rdms = eeg_overt_rdms[subject_idx]

        # RSA for Decoding RDMs
        covert_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_covert_rdms, ref_rdm, metric='spearman')
        dec_covert_subj_scores.append(pd.DataFrame({"time": times, "score": covert_vs_ref_scores, "subject": subject_idx}))
        overt_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_dec_overt_rdms, ref_rdm, metric='spearman')
        dec_overt_subj_scores.append(pd.DataFrame({"time": times, "score": overt_vs_ref_scores, "subject": subject_idx}))
        # RSA for EEG RDMs
        eeg_covert_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_covert_rdms, ref_rdm, metric='spearman')
        eeg_covert_subj_scores.append(pd.DataFrame({"time": times, "score": eeg_covert_vs_ref_scores, "subject": subject_idx}))
        eeg_overt_vs_ref_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_overt_rdms, ref_rdm, metric='spearman')
        eeg_overt_subj_scores.append(pd.DataFrame({"time": times, "score": eeg_overt_vs_ref_scores, "subject": subject_idx}))

    dec_covert_comparison_dfs.append(pd.concat(dec_covert_subj_scores, ignore_index=True))
    dec_overt_comparison_dfs.append(pd.concat(dec_overt_subj_scores, ignore_index=True))
    eeg_covert_comparison_dfs.append(pd.concat(eeg_covert_subj_scores, ignore_index=True))
    eeg_overt_comparison_dfs.append(pd.concat(eeg_overt_subj_scores, ignore_index=True))


#################################################################################################################
#################################################################################################################
#################################################################################################################

# Comparing Overt VS Covert
all_eeg_covert_overt_scores = []
all_dec_covert_overt_scores = []
for subject_idx, _ in enumerate(tqdm(configs[0].subjects, desc="Subject", leave=False)):
    cur_dec_covert_rdms = decoding_covert_rdms[subject_idx]
    cur_dec_overt_rdms = decoding_overt_rdms[subject_idx]
    cur_eeg_covert_rdms = eeg_covert_rdms[subject_idx]
    cur_eeg_overt_rdms = eeg_overt_rdms[subject_idx]

    eeg_covert_overt_scores = rdm_handler.compute_rsa_timecourse(cur_eeg_covert_rdms, cur_eeg_overt_rdms, metric='spearman')
    all_eeg_covert_overt_scores.append(pd.DataFrame({"time": times, "score": eeg_covert_overt_scores, "subject": subject_idx}))
    dec_covert_overt_scores = rdm_handler.compute_rsa_timecourse(cur_dec_covert_rdms, cur_dec_overt_rdms, metric='spearman')
    all_dec_covert_overt_scores.append(pd.DataFrame({"time": times, "score": dec_covert_overt_scores, "subject": subject_idx}))

eeg_covert_overt_df = pd.concat(all_eeg_covert_overt_scores, ignore_index=True)
dec_covert_overt_df = pd.concat(all_dec_covert_overt_scores, ignore_index=True)

#################################################################################################################
#################################################################################################################
#################################################################################################################

print("Saving figures...")

dec_covert_labels = [f"DECODING Covert - {label}" for label in ref_labels]
dec_overt_labels = [f"DECODING Overt - {label}" for label in ref_labels]
rdm_handler.fig_handler.plot_scores(dec_covert_comparison_dfs, dec_covert_labels, chance_level=0.0, metric_name="Decoding Covert RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())
rdm_handler.fig_handler.plot_scores(dec_overt_comparison_dfs, dec_overt_labels, chance_level=0.0, metric_name="Decoding Overt RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())

eeg_covert_labels = [f"EEG Covert - {label}" for label in ref_labels]
eeg_overt_labels = [f"EEG Overt - {label}" for label in ref_labels]
rdm_handler.fig_handler.plot_scores(eeg_covert_comparison_dfs, eeg_covert_labels, chance_level=0.0, metric_name="EEG Covert RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())
rdm_handler.fig_handler.plot_scores(eeg_overt_comparison_dfs, eeg_overt_labels, chance_level=0.0, metric_name="EEG Overt RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())

rdm_handler.fig_handler.plot_scores(eeg_covert_overt_df, "EEG Covert vs Overt", chance_level=0.0, metric_name="EEG Covert vs Overt RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())
rdm_handler.fig_handler.plot_scores(dec_covert_overt_df, "DECODING Covert vs Overt", chance_level=0.0, metric_name="DECODING Covert vs Overt RSA", make_full_title=False, dir_override=rdm_handler.get_res_fig_dir_override())

print("Done.")
