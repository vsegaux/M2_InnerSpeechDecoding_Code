from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from script_handlers.validation import validate_analysis_inputs, raise_if_missing
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

RES_PREFIX = "./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/"

def plt_corr_over_time(corr_in_time, times):
    fig, ax = plt.subplots(1, figsize=(12, 6))
    
    ax.axhline(y=0.0, color="k", ls="--", label="Chance level")
    ax.axvline(x=cfg.stim_onset, color="k", ls="-") 
    ax.axvline(x=cfg.stim_offset, color="k", ls="-") 
    ax.axvspan(cfg.stim_onset, cfg.stim_offset, alpha=0.1, color="black")

    df = pd.DataFrame({
        "subject": np.repeat(np.arange(10), len(times)),
        "time": np.tile(times, 10),
        "score": corr_in_time.flatten()
        })
    
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(
        data=df, 
        x="time", 
        y="score", 
        ax=ax,
        color="#d62728",
        lw=1,
        estimator="mean", 
        errorbar=("ci", 95),
        n_boot=1000,
        label="Ov.-Cov. correlation"
    )

    ax.axvspan(0.0, 0.5, color="gray", alpha=0.15, label="Cue Interval")
    ax.axhline(0.0, linestyle="--", color="black", label="Chance Level")

    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Spearman Correlation", fontsize=12)
    ax.set_title("Ov.-Cov. correlation", fontsize=14)
    ax.set_ylim(-1.0, 1.0)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.6)

    
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), title="Pairs")
    plt.tight_layout()

    if cfg.save_fig:
        plt.savefig(f"{RES_PREFIX}I_P_Corr_Over_Time.png", dpi=200, bbox_inches='tight')
    else:
        plt.show()
        
    plt.close()

def build_rdm_from_vectors(subj_scores, title_prefix):
    rdm = np.zeros((4,4, len(subj_scores[f"{title_prefix}UD"])), dtype=float)
    rdm[0, 1] = subj_scores[f"{title_prefix}UD"]
    rdm[1, 0] = subj_scores[f"{title_prefix}UD"]
    rdm[0, 3] = subj_scores[f"{title_prefix}UL"]
    rdm[3, 0] = subj_scores[f"{title_prefix}UL"]
    rdm[0, 2] = subj_scores[f"{title_prefix}UR"]
    rdm[2, 0] = subj_scores[f"{title_prefix}UR"]
    rdm[1, 3] = subj_scores[f"{title_prefix}DL"]
    rdm[3, 1] = subj_scores[f"{title_prefix}DL"]
    rdm[1, 2] = subj_scores[f"{title_prefix}DR"]
    rdm[2, 1] = subj_scores[f"{title_prefix}DR"]
    rdm[2, 3] = subj_scores[f"{title_prefix}LR"]
    rdm[3, 2] = subj_scores[f"{title_prefix}LR"]
    return rdm

def plot_rdm(rdm, times, words=None, title=None):
    if words is None:
        words = ["arriba (U)", "abajo (D)", "derecha (R)", "izquierda (L)"]

    # rmd.shape = (4, 4, n_times)
    bin_size = 0.1 # 100 ms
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
                avg_rdm = np.mean(rdm[:, :, mask], axis=2)
                binned_rdms.append(avg_rdm)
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
            annot_kws={"size": 8}, # Reduced text size so 4x4 numbers fit in a grid
            cmap="viridis",
            square=True,
            vmin=vmin,
            vmax=vmax,
            cbar=False # Turn off individual colorbars
        )
        ax.set_title(label, pad=10)
    # to hide unused plots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.03, pad=0.02, aspect=30)
    cbar.set_label("Dissimilarity", size=12)

    safe_title = title.lower().replace(' ', '_') if title else "rdm"
    fig.savefig(f"{RES_PREFIX}{cfg.test_type}_{safe_title}.png", dpi=200, bbox_inches='tight')

def plt_decoding_pairs(pairs_dict, times, cfg, title_prefix="P"):
    # pairs_vect contains the base pairs
    pairs_vect = ["UD", "UL", "UR", "DL", "DR", "LR"]

    def _plot_and_save(scores_dict, plot_title, filename_suffix):
        fig, ax = plt.subplots(1, figsize=(12, 6))
        
        ax.axhline(y=0.5, color="k", ls="--", label="Chance level (0.5)")
        ax.axvline(x=cfg.stim_onset, color="k", ls="-") 
        ax.axvline(x=cfg.stim_offset, color="k", ls="-") 
        ax.axvspan(cfg.stim_onset, cfg.stim_offset, alpha=0.1, color="black")

        all_scores = []
        for conditionned_pair, scores in scores_dict.items():
            ax.plot(times, scores, label=conditionned_pair, lw=1.5, alpha=0.7)
            all_scores.append(scores)
        
        if all_scores:
            all_scores_matrix = np.array(all_scores)
            grand_average = np.mean(all_scores_matrix, axis=0)
            ax.plot(times, grand_average, label="Average (All Pairs)", color="black", lw=3, zorder=10)

        ax.set_title(plot_title, size=12, weight=700)
        ax.set_xlabel("Time (s)", size=12)
        ax.set_ylabel("Decoding accuracy (AUC)", size=12)
        
        plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), title="Pairs")
        plt.tight_layout()

        if cfg.save_fig:
            fig.savefig(f"{RES_PREFIX}{cfg.test_type}_decoding_acc_{title_prefix.lower()}_{filename_suffix}.png", dpi=200, bbox_inches='tight')
        else:
            plt.show()
            
        plt.close()

    first_pair = f"{title_prefix}{pairs_vect[0]}"
    subjects = pairs_dict[first_pair]['subject'].unique()

    for subject in subjects:
        subj_scores = {}
        for pair in pairs_vect:
            conditionned_pair = f"{title_prefix}{pair}"
            df = pairs_dict[conditionned_pair]
            
            df_subj = df[df['subject'] == subject]
            
            subj_scores[conditionned_pair] = df_subj['score'].values
            
        subj_rdm = build_rdm_from_vectors(subj_scores, title_prefix)
        title = f"Pairwise Decoding Accuracy ({title_prefix} Speech) - Subject {subject}"
        plot_rdm(subj_rdm, times, title=f"{cfg.test_type} RDM {title_prefix} S{subject}")
        _plot_and_save(subj_scores, title, f"S{subject}")

    group_scores = {}
    for pair in pairs_vect:
        conditionned_pair = f"{title_prefix}{pair}"
        df = pairs_dict[conditionned_pair]
        
        # Group by time across ALL subjects
        group_scores[conditionned_pair] = df.groupby('time')['score'].mean().values

    group_title = f"Pairwise Decoding Accuracy Over Time ({title_prefix} Speech) - Group"
    _plot_and_save(group_scores, group_title, "GROUP")

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

for idx, cfg in enumerate(configs):
    missing = validate_analysis_inputs(cfg)
    try:
        raise_if_missing(missing, f"grid_search config #{idx}")
    except Exception as e:
        print(f"[WARN] Validation issue for config #{idx}: {e}")

# only diff in config is the test condition, to go through all the possible pairs, in inner and pronounced speech.
# pair_dict = {}
# times = None
# for run_idx, cfg in enumerate(tqdm(configs, desc="Decoding from various configurations")):
#     tqdm.write(f"Processing for {cfg.test_condition} ...")

#     data_loader = EEGDataLoader(cfg)
#     analysis_class = AnalysisHandler(cfg)
#     results_class = ResultsHandler(cfg)

#     all_subj_data = []
#     for subject in tqdm(cfg.subjects, desc=f"Subject processing", leave=False):
#         subj_mean_score = analysis_class.load_decoding_results(subject)
#         if subj_mean_score is None:
#             epochs = data_loader.load_subject_epochs(subject, force_compute=True)
#             subj_mean_score = analysis_class.run_decoding(epochs, subject)
#             times = None if epochs is None else (epochs[0].times if isinstance(epochs, list) else epochs.times)
#             subj_df = analysis_class.format_results(subj_mean_score, times, subject)
#             all_subj_data.append(subj_df)

#             del epochs
#             gc.collect()
#         else:
#             if times is None:
#                 epochs = data_loader.load_subject_epochs(subject, force_compute=True)
#                 times = epochs.times
#             subj_df = analysis_class.format_results(subj_mean_score, times, subject)
#             all_subj_data.append(subj_df)

#         if len(all_subj_data) == 10:
#             cur_pair_df = pd.concat(all_subj_data, ignore_index=True)
#             results_class.plot_group_results(cur_pair_df)
#             # metrics = results_class.compute_metrics(cur_pair_df)
#             pair_dict[f"{cfg.test_condition}"] = cur_pair_df
#             # cur_pair_df => (time, score, subject, condition)
#     del all_subj_data
#     del data_loader
#     del analysis_class
#     del results_class
#     gc.collect()


import pickle 

# with open(f"{RES_PREFIX}{configs[-1].test_type}_pair_dict.pkl", 'wb') as f:
#     pickle.dump(pair_dict, f)
        
with open(f"{RES_PREFIX}{configs[-1].test_type}_pair_dict.pkl", 'rb') as f:
    loaded_dict = pickle.load(f)
# pair dict contains a DF for each test condition:
# pair_dict["PUD"] -> (time, score, subject, "PUD")
# https://github.com/siyingxie/VCR_infant
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

def compute_rsa_matrices(pair_dict):
    ref_df = pair_dict["PUD"]
    times = np.sort(ref_df["time"].unique())
    subjects = np.sort(ref_df["subject"].unique())
    
    n_times = len(times)
    n_subs = len(subjects)
    
    inner_pairs = ["IUD", "IUL", "IUR", "IDL", "IDR", "ILR"]
    pron_pairs = ["PUD", "PUL", "PUR", "PDL", "PDR", "PLR"]
    
    vect_inner_subj = np.zeros((n_subs, len(inner_pairs), n_times))
    vect_pron_subj = np.zeros((n_subs, len(pron_pairs), n_times))
    
    for i, pair in enumerate(inner_pairs):
        for s_idx, subj in enumerate(subjects):
            subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
            vect_inner_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values
        
    for i, pair in enumerate(pron_pairs):
        for s_idx, subj in enumerate(subjects):
            subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
            vect_pron_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values

    rsa_res_mat = np.full((n_subs, n_times, n_times), np.nan)
    rsa_pval_mat = np.full((n_subs, n_times, n_times), np.nan)
        
    for s_idx in tqdm(range(n_subs), leave=False):
        for t_inner in tqdm(range(n_times), leave=False):
            vect_infant = vect_inner_subj[s_idx, :, t_inner]
            
            for t_pron in tqdm(range(n_times), leave=False):
                vect_adult = vect_pron_subj[s_idx, :, t_pron]
                spear_res = spearmanr(vect_infant, vect_adult)
                rsa_res_mat[s_idx, t_inner, t_pron] = spear_res[0]
                rsa_pval_mat[s_idx, t_inner, t_pron] = spear_res[1]
                # print(f"Subject {s_idx}, Time Inner {t_inner}, Time Pronounced {t_pron}: {spear_res}")
                # input()
    
    return rsa_res_mat, rsa_pval_mat, times

def rsa_plot(rsa_res_mat, results_class: ResultsHandler, times):
    print(np.array(rsa_res_mat).shape)
    chance = 0.0

    x_ticks_extent = times[[0, -1, 0, -1]]

    if len(np.array(rsa_res_mat).shape) == 3:
        p_values = results_class.stats(np.array(rsa_res_mat) - chance)
        # Averaging over subjects
        avg_rsa = np.mean(rsa_res_mat, axis=0)
    else:
        p_values = None
        avg_rsa = rsa_res_mat

    print(np.array(avg_rsa).shape)

    acc_min, acc_max = np.min(avg_rsa), np.max(avg_rsa)
    print("Scores min and max:", acc_min, acc_max)
    max_range = max(np.abs(acc_min - chance), np.abs(acc_max - chance))
    
    clim = (chance - max_range, chance + max_range)

    # Plot mean effect size, and cluster corrected significant time points
    fig, ax = plt.subplots(1, figsize=[12, 9])
    im = ax.imshow(
        avg_rsa,
        interpolation="lanczos",
        origin="lower",
        extent=x_ticks_extent,
        cmap="RdBu_r",
        vmin=clim[0],
        vmax=clim[1]
    )
    ax.set_xlabel('Time-Pronounced (s)')
    ax.set_ylabel('Time Inner (s)')
    ax.set_title("Time generalization Spearman's R matrix")
    # ax.set_xticks([])
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Spearman's R")

    if p_values is not None:
        significant_mask = p_values < .05
        ax.contour(times, times, significant_mask)

    plt.tight_layout()
    return fig

def correlate_decoding_pairs(loaded_dict, times):
    ref_df = loaded_dict["PUD"]
    subjects = np.sort(ref_df["subject"].unique())
    
    n_times = len(times)
    n_subs = len(subjects)
    
    inner_pairs = ["IUD", "IUL", "IUR", "IDL", "IDR", "ILR"]
    pron_pairs = ["PUD", "PUL", "PUR", "PDL", "PDR", "PLR"]
    
    vect_inner_subj = np.zeros((n_subs, len(inner_pairs), n_times))
    vect_pron_subj = np.zeros((n_subs, len(pron_pairs), n_times))
    
    for i, pair in enumerate(inner_pairs):
        for s_idx, subj in enumerate(subjects):
            subj_data = loaded_dict[pair][loaded_dict[pair]["subject"] == subj]
            vect_inner_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values
        
    for i, pair in enumerate(pron_pairs):
        for s_idx, subj in enumerate(subjects):
            subj_data = loaded_dict[pair][loaded_dict[pair]["subject"] == subj]
            vect_pron_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values

    corr_in_time = np.full((n_subs, n_times), np.nan)
    pval_in_time = np.full((n_subs, n_times), np.nan)
        
    for s_idx in tqdm(range(n_subs), leave=False):
        for t in tqdm(range(n_times), leave=False):
            cur_vect_inner = vect_inner_subj[s_idx, :, t]
            cur_vect_pron = vect_pron_subj[s_idx, :, t]
            spear_res = spearmanr(cur_vect_inner, cur_vect_pron)
            corr_in_time[s_idx, t] = spear_res[0]
            pval_in_time[s_idx, t] = spear_res[1]
        # print(corr_in_time[s_idx, :])
        # input()
    
    return corr_in_time, pval_in_time, times

# rsa_res_mat, rsa_pval_mat, times = compute_rsa_matrices(loaded_dict)
# with open(f"{RES_PREFIX}{configs[-1].test_type}_rsa_results.pkl", 'wb') as f:
#     pickle.dump((rsa_res_mat, rsa_pval_mat, times), f)

with open(f"{RES_PREFIX}{configs[-1].test_type}_rsa_results.pkl", 'rb') as f:
    rsa_res_mat, rsa_pval_mat, times = pickle.load(f)

# results_class = ResultsHandler(configs[-1])

# for subject_id in configs[-1].subjects:
#     fig = rsa_plot(rsa_res_mat[subject_id - 1], results_class, times)
#     fig.savefig(f"{RES_PREFIX}S{subject_id}_{configs[-1].test_type}_rsa_matrix.png", dpi=200)


# fig = rsa_plot(rsa_res_mat, results_class, times)
# fig.savefig(f"{RES_PREFIX}GROUP_{configs[-1].test_type}_rsa_matrix.png", dpi=200)

print("Plotting decoding pairs...")
plt_decoding_pairs(loaded_dict, times, configs[-1], "P")
plt_decoding_pairs(loaded_dict, times, configs[-1], "I")

# corr_in_time, pval_in_time, times = correlate_decoding_pairs(loaded_dict, times)

# plt_corr_over_time(corr_in_time, times)








# print(loaded_dict["PUD"])
# p_ud_score = loaded_dict["PUD"].groupby("time")["score"]
# p_ul_score = loaded_dict["PUL"].groupby("time")["score"]
# p_ur_score = loaded_dict["PUR"].groupby("time")["score"]
# p_dl_score = loaded_dict["PDL"].groupby("time")["score"]
# p_dr_score = loaded_dict["PDR"].groupby("time")["score"]
# p_lr_score = loaded_dict["PLR"].groupby("time")["score"]

# i_ud_score = loaded_dict["IUD"].groupby("time")["score"]
# i_ul_score = loaded_dict["IUL"].groupby("time")["score"]
# i_ur_score = loaded_dict["IUR"].groupby("time")["score"]
# i_dl_score = loaded_dict["IDL"].groupby("time")["score"]
# i_dr_score = loaded_dict["IDR"].groupby("time")["score"]
# i_lr_score = loaded_dict["ILR"].groupby("time")["score"]


# np.save(f"{RES_PREFIX}{configs[-1].test_type}_p_matrix.npy", p_matrix)
# np.save(f"{RES_PREFIX}{configs[-1].test_type}_i_matrix.npy", i_matrix)

# #        Up, Down, Left, Right
# # Up     0,0  0,1   0,2  0,3
# # Down   1,0  1,1   1,2  1,3
# # Left   2,0  2,1   2,2  2,3
# # Right  3,0  3,1   3,2  3,3
# p_matrix = np.ones((4,4, len(p_ud_score)))
# p_matrix[0, 1] = p_ud_score.values
# p_matrix[0, 2] = p_ul_score.values
# p_matrix[0, 3] = p_ur_score.values
# p_matrix[1, 0] = p_ud_score.values
# p_matrix[1, 2] = p_dl_score.values
# p_matrix[1, 3] = p_dr_score.values
# p_matrix[2, 0] = p_ul_score.values
# p_matrix[2, 1] = p_dl_score.values
# p_matrix[2, 3] = p_lr_score.values
# p_matrix[3, 0] = p_ur_score.values
# p_matrix[3, 1] = p_dr_score.values
# p_matrix[3, 2] = p_lr_score.values

# i_matrix = np.ones((4,4, len(i_ud_score)))
# i_matrix[0, 1] = i_ud_score.values
# i_matrix[0, 2] = i_ul_score.values
# i_matrix[0, 3] = i_ur_score.values
# i_matrix[1, 0] = i_ud_score.values
# i_matrix[1, 2] = i_dl_score.values
# i_matrix[1, 3] = i_dr_score.values
# i_matrix[2, 0] = i_ul_score.values
# i_matrix[2, 1] = i_dl_score.values
# i_matrix[2, 3] = i_lr_score.values
# i_matrix[3, 0] = i_ur_score.values
# i_matrix[3, 1] = i_dr_score.values
# i_matrix[3, 2] = i_lr_score.values

# np.save(f"{RES_PREFIX}{configs[-1].test_type}_p_matrix.npy", p_matrix)
# np.save(f"{RES_PREFIX}{configs[-1].test_type}_i_matrix.npy", i_matrix)
# print(f"i_matrix shape: {i_matrix.shape}")

# time_array = p_ud_score.index.values
# plot_matrix_pairs(p_matrix, time_array, configs[-1], title_prefix="Pronounced")
# plot_matrix_pairs(i_matrix, time_array, configs[-1], title_prefix="Inner")


