import numpy as np
import argparse
import mne
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
from script_handlers.AlignMCCA import AlignMCCA
from script_handlers.MCCA import MCCATransformer

from sklearn.preprocessing import LabelEncoder
from shared.heterorc.heterorc import time_resolved_decoding_heterorc  

import matplotlib.pyplot as plt

import pickle 

def plot_scores(scores, subject, times, config: Configuration, name):
    peak_idx = int(np.argmax(scores))
    min_idx = int(np.argmin(scores))
    peak_time = float(times[peak_idx])
    print(f"\nSubject {subject}: Peak decoding accuracy: {scores[peak_idx]:.3f} at {peak_time:.3f} s")
    plt.figure(figsize=(8, 4))
    plt.plot(times, scores, color="#d62728", linewidth=2.5, label="Decoding Accuracy")

    # Annotations
    plt.axvspan(0.0, 0.5, color="gray", alpha=0.15, label="Cue Interval")
    plt.axhline((1.0/config.class_per_condition[config.test_condition]), linestyle="--", color="black", label="Chance Level")

    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Decoding Accuracy", fontsize=12)
    plt.title(f"Time-Resolved Decoding: {name}", fontsize=14)
    plt.ylim(scores[min_idx]-0.1, scores[peak_idx]+0.1)
    plt.legend(frameon=False, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{config.results_path}/figures/S{subject}_{name}_decoding_accuracy.png", dpi=200, bbox_inches='tight')
    plt.close()

def decode_from_epochs(epochs, subj_id, analysis_handler, method="logistic"):
    if method == "logistic":
        print("Decoding with logistic regression...")
        scores = analysis_handler.run_decoding(epochs, subj_id, use_cache=False)
    elif method == "HeteroRC":
        print("Decoding with HeteroRC...")
        X = epochs.get_data()
        y = epochs.events[:, -1]
        y = LabelEncoder().fit_transform(y)
        times = epochs.times
        fs = epochs.info['sfreq']
        rc_params = dict(
            n_res=X.shape[1]*15, # smaller for low SNR or few trials; larger for richer dynamics. Recommendation: ~10x n_channels
            fs=fs,
            spectral_radius=0.95, # Recommendation: 0.8–0.99 [less impactful for decoding results]
            input_scaling=0.5, # May influence results. larger for more non-linear dynamics
            bias_scaling=0.5, # May influence results too.
            tau_mode=0.01,
            tau_sigma=0.8,
            tau_min=0.002,
            tau_max=0.08,
            bidirectional=True,
            merge_mode="product",
        )

        # parameters for smoothing decision scores
        FWHM_MS = 25.0  # 25ms
        sigma_points = (FWHM_MS / 2.355 / 1000.0) * fs

        scores = time_resolved_decoding_heterorc(
            X=X, 
            y=y, 
            times=times,
            n_folds=5,
            rc_params=rc_params,
            metric="accuracy",
            rc_seed_mode="fixed",            # Fixes the reservoir initialization seed across folds
            smooth_decisions=True,
            smooth_sigma_points=sigma_points,
            verbose=True,
        )
    else:
        scores = None

    return scores


def apply_mcca_and_decode(cfg : Configuration, n_components: int = 10):

    data_loader = EEGDataLoader(cfg)
    analysis_handler = AnalysisHandler(cfg)

    # mcca_handler = MCCATransformer(n_components_pca=50, n_components_mcca=10, r=0, nested_cv=False)

    all_epochs_orig = []
    X_list = []
    y_list = []
    
    print("Loading data...")
    for subj_id in cfg.subjects:
        epochs = data_loader.load_subject_epochs(subj_id, type="EEG", force_compute=False)
        all_epochs_orig.append(epochs)
        
        X = epochs.get_data() # (n_trials, n_channels, n_times)
        
        # Transposing to (n_trials, n_times, n_channels) as expected by MCCA
        X_transposed = np.transpose(X, (0, 2, 1))
        X_list.append(X_transposed)
        
        y = epochs.events[:, -1]
        y_list.append(y)
        
    # print(f"Fitting MCCA shared space...")
    # aligner = AlignMCCA(n_components=n_components, regs=0.5, pca_var=1)
    # aligner.fit(X_list, y_list)

    # with open(f"{cfg.results_path}/{cfg.test_type}_aligner.pkl", 'wb') as f:
    #     pickle.dump(aligner, f)

    # Transform all subjects into the shared component space
    # Output is: (n_trials, n_times, n_components)
    # X_aligned_list = aligner.transform(X_list)

    # print(f"Fitting MCCA...")
    # Fitting on all subjects is wrong
    # mcca_handler.fit(X_list, y_list)
    # with open(f"{cfg.results_path}/{cfg.test_type}_mcca_transformer.pkl", 'wb') as f:
    #         pickle.dump(mcca_handler, f)

    # X_aligned_list = []
    # for i in range(len(X_list)):
    #     # transform_trials returns (n_trials, n_times, n_components)
    #     X_mcca = mcca_handler.MCCA.transform_trials(X_list[i], subject=i)
    #     X_aligned_list.append(X_mcca)

    # print(f"Transformed data shape: {X_aligned_list[0].shape}")
    
    print("Repackaging into MNE Epochs...")
    
    aligned_epochs_list = []
    all_subj_scores = []
    
    for target_idx, subj_id in enumerate(cfg.subjects):

        X_target = X_list[target_idx]
        y_target = y_list[target_idx]

        leave_one_out_indices = [i for i in range(len(X_list)) if i != target_idx]
        X_group = [X_list[i] for i in leave_one_out_indices]
        y_group = [y_list[i] for i in leave_one_out_indices]

        print(f"Fitting on all but subject {target_idx}")
        transformer = MCCATransformer(n_components_pca=50, n_components_mcca=n_components, r=0, nested_cv=True)
        transformer.fit(X_group, y_group)

        print(f"Aligning subject {target_idx}")
        X_target_aligned_2d, y_target_aligned = transformer.fit_transform_online(X_target, y_target)
        # X_target_aligned_2d : (trials, samples * CCs)

        # x_aligned was shuffled inside the transformer, trying to reverse that
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        test_indices = np.concatenate([test for train, test in cv.split(X_target, y_target)])
        reverse_sort = np.argsort(test_indices)
        X_target_aligned_2d = X_target_aligned_2d[reverse_sort]

        subj_id = cfg.subjects[target_idx]
        orig_epochs = all_epochs_orig[target_idx]
        # also reordering the events chronologically
        orig_events = orig_epochs.events.copy()
        chrono_sort = np.argsort(orig_events[:, 0])

        X_target_aligned_2d = X_target_aligned_2d[chrono_sort]
        events_mne = orig_events[chrono_sort]

        n_trials = X_target_aligned_2d.shape[0]
        n_times = X_target.shape[1]

        X_target_3d = X_target_aligned_2d.reshape(n_trials, n_times, n_components)
        X_mne = np.transpose(X_target_3d, (0, 2, 1))

        # # Transpose back from (n_trials, n_times, n_components) to (n_trials, n_components, n_times)
        # X_mne = np.transpose(X_aligned, (0, 2, 1))
        
        # Constructing 'eeg' channels for MNE
        ch_names = [f'CCA_{j+1:02d}' for j in range(n_components)]
        ch_types = ['eeg'] * n_components
        sfreq = orig_epochs.info['sfreq']
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        
        aligned_epochs = mne.EpochsArray(
            data=X_mne, 
            info=info, 
            events=events_mne, 
            event_id=orig_epochs.event_id,
            tmin=orig_epochs.tmin,
            verbose=False
        )
        aligned_epochs_list.append(aligned_epochs)

        method = "HeteroRC" # HeteroRC logistic
        
        scores = decode_from_epochs(aligned_epochs, subj_id, analysis_handler, method=method)
        times = aligned_epochs.times
        plot_scores(scores, subj_id, times, cfg, name=method)

        subj_df = analysis_handler.format_results(scores, times, subj_id)
        all_subj_scores.append(subj_df)
        
        print(f"Subj-{subj_id} mean score: {np.mean(scores):.3f}")

    return aligned_epochs_list, all_subj_scores


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)
    args = parser.parse_args()

    print(f"Loading configuration file from file: {args.cfg_path}")
    cfg = Configuration.from_json(args.cfg_path)

    aligned_data, all_subj_scores = apply_mcca_and_decode(cfg)
    trial_df = pd.concat(all_subj_scores, ignore_index=True)

    results_class = ResultsHandler(cfg)
    results_class.plot_group_results(trial_df)
