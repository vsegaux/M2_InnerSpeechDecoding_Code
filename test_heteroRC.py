import numpy as np
import matplotlib.pyplot as plt
from shared.heterorc.simulate_eeg import simulate_data
# Import HeteroRC modules
from shared.heterorc.heterorc import HeteroRC, time_resolved_decoding_heterorc  
from shared.heterorc.heterorc_interpretation import analyze_dynamics    

from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
import argparse
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
cfg = Configuration.from_json(args.cfg_path)

RES_PREFIX = cfg.results_path

data_loader = EEGDataLoader(cfg)

all_subj_data = []
all_subj_decoding_scores = []
for subject in cfg.subjects:
    epochs = data_loader.load_subject_epochs(subject, force_compute=True)
    X = epochs.get_data()
    # print(X.shape)
    y = epochs.events[:, -1]
    y = LabelEncoder().fit_transform(y)
    # print(y)
    times = epochs.times
    fs = epochs.info['sfreq']

    # erp_cond0 = X[y == 0].mean(axis=0).mean(axis=0)  
    # erp_cond1 = X[y == 1].mean(axis=0).mean(axis=0)
    # # Plotting
    # plt.figure(figsize=(8, 4))
    # plt.plot(times, erp_cond0, label="Condition 0", color="#1f77b4", linewidth=2)
    # plt.plot(times, erp_cond1, label="Condition 1", color="#ff7f0e", linewidth=2)
    # # Highlight the ground-truth signal injection window
    # # plt.axvspan(0.2, 0.6, color="gray", alpha=0.15, label="Ground-truth ERP window")
    # plt.xlabel("Time (s)", fontsize=12)
    # plt.ylabel("Amplitude (a.u.)", fontsize=12)
    # plt.title("Grand Average ERP across all channels", fontsize=14)
    # plt.legend(frameon=False)
    # plt.grid(True, linestyle="--", alpha=0.6)
    # plt.tight_layout()
    # plt.show()

    rc_params = dict(
        n_res=1920, # smaller for low SNR or few trials; larger for richer dynamics. Recommendation: ~10x n_channels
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

#####################################################################
###########################DECODING############################
#####################################################################

    print("Projecting data to reservoir space and running time-resolved CV...")

    # # Run the decoding pipeline
    # accuracy = time_resolved_decoding_heterorc(
    #     X=X, 
    #     y=y, 
    #     times=times,
    #     n_folds=5,
    #     rc_params=rc_params,
    #     metric="accuracy",
    #     rc_seed_mode="fixed",            # Fixes the reservoir initialization seed across folds
    #     smooth_decisions=True,
    #     smooth_sigma_points=sigma_points,
    #     verbose=True,
    # )

    # np.save(f"./results/HeteroRC/auxil/S{subject}_{cfg.test_condition}_decoding_accuracy.npy", accuracy)
    
    accuracy = np.load(f"./results/HeteroRC/auxil/S{subject}_{cfg.test_condition}_decoding_accuracy.npy")

    peak_idx = int(np.argmax(accuracy))
    peak_time = float(times[peak_idx])
    print(f"\nSubject {subject}: Peak decoding accuracy: {accuracy[peak_idx]:.3f} at {peak_time:.3f} s")
    plt.figure(figsize=(8, 4))
    plt.plot(times, accuracy, color="#d62728", linewidth=2.5, label="HeteroRC Decoding Accuracy")

    # Annotations
    plt.axvspan(0.0, 0.5, color="gray", alpha=0.15, label="Cue Interval")
    plt.axhline(0.5, linestyle="--", color="black", label="Chance Level (50%)")

    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Decoding Accuracy", fontsize=12)
    plt.title("HeteroRC Time-Resolved Decoding", fontsize=14)
    plt.ylim(0.3, accuracy[peak_idx]+0.1)
    plt.legend(frameon=False, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{RES_PREFIX}/fig/S{subject}_{cfg.test_condition}_decoding_accuracy.png", dpi=200, bbox_inches='tight')
    plt.close()

    all_subj_decoding_scores.append(accuracy)

# # Find the peak decoding accuracy and its latency
group_decoding_scores = np.array(all_subj_decoding_scores)
group_avg_acc = group_decoding_scores.mean(axis=0)

peak_idx = int(np.argmax(group_avg_acc))
peak_time = float(times[peak_idx])
print(f"\n✅ Peak decoding accuracy: {group_avg_acc[peak_idx]:.3f} at {peak_time:.3f} s")

df = pd.DataFrame({
    "subject": np.repeat(np.arange(len(cfg.subjects)), len(times)),
    "time": np.tile(times, len(cfg.subjects)),
    "score": group_decoding_scores.flatten()
})

# Plot the decoding results
fig, ax = plt.subplots(figsize=(8, 4))
sns.lineplot(
    data=df, 
    x="time", 
    y="score", 
    ax=ax,
    color="#d62728",
    lw=2,
    estimator="mean", 
    errorbar=("ci", 95),
    n_boot=1000,
    label="HeteroRC Decoding Accuracy"
)

ax.axvspan(0.0, 0.5, color="gray", alpha=0.15, label="Cue Interval")
ax.axhline(0.5, linestyle="--", color="black", label="Chance Level (50%)")

ax.set_xlabel("Time (s)", fontsize=12)
ax.set_ylabel("Decoding Accuracy", fontsize=12)
ax.set_title("HeteroRC Time-Resolved Decoding", fontsize=14)
ax.set_ylim(0.3, group_avg_acc[peak_idx]+0.1)
ax.legend(frameon=False, loc="upper right")
ax.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig(f"{RES_PREFIX}/fig/GROUP_{cfg.test_condition}_decoding_accuracy.png", dpi=200, bbox_inches='tight')
plt.close()

#####################################################################
###########################GENERALISATION############################
#####################################################################

    # from shared.heterorc.heterorc import cross_temporal_decoding_heterorc

    # print("Computing Cross-Temporal Generalization Matrix... This may take a moment.")

    # # Run cross-temporal generalization
    # tgm = cross_temporal_decoding_heterorc(
    #     X=X, 
    #     y=y, 
    #     times=times,
    #     n_folds=5,
    #     rc_params=rc_params,
    #     rc_seed_mode="fixed",            # Fixes the reservoir initialization seed across folds
    #     smooth_decisions=True,
    #     smooth_sigma_points=sigma_points,
    #     verbose=True,
    # )

    # print("\n✅ Cross-Temporal Generalization completed!")

    # # Plotting the Temporal Generalization Matrix
    # plt.figure(figsize=(7, 5.5))

    # # We use RdBu_r centered around chance level (0.5) for intuitive visualization
    # im = plt.imshow(
    #     tgm,
    #     interpolation="lanczos",
    #     origin="lower",
    #     cmap="RdBu_r",
    #     extent=[times[0], times[-1], times[0], times[-1]],
    #     vmin=0.3, 
    #     vmax=0.7
    # )

    # # Add a colorbar
    # cbar = plt.colorbar(im)
    # cbar.set_label("Decoding Accuracy", fontsize=12)

    # # Plot the diagonal line (standard time-resolved decoding)
    # plt.plot([times[0], times[-1]], [times[0], times[-1]], color="black", linestyle="--", alpha=0.5, label="Diagonal")

    # # Highlight the ERP injection window
    # plt.axvline(0.2, color="gray", linestyle=":", alpha=0.8)
    # plt.axvline(0.6, color="gray", linestyle=":", alpha=0.8)
    # plt.axhline(0.2, color="gray", linestyle=":", alpha=0.8)
    # plt.axhline(0.6, color="gray", linestyle=":", alpha=0.8)

    # plt.xlabel("Testing Time (s)", fontsize=12)
    # plt.ylabel("Training Time (s)", fontsize=12)
    # plt.title("HeteroRC Temporal Generalization Matrix", fontsize=14)
    # plt.legend(frameon=False, loc="upper left")
    # plt.tight_layout()
    # plt.show()