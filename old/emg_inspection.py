from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from tqdm import tqdm
import argparse
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation
import mne

EMG_FILE_NAME = "emg_onset_detection_subj_strict"

BASELINE = (-0.5, 0.0)  # s
SEARCH_WINDOW = (0.3, 1.0)  # s
ACTION_WINDOW = (0.5, 3.0)  # s
MIN_EMG_DURATION_MS = 15

MIN_THRESHOLD = 1e-10
THRESHOLD_SD = 6.0
PEAK_RATIO = 0.12

baseline_burst_sd = 5.0
baseline_burst_peak_ratio = 0.50
reject_baseline_burst = True

# Dirty duplicate parameters from config:
stim_onset = 0
stim_offset = 0.5

def _tkeo(x):
    """
    Teager-Kaiser Energy Operator.

    For x[n], returns:
        psi[n] = x[n]^2 - x[n-1] * x[n+1]

    Edges are copied from neighboring values.
    """
    y = np.empty_like(x)
    y[..., 1:-1] = x[..., 1:-1] ** 2 - x[..., :-2] * x[..., 2:]
    y[..., 0] = y[..., 1]
    y[..., -1] = y[..., -2]
    return y

def _moving_average(x, window_samples):
    """Moving average along the last axis."""
    kernel = np.ones(window_samples, dtype=float) / window_samples
    return np.apply_along_axis(
        lambda v: np.convolve(v, kernel, mode="same"),
        axis=-1,
        arr=x
    )

def _moving_rms(x, window_samples):
    """Moving RMS along the last axis."""
    kernel = np.ones(window_samples, dtype=float) / window_samples
    squared = x ** 2
    rms = np.apply_along_axis(
        lambda v: np.sqrt(np.convolve(v, kernel, mode="same")),
        axis=-1,
        arr=squared
    )
    return rms

def _find_consecutive_true(mask, min_samples):
    """
    Return first index where at least min_samples consecutive True values start.
    If none found, return None.
    """
    if min_samples <= 1:
        idx = np.where(mask)[0]
        return int(idx[0]) if len(idx) else None

    count = 0
    start_idx = None
    for i, val in enumerate(mask):
        if val:
            if count == 0:
                start_idx = i
            count += 1
            if count >= min_samples:
                return int(start_idx)
        else:
            count = 0
            start_idx = None
    return None

def _plot_data_signal(data, times, cfg, title, num_epochs=5):
    plt.figure(figsize=(12, 6))
    for i in range(min(num_epochs, data.shape[0])):
        plt.plot(times, data[i], label=f'Epoch {i+1}')

    # Ploting baseline and search windows
    plt.axvspan(BASELINE[0], BASELINE[1], color='red', alpha=0.1, label='Baseline Window')
    plt.axvspan(SEARCH_WINDOW[0], SEARCH_WINDOW[1], color='green', alpha=0.1, label='Search Window')
    # Plotting stimulus onset and offset
    plt.axvline(cfg.stim_onset, color='purple', linestyle='--', label='Stimulus Onset')
    plt.axvline(cfg.stim_offset, color='orange', linestyle='--', label='Stimulus Offset')
    plt.title(title)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.legend()
    plt.show()

def plot_emg_detection_qc(
    epochs,
    results_df,
    processed_emg,
    picks=None,
    n_cols=4,
    nb_picks=32,
):
    """
    Plot raw EMG + processed EMG envelope + detected onset for selected epochs.
    """
    times = epochs.times

    if picks is None:
        ok_idx = results_df.index[results_df["status"] == "ok"].to_numpy()
        fail_idx = results_df.index[results_df["status"] != "ok"].to_numpy()
        # randomly select up to nb_picks from each category
        ok_idx = ok_idx.copy()
        fail_idx = fail_idx.copy()  
        np.random.shuffle(ok_idx)
        np.random.shuffle(fail_idx)
        picks = ok_idx[:nb_picks] # np.concatenate([ok_idx[:nb_picks], fail_idx[:nb_picks]])[:2*nb_picks]

    picks = np.asarray(picks)
    n_plots = len(picks)
    n_rows = int(np.ceil(n_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(nb_picks, 10), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, ei in zip(axes, picks):
        ax.plot(times, processed_emg[ei], linewidth=2, label="processed EMG")

        thr = results_df.loc[ei, "detection_threshold"]
        ax.axhline(thr, linestyle="--", alpha=0.8, color='red', label="threshold")
        # print(f"Epoch {ei} | Threshold: {thr:.2e}")
        ax.text(times[0], thr, f"{thr:.2e}", color='red', fontsize=12, verticalalignment='bottom')

        onset = results_df.loc[ei, "emg_onset_time"]
        if np.isfinite(onset):
            ax.axvline(onset, linestyle="-", linewidth=2, color='blue', label="EMG onset")

        status = results_df.loc[ei, "status"]
        reason = results_df.loc[ei, "reason"]
        ax.set_title(f"Epoch {ei} | {status}" + (f" | {reason}" if reason else ""))
        ax.set_xlabel("Time (s)")

    for ax in axes[n_plots:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.tight_layout()
    # plt.show()
    return fig

def _TKEO_and_moving_average(emg_epochs, cfg):
        sfreq = emg_epochs.info['sfreq']
        times = emg_epochs.times

        # emg_epochs.plot(block=True, scalings={'eeg':500e-6})

        emg_7 = emg_epochs.get_data()[:, 0, :]
        emg_8 = emg_epochs.get_data()[:, 1, :]
        emg = emg_7 - emg_8
        # emg data shape: (n_epochs, n_times)

        # _plot_data_signal(emg, times, cfg, f'Raw EMG Signal')

        emg_proc = _tkeo(emg)
        emg_proc = np.abs(emg_proc)  # keep non-negative energy

        # _plot_data_signal(emg_proc, times, cfg, f'Post TKEO EMG Signal')

        ma_window_ms = 40 # window for smoothing
        ma_window_samples = max(1, int(round(ma_window_ms * sfreq / 1000.0)))
        emg_rms = _moving_rms(emg_proc, ma_window_samples)
        emg_ma = _moving_average(emg_proc, ma_window_samples)

        # _plot_data_signal(emg_ma, times, cfg, f'EMG Signal Envelope (TKEO + {ma_window_ms} ms MA)')
        # _plot_data_signal(emg_rms, times, cfg, f'EMG Signal Envelope (TKEO + {ma_window_ms} ms RMS)')

        return emg_rms

def process_emg_epochs(data_handler: EEGDataLoader, cfg: Configuration):

    for N_S in cfg.subjects:
        gc.collect() # garbage collector
        emg_epochs = data_handler.load_subject_epochs(N_S,type="EMG", force_default=True)
        eeg_epochs = data_handler.load_subject_epochs(N_S,type="EEG", force_default=True)
        sfreq = emg_epochs.info['sfreq']
        times = emg_epochs.times
        emg_proc = _TKEO_and_moving_average(emg_epochs, cfg)      

        eeg_kept_indices = [i for i, drop_reasons in enumerate(eeg_epochs.drop_log) if len(drop_reasons) == 0]
        eeg_set = set(eeg_kept_indices)
        emg_indices = [i for i, drop_reasons in enumerate(emg_epochs.drop_log) if len(drop_reasons) == 0]
        print(f"EEG kept indices count: {len(eeg_kept_indices)} | EMG indices count: {len(emg_indices)}")

        # EEG has less remaining epochs because it was 'spike-rejected'.
        # Getting rid of the useless EMG epochs, corresponding to the dropped EEG epochs:
        # TODO: might be a better/cleaner way
        emg_proc_synced = [
            data for i, data in enumerate(emg_proc) 
            if emg_indices[i] in eeg_set
        ]
        
        # Window indices
        b_start, b_end = BASELINE
        s_start, s_end = SEARCH_WINDOW
        a_start, a_end = ACTION_WINDOW
        if s_end is None:
            s_end = times[-1]

        b_mask = (times >= b_start) & (times <= b_end)
        s_mask_global = (times >= s_start) & (times <= s_end)
        a_mask_global = (times >= a_start) & (times <= a_end)

        if not np.any(b_mask):
            raise ValueError("Baseline window does not overlap epoch times.")
        if not np.any(s_mask_global):
            raise ValueError("Search window does not overlap epoch times.")

        min_duration_samples = max(1, int(round(MIN_EMG_DURATION_MS * sfreq / 1000.0)))

        rows = []
        
        n_epochs = len(emg_proc_synced)
        for ei in range(n_epochs):
            x = emg_proc_synced[ei]

            # Trial-wise baseline stats
            x_base = x[b_mask]
            base_median = float(np.median(x_base))

            base_mad = float(median_abs_deviation(x_base, scale='normal')) # Median Absolute Deviation

            # print(f"Epoch {ei} | Baseline median: {base_median:.2e} | Baseline MAD: {base_mad:.2e}")

            calculated_threshold = base_median + THRESHOLD_SD * base_mad

            a_peak_value = np.max(x[a_mask_global])
            peak_threshold = a_peak_value * PEAK_RATIO

            threshold = max(calculated_threshold, peak_threshold, MIN_THRESHOLD)
            # threshold = min(calculated_threshold, peak_threshold)

            # Threshold debug:
            # print(f"Epoch {ei} | Calculated threshold: {calculated_threshold:.2e} | Peak threshold: {peak_threshold:.2e} | Final threshold: {threshold:.2e}")

            # Baseline burst check
            
            baseline_burst = bool(np.any(x_base > (baseline_burst_peak_ratio * a_peak_value)))

            if reject_baseline_burst and baseline_burst:
                rows.append({
                    "epoch_idx": ei,
                    "emg_onset_sample": np.nan,
                    "emg_onset_time": np.nan,
                    "detection_threshold": threshold,
                    "baseline_burst": True,
                    "status": "failed",
                    "reason": "baseline_burst",
                })
                continue
                # if there was a baseline burst, the calculated threshold is most likely unreliable
                # threshold = peak_threshold
                # print(f"Epoch {ei} | Baseline burst detected. Using peak-based threshold: {threshold:.2e}")

            # Search window for this epoch
            s_mask = s_mask_global.copy()

            s_idx = np.where(s_mask)[0]
            if len(s_idx) == 0:
                rows.append({
                    "epoch_idx": ei,
                    "emg_onset_sample": np.nan,
                    "emg_onset_time": np.nan,
                    "detection_threshold": threshold,
                    "baseline_burst": baseline_burst,
                    "status": "failed",
                    "reason": "empty_search_window",
                })
                print(f"Epoch {ei} | No samples in search window after masking. Marking as failed.")
                continue

            above = x[s_idx] > threshold
            start_local = _find_consecutive_true(above, min_samples=min_duration_samples)

            if start_local is None:
                rows.append({
                    "epoch_idx": ei,
                    "emg_onset_sample": np.nan,
                    "emg_onset_time": np.nan,
                    "detection_threshold": threshold,
                    "baseline_burst": baseline_burst,
                    "status": "failed",
                    "reason": "no_sustained_threshold_crossing",
                })
                print(f"Epoch {ei} | No sustained threshold crossing found. Marking as failed.")
                continue

            onset_sample = int(s_idx[start_local])
            onset_time = float(times[onset_sample])

            rows.append({
                "epoch_idx": ei,
                "emg_onset_sample": onset_sample,
                "emg_onset_time": onset_time,
                "detection_threshold": threshold,
                "baseline_burst": baseline_burst,
                "status": "ok",
                "reason": "",
            })

        results_df = pd.DataFrame(rows)

        n_ok = int((results_df["status"] == "ok").sum())
        n_fail = int((results_df["status"] != "ok").sum())
        print(f"Detected EMG onsets in {n_ok}/{n_epochs} epochs ({n_fail} failures).")

        # Getting failed epochs for QC plotting
        # if n_fail > 0:
        #     failed_epochs = results_df[results_df["status"] != "ok"]["epoch_idx"].tolist()

        #     # Averaging the 5 closest epochs onsets to compute the failed epochs onsets
        #     for idx in failed_epochs:
        #         if np.isnan(results_df.loc[idx, "emg_onset_time"]):
        #             successful_epochs = results_df[results_df["status"] == "ok"]
        #             if not successful_epochs.empty:
        #                 closest_epochs = successful_epochs.iloc[(successful_epochs["epoch_idx"] - idx).abs().argsort()[:5]]
        #                 avg_onset_time = closest_epochs["emg_onset_time"].mean()
        #                 results_df.loc[idx, "emg_onset_time"] = avg_onset_time
        #                 print(f"Epoch {idx} | Failed epoch onset time set to average of closest successful epochs: {avg_onset_time:.2f} s")
        #             else:
        #                 print(f"Epoch {idx} | No successful epochs available to estimate onset time.")


        fig = plot_emg_detection_qc(
            epochs=emg_epochs,
            results_df=results_df,
            # picks=failed_epochs,
            processed_emg=emg_proc_synced,
        )
        fig.savefig(f"{cfg.results_path}/S{N_S}_emg_onset_detection_strict.png", dpi=300, bbox_inches='tight')
        
        results_df.to_csv(f"{cfg.results_path}/{EMG_FILE_NAME}{N_S}.csv", index=False)

def _align_eeg_to_emg_onset(epochs: mne.Epochs) -> mne.Epochs:
    """
    Shifts EEG epoch data so that the original EMG onset time aligns with 0.5s.
    Pads the out-of-bounds shifted data with zeros.
    """
    # Extract data and metadata
    data = epochs.get_data(copy=True)  # Shape: (n_epochs, n_channels, n_times)
    sfreq = epochs.info["sfreq"]
    aligned_data = np.zeros_like(data)

    new_events = epochs.events.copy()
    # Generate synthetic, evenly spaced global sample numbers (col 0) 
    # to satisfy MNE's strict chronological checks.
    epoch_samps = data.shape[2]
    buffer = int(sfreq) # 1-second buffer between epochs
    new_events[:, 0] = np.arange(len(epochs)) * (epoch_samps + buffer)
    
    for i in range(len(epochs)):
        onset_sec = epochs.metadata.iloc[i]["emg_onset_time"]
        
        # Handle cases where EMG onset wasn't detected (NaNs)
        if pd.isna(onset_sec):
            aligned_data[i] = data[i]
            continue
            
        # Calculate shift: we want the onset_sec to move to 0.5s
        # If onset is 0.8s, shift_sec = -0.3s (shift left)
        # If onset is 0.2s, shift_sec = +0.3s (shift right)
        shift_sec = 0.5 - onset_sec 
        shift_samp = int(np.round(shift_sec * sfreq))
        
        if shift_samp > 0:
            # Shift Right (Data moves later in time)
            aligned_data[i, :, shift_samp:] = data[i, :, :-shift_samp]
        elif shift_samp < 0:
            # Shift Left (Data moves earlier in time)
            shift_samp = abs(shift_samp)
            aligned_data[i, :, :-shift_samp] = data[i, :, shift_samp:]
        else:
            # No shift needed
            aligned_data[i] = data[i]
            
    # Reconstruct an MNE EpochsArray using the shifted data
    aligned_epochs = mne.EpochsArray(
        aligned_data, 
        info=epochs.info, 
        events=new_events, 
        event_id=epochs.event_id, 
        tmin=epochs.tmin, 
        metadata=epochs.metadata
    )
    
    return aligned_epochs

def debug_alignment_plot(orig_epochs: mne.Epochs, aligned_epochs: mne.Epochs, epoch_idx: int = 0, ch_name: str = None):
    """
    Plots the original and aligned epoch data for a single channel to verify 
    the time-shift logic.
    """
    # Default to the first channel if none is provided
    if ch_name is None:
        ch_name = orig_epochs.ch_names[0]
        
    if ch_name not in orig_epochs.ch_names:
        raise ValueError(f"Channel {ch_name} not found in epochs.")
        
    ch_idx = orig_epochs.ch_names.index(ch_name)
    times = orig_epochs.times
    
    # Extract 1D arrays for the specific epoch and channel
    orig_data = orig_epochs.get_data(copy=False)[epoch_idx, ch_idx, :]
    aligned_data = aligned_epochs.get_data(copy=False)[epoch_idx, ch_idx, :]
    
    # Fetch the original EMG onset time
    onset_time = orig_epochs.metadata.iloc[epoch_idx]["emg_onset_time"]
    
    # Plotting
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, orig_data, label="Original Data", color="gray", alpha=0.7)
    ax.plot(times, aligned_data, label="Aligned Data", color="blue", linewidth=1.5)
    
    # Target line
    ax.axvline(0.5, color="red", linestyle="--", label="Target: 0.5s")
    
    # Original Onset line
    if not pd.isna(onset_time):
        ax.axvline(onset_time, color="green", linestyle=":", label=f"Orig. EMG Onset: {onset_time:.3f}s")
        
    ax.set_title(f"Alignment Debug: Epoch {epoch_idx} | Channel: {ch_name}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def correct_emg_epochs_onset_times(data_handler: EEGDataLoader, N_S: int):
    gc.collect()
    
    epochs = data_handler.load_subject_epochs(N_S, type="EEG", force_default=True)
    emg_onsets = pd.read_csv(f"{data_handler.config.results_path}/{EMG_FILE_NAME}{N_S}.csv")
    offset_df = emg_onsets[["epoch_idx", "emg_onset_time"]]

    print(f"Loaded {len(epochs)} EEG epochs.")
    print(f"Loaded {len(offset_df)} rows from EMG onset CSV.")
    
    if epochs.metadata is None:
        if epochs.events is not None and epochs.event_id is not None:
            event_id_map = {v: k for k, v in epochs.event_id.items()}
            metadata = pd.DataFrame({
                "epoch_idx": np.arange(len(epochs)), # Current index!
                "event_code": epochs.events[:, 2],
                "item": [event_id_map.get(code, "unknown") for code in epochs.events[:, 2]],
            })
            epochs.metadata = metadata
        else:
            epochs.metadata = pd.DataFrame({"epoch_idx": np.arange(len(epochs))})
    
    print(epochs.metadata)

    # 4. Merge directly on the current 'epoch_idx'
    epochs.metadata = pd.merge(
        epochs.metadata, 
        offset_df,
        on="epoch_idx",
        how="left" 
    )
    
    # epochs.metadata.index = np.arange(len(epochs))

    print(epochs.metadata)
    
    # Quick sanity check to ensure our merge worked
    nan_count = epochs.metadata["emg_onset_time"].isna().sum()
    print(f"NaNs in emg_onset_time after merge: {nan_count}")

    print("\nRealigning epochs to EMG onset...")
    realigned_epochs = _align_eeg_to_emg_onset(epochs)
    
    # Removing all epochs for which EMG onset time is NaN (failed detections)
    valid_epochs_mask = ~realigned_epochs.metadata["emg_onset_time"].isna()
    realigned_epochs = realigned_epochs[valid_epochs_mask]

    print(f"Original epochs shape: {epochs.get_data().shape}")
    print(f"Realigned epochs shape: {realigned_epochs.get_data().shape}")

    # debug_alignment_plot(epochs, realigned_epochs, epoch_idx=5)

    return realigned_epochs

def debug_histogram(cfg: Configuration):
    import math
    all_onsets = []
    num_subjects = len(cfg.subjects)
    cols = 5
    rows = math.ceil(num_subjects / cols)

    fig = plt.figure(figsize=(12, 4 * rows))

    for i, N_S in enumerate(cfg.subjects):
        ax = fig.add_subplot(rows, cols, i + 1)
        
        emg_onsets = pd.read_csv(f"{cfg.results_path}/{EMG_FILE_NAME}{N_S}.csv")
        all_onsets.extend(emg_onsets["emg_onset_time"].dropna().tolist())
        
        ax.hist(emg_onsets["emg_onset_time"].dropna(), bins=30, edgecolor='black')
        ax.set_title(f'Subject {N_S}')
        ax.set_xlabel("EMG Onset Time (s)")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Distribution of Detected EMG Onset Times Across Subjects", fontsize=16)
    plt.tight_layout()
    fig.savefig(f"{cfg.results_path}/Subjects_emg_onset_histograms.png", dpi=200)

    # overall histogram
    fig = plt.figure(figsize=(10, 5))
    plt.hist(all_onsets, bins=30, color='skyblue', edgecolor='black')
    plt.title("Distribution of Detected EMG Onset Times Across All Subjects")
    plt.xlabel("EMG Onset Time (s)")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(f"{cfg.results_path}/SAVERAGE_emg_onset_histogram.png", dpi=200)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)

    args = parser.parse_args()

    print(f"Loading data configuration file from file: {args.cfg_path}")
    dat_cfg = Configuration.from_json(args.cfg_path)
    process_emg_epochs(EEGDataLoader(dat_cfg), dat_cfg)

    data_handler = EEGDataLoader(dat_cfg)
    for N_S in dat_cfg.subjects:
        aligned_epochs = correct_emg_epochs_onset_times(data_handler, N_S=N_S)
        data_handler.save_aligned_epochs(aligned_epochs, subject_id=N_S, type="EEG")

    debug_histogram(dat_cfg)
