from script_handlers.config_handler import PreProcessingConfiguration, Configuration
from script_handlers.preprocess_handler import PreProcessingHandler
from script_handlers.data_handler import EEGDataLoader
from tqdm import tqdm
import argparse
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation


baseline = (0.0, 0.2)  # s
search_window = (0.3, 1.2)  # s
min_duration_ms = 25

MIN_THRESHOLD = 1e-10
threshold_sd = 3.0
PEAK_RATIO = 0.12

baseline_burst_sd = 5.0
baseline_burst_peak_ratio = 0.50
reject_baseline_burst = True
acoustic_onsets = None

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

def _moving_rms(x, window_samples):
    """
    Moving RMS along last axis using convolution.
    """
    if window_samples < 1:
        raise ValueError("window_samples must be >= 1")

    kernel = np.ones(window_samples, dtype=float) / window_samples
    x2 = x ** 2
    rms = np.sqrt(np.apply_along_axis(
        lambda v: np.convolve(v, kernel, mode="same"),
        axis=-1,
        arr=x2
    ))
    return rms

def _moving_average(x, window_samples):
    """Moving average along the last axis."""
    kernel = np.ones(window_samples, dtype=float) / window_samples
    return np.apply_along_axis(
        lambda v: np.convolve(v, kernel, mode="same"),
        axis=-1,
        arr=x
    )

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

def _plot_emg_signal(emg, times, title):
    plt.figure(figsize=(12, 6))
    for i in range(min(5, emg.shape[0])):
        plt.plot(times, emg[i], label=f'Epoch {i+1}')

    # Ploting baseline and search windows
    plt.axvspan(baseline[0], baseline[1], color='red', alpha=0.1, label='Baseline Window')
    plt.axvspan(search_window[0], search_window[1], color='green', alpha=0.1, label='Search Window')
    # Plotting stimulus onset and offset
    plt.axvline(stim_onset, color='purple', linestyle='--', label='Stimulus Onset')
    plt.axvline(stim_offset, color='orange', linestyle='--', label='Stimulus Offset')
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
    acoustic_onsets=None,
    n_cols=4,
    figsize=(16, 10),
):
    """
    Plot raw EMG + processed EMG envelope + detected onset for selected epochs.
    """
    times = epochs.times
    # raw = epochs.get_data()[:, 0 if emg_channel == "EXG7" else 1, :]

    # print(f"Raw shape: {raw.shape} | Processed shape: {processed_emg.shape}")
    # _plot_emg_signal(processed_emg, f'EMG Envelope (Channel {emg_channel})')


    nb_picks = 16

    if picks is None:
        ok_idx = results_df.index[results_df["status"] == "ok"].to_numpy()
        fail_idx = results_df.index[results_df["status"] != "ok"].to_numpy()
        picks = np.concatenate([ok_idx[:nb_picks], fail_idx[:nb_picks]])[:2*nb_picks]

    picks = np.asarray(picks)
    n_plots = len(picks)
    n_rows = int(np.ceil(n_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, ei in zip(axes, picks):
        # ax.plot(times, raw[ei], alpha=0.5, label="raw EMG")
        ax.plot(times, processed_emg[ei], linewidth=2, label="processed EMG")


        # # Plot raw EMG on the primary axis
        # line1 = ax.plot(times, raw[ei], alpha=0.5, color='tab:blue', label="raw EMG")
        # ax.set_ylabel('Raw Amplitude') # Optional
        # # Create a twin axis sharing the same X-axis
        # ax2 = ax.twinx()
        # # Plot processed EMG on the secondary axis
        # line2 = ax2.plot(times, processed_emg[ei], linewidth=2, color='tab:orange', label="processed EMG")
        # ax2.set_ylabel('Processed Amplitude') # Optional
        
        # # Combine the legends from both axes
        # lines = line1 + line2
        # labels = [l.get_label() for l in lines]
        # ax.legend(lines, labels, loc='upper right')






        thr = results_df.loc[ei, "detection_threshold"]
        ax.axhline(thr, linestyle="--", alpha=0.8, color='red', label="threshold")
        # print(f"Epoch {ei} | Threshold: {thr:.2e}")
        ax.text(times[0], thr, f"{thr:.2e}", color='red', fontsize=12, verticalalignment='bottom')

        onset = results_df.loc[ei, "emg_onset_time"]
        if np.isfinite(onset):
            ax.axvline(onset, linestyle="-", linewidth=2, color='blue', label="EMG onset")

        if acoustic_onsets is not None and np.isfinite(acoustic_onsets[ei]):
            ax.axvline(acoustic_onsets[ei], linestyle=":", linewidth=2, color='green', label="acoustic onset")

        status = results_df.loc[ei, "status"]
        reason = results_df.loc[ei, "reason"]
        ax.set_title(f"Epoch {ei} | {status}" + (f" | {reason}" if reason else ""))
        ax.set_xlabel("Time (s)")

    for ax in axes[n_plots:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.tight_layout()
    plt.show()

def preprocess_emg_epochs(pp_handler: PreProcessingHandler, cfg: PreProcessingConfiguration):
    # EMG (filtering and) epoching
    for N_S in tqdm(cfg.subjects, desc="Subjects"):
        gc.collect() # garbage collector
        for N_B in tqdm(cfg.sessions, desc="Sessions", leave=False):
            raw_data = pp_handler.get_raw_data(N_S, N_B)
            raw_data, _ = pp_handler.correct_events_and_apply_montage(raw_data, N_S, N_B)
            # raw_data = pp_handler.filter_emg(raw_data)
            emg_epochs = pp_handler.get_emg_epochs(raw_data)
            pp_handler.save_exg(emg_epochs, N_S, N_B)

def process_emg_epochs(data_handler: EEGDataLoader, cfg: Configuration):

    for N_S in cfg.subjects:
        gc.collect() # garbage collector
        emg_epochs = data_handler.load_subject_epochs(N_S,type="EMG")

        n_epochs = len(emg_epochs)
        sfreq = emg_epochs.info['sfreq']
        times = emg_epochs.times
        n_times = len(times)

        # emg_epochs.plot(block=True, scalings={'eeg':500e-6})

        emg_7 = emg_epochs.get_data()[:, 0, :]
        emg_8 = emg_epochs.get_data()[:, 1, :]
        emg = emg_7 - emg_8
        # emg data shape: (n_epochs, n_times)

        # print(f"\nSubject {N_S} | EMG shape: {emg.shape}")
        # plot the raw EMG signal for the first 5 epochs
        # _plot_emg_signal(emg, times, f'Subject {N_S} - Raw EMG Signal')

        emg_proc = _tkeo(emg)
        emg_proc = np.abs(emg_proc)  # keep non-negative energy

        # print(f"After TKEO processing | EMG shape: {emg_proc.shape}")

        # print(f"Epochs times: {times[0]:.2f} to {times[-1]:.2f} seconds | Sampling frequency: {sfreq:.1f} Hz")

        # _plot_emg_signal(emg_proc, times, f'Subject {N_S} - Processed EMG Signal (TKEO)')

        rms_window_ms = 50 # window for smoothing
        rms_window_samples = max(1, int(round(rms_window_ms * sfreq / 1000.0)))
        # emg_proc = _moving_rms(emg_proc, rms_window_samples)
        emg_proc = _moving_average(emg_proc, rms_window_samples)

        # _plot_emg_signal(emg_proc, times, f'Subject {N_S} - EMG Envelope')

        # print(f"Envelope shape: {emg_proc.shape} | RMS window: {rms_window_ms} ms ({rms_window_samples} samples)")

        # input()

        # Window indices
        b_start, b_end = baseline
        s_start, s_end = search_window
        if s_end is None:
            s_end = times[-1]

        b_mask = (times >= b_start) & (times <= b_end)
        s_mask_global = (times >= s_start) & (times <= s_end)

        if not np.any(b_mask):
            raise ValueError("Baseline window does not overlap epoch times.")
        if not np.any(s_mask_global):
            raise ValueError("Search window does not overlap epoch times.")

        min_duration_samples = max(1, int(round(min_duration_ms * sfreq / 1000.0)))

        rows = []

        for ei in range(n_epochs):
            x = emg_proc[ei]

            # Trial-wise baseline stats
            x_base = x[b_mask]
            base_mean = float(np.mean(x_base))
            base_median = float(np.median(x_base))

            base_sd = float(np.std(x_base, ddof=1)) if len(x_base) > 1 else float(np.std(x_base))
            base_mad = float(median_abs_deviation(x_base, scale='normal')) # Median Absolute Deviation

            # if np.isclose(base_sd, 0):
            #     base_sd = np.finfo(float).eps
            # if np.isclose(base_mad, 0):
            #     base_mad = np.finfo(float).eps

            # print(f"Epoch {ei} | Baseline mean: {base_mean:.2e} | Baseline SD: {base_sd:.2e}")
            # print(f"Epoch {ei} | Baseline median: {base_median:.2e} | Baseline MAD: {base_mad:.2e}")

            # threshold = base_mean + threshold_sd * base_sd
            calculated_threshold = base_median + threshold_sd * base_mad

            s_mask_temp = s_mask_global.copy()
            peak_value = np.max(x[s_mask_temp])
            peak_threshold = peak_value * PEAK_RATIO

            threshold = max(calculated_threshold, peak_threshold, MIN_THRESHOLD)
            # threshold = min(calculated_threshold, peak_threshold)
            # threshold = peak_threshold

            # Threshold debug:
            # print(f"Epoch {ei} | Calculated threshold: {calculated_threshold:.2e} | Peak threshold: {peak_threshold:.2e} | Final threshold: {threshold:.2e}")

            # Baseline burst check
            # baseline_burst = bool(np.any(x_base > (base_mean + baseline_burst_sd * base_sd)))
            baseline_burst = bool(np.any(x_base > (baseline_burst_peak_ratio * peak_value)))

            if reject_baseline_burst and baseline_burst:
                # if there was a baseline burst, the calculated threshold is most likely unreliable
                threshold = peak_threshold
                # rows.append({
                #     "epoch_idx": ei,
                #     "emg_onset_sample": np.nan,
                #     "emg_onset_time": np.nan,
                #     "realign_shift_sec": np.nan,
                #     "acoustic_onset_time": np.nan if acoustic_onsets is None else acoustic_onsets[ei],
                #     "detection_threshold": threshold,
                #     "baseline_mean": base_mean,
                #     "baseline_sd": base_sd,
                #     "baseline_burst": True,
                #     "status": "failed",
                #     "reason": "baseline_burst",
                # })
                # continue
                print(f"Epoch {ei} | Baseline burst detected. Using peak-based threshold: {threshold:.2e}")

            # Search window for this epoch
            s_mask = s_mask_global.copy()

            if acoustic_onsets is not None and not np.isnan(acoustic_onsets[ei]):
                s_mask = s_mask & (times <= acoustic_onsets[ei])

            s_idx = np.where(s_mask)[0]
            if len(s_idx) == 0:
                rows.append({
                    "epoch_idx": ei,
                    "emg_onset_sample": np.nan,
                    "emg_onset_time": np.nan,
                    "realign_shift_sec": np.nan,
                    "acoustic_onset_time": np.nan if acoustic_onsets is None else acoustic_onsets[ei],
                    "detection_threshold": threshold,
                    "baseline_mean": base_mean,
                    "baseline_sd": base_sd,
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
                    "realign_shift_sec": np.nan,
                    "acoustic_onset_time": np.nan if acoustic_onsets is None else acoustic_onsets[ei],
                    "detection_threshold": threshold,
                    "baseline_mean": base_mean,
                    "baseline_sd": base_sd,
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
                "realign_shift_sec": onset_time,
                "acoustic_onset_time": np.nan if acoustic_onsets is None else acoustic_onsets[ei],
                "detection_threshold": threshold,
                "baseline_mean": base_mean,
                "baseline_sd": base_sd,
                "baseline_burst": baseline_burst,
                "status": "ok",
                "reason": "",
            })

        results_df = pd.DataFrame(rows)

        n_ok = int((results_df["status"] == "ok").sum())
        n_fail = int((results_df["status"] != "ok").sum())
        print(f"Detected EMG onsets in {n_ok}/{n_epochs} epochs ({n_fail} failures).")

        # Getting failed epochs for QC plotting
        if n_fail > 0:
            failed_epochs = results_df[results_df["status"] != "ok"]["epoch_idx"].tolist()

            # Averaging the 5 closest epochs onsets to compute the failed epochs onsets
            for idx in failed_epochs:
                if np.isnan(results_df.loc[idx, "emg_onset_time"]):
                    successful_epochs = results_df[results_df["status"] == "ok"]
                    if not successful_epochs.empty:
                        closest_epochs = successful_epochs.iloc[(successful_epochs["epoch_idx"] - idx).abs().argsort()[:5]]
                        avg_onset_time = closest_epochs["emg_onset_time"].mean()
                        results_df.loc[idx, "emg_onset_time"] = avg_onset_time
                        print(f"Epoch {idx} | Failed epoch onset time set to average of closest successful epochs: {avg_onset_time:.2f} s")
                    else:
                        print(f"Epoch {idx} | No successful epochs available to estimate onset time.")


            # plot_emg_detection_qc(
            #     epochs=emg_epochs,
            #     results_df=results_df,
            #     picks=failed_epochs,
            #     processed_emg=emg_proc,
            #     acoustic_onsets=acoustic_onsets if "acoustic_onsets" in locals() else None,
            # )
        
        results_df.to_csv(f"results/EMG_ONSETS/emg_onset_detection_subj{N_S}.csv", index=False)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)

    args = parser.parse_args()

    # print(f"Loading preprocessing configuration file from file: {args.cfg_path}")
    # cfg = PreProcessingConfiguration.from_json(args.cfg_path)
    # preprocess_emg_epochs(PreProcessingHandler(cfg), cfg)

    print(f"Loading data configuration file from file: './parameters/emg.json'")
    dat_cfg = Configuration.from_json("./parameters/emg.json")
    process_emg_epochs(EEGDataLoader(dat_cfg), dat_cfg)