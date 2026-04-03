import pandas as pd
from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from pathlib import Path
from lib.utils import ensure_dir
from script_handlers.validation import validate_analysis_inputs, raise_if_missing
import numpy as np

import json

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

# TODO: cleanup? should be handled properly...
with open(args.cfg_path) as f:
    dat = json.load(f)
    GS_folder = Path(dat['results_path'], dat['data_type'] or "")
ensure_dir(str(GS_folder))


for idx, cfg in enumerate(configs):
    missing = validate_analysis_inputs(cfg)
    try:
        raise_if_missing(missing, f"grid_search config #{idx}")
    except Exception as e:
        print(f"[WARN] Validation issue for config #{idx}: {e}")

grid_results_summary = []

for run_idx, cfg in enumerate(tqdm(configs, desc="Grid Search")):
    gc.collect() # garbage collector
    # tqdm.write(f"\n--- RUNNING TRIAL {run_idx + 1} ---")
    if cfg.DBG: print(cfg)

    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_subj_data = []
    
    for subject in tqdm(cfg.subjects, desc=f"Current trial ({run_idx})", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        # epochs might be a list, if TFR is computed
        subj_mean_score = analysis_class.run_decoding_wrapper(epochs, subject)
        # subje_mean_score is either np.array or list[np.array]
        # no need for times if the results are already a formatted DataFrame
        times = None if epochs is None else (epochs[0].times if isinstance(epochs, list) else epochs.times)
        subj_df = analysis_class.format_results(subj_mean_score, times, subject)
        all_subj_data.append(subj_df)

        del epochs
        gc.collect() # garbage collector

    trial_df = pd.concat(all_subj_data, ignore_index=True)
    # trial_df columns:
    # [time|score|subject|condition]

    results_class.plot_group_results(trial_df)

    metrics = results_class.compute_metrics(trial_df, run_idx)

    if cfg.test_type == "TIME":
        tqdm.write(f"Trial {run_idx:<2} | AUC_above: {metrics['AUC_above']:.3f} | Max Accuracy: {metrics['max_acc']:.2f}") 
    # else: # TFR
    #     for band_name, (f_min, f_max) in cfg.tfr_freq_bands.items():
    #         tqdm.write(f"Trial {run_idx:<2} | {band_name} | AUC_above: {metrics[f'{band_name}_AUC_above']:.3f} | Max Accuracy: {metrics[f'{band_name}_max_acc']:.2f}") 

    grid_results_summary.append(metrics)

summary_df = pd.DataFrame(grid_results_summary)
print("\n--- GRID SEARCH SUMMARY ---")
print(summary_df)

import datetime
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
file_path = f"{GS_folder}/GS_{timestamp}.csv"
summary_df.to_csv(file_path, index=False)