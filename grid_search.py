import pandas as pd
from config_handler import Configuration
from data_handler import EEGDataLoader
from analysis_handler import AnalysisHandler
from results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from pathlib import Path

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
        try:
            epochs = data_loader.load_subject_epochs(subject)
            subj_mean_score = analysis_class.run_decoding(epochs)
            subj_df = analysis_class.format_results(subj_mean_score, epochs.times, subject)
            all_subj_data.append(subj_df)

            del epochs
        except Exception as e:
            print(f"Error processing Subject {subject} in Run {run_idx}: {e}")

    trial_df = pd.concat(all_subj_data, ignore_index=True)
    # trial_df columns:
    # [time|score|subject|condition]

    results_class.plot_group_results(trial_df)

    # Computing results only after stimulus presentation
    trial_df = trial_df[trial_df["time"] >= {cfg.stim_onset}]

    max_acc = trial_df.groupby("time")["score"].mean().max()
    auc_above = results_class.compute_AUC_above(trial_df)

    tqdm.write(f"Trial {run_idx:<2} | AUC_above: {auc_above:.3f} | Max Accuracy: {max_acc:.2f}") 

    # TODO: Add parameter of interest here when they'll be added
    grid_results_summary.append({
        "run": run_idx,
        "classifier": cfg.classifier_type,
        "pca": cfg.pca_components,
        "hilbert": cfg.hilbert,
        "max_acc": max_acc,
        "AUC_above": auc_above
    })

summary_df = pd.DataFrame(grid_results_summary)
print("\n--- GRID SEARCH SUMMARY ---")
print(summary_df.sort_values(by="AUC_above", ascending=False))

summary_df.to_csv(f"{GS_folder}/GS.csv", index=False)