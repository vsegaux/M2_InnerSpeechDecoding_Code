from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from script_handlers.validation import validate_analysis_inputs, raise_if_missing
import pandas as pd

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

for run_idx, cfg in enumerate(tqdm(configs, desc="Decoding from various configurations")):
    # tqdm.write(f"\n--- RUNNING TRIAL {run_idx + 1} ---")
    if cfg.DBG: print(cfg)

    tqdm.write(f"Processing for {cfg.test_condition} | {cfg.test_type} ...")

    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_subj_data = []
    all_generalization_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject processing", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)

        # Decoding
        tqdm.write(f"Decoding...")
        subj_mean_score = analysis_class.run_decoding(epochs, subject)
        times = None if epochs is None else (epochs[0].times if isinstance(epochs, list) else epochs.times)
        subj_df = analysis_class.format_results(subj_mean_score, times, subject)
        all_subj_data.append(subj_df)

        # Generalization
        tqdm.write(f"Generalizing...")
        generalization_scores = analysis_class.run_temporal_generalization(epochs, subject, force_recompute=False)
        all_generalization_scores.append(generalization_scores)
        results_class.plot_TGM(subject, generalization_scores, epochs)

        del epochs
        gc.collect()

        if len(all_subj_data) == 10:
            # Decoding
            trial_df = pd.concat(all_subj_data, ignore_index=True)
            results_class.plot_group_results(trial_df)
            metrics = results_class.compute_metrics(trial_df)
            summary_df = pd.DataFrame([metrics])

            # Generalization
            results_class.average_generalization(all_generalization_scores, times)
        
    del all_subj_data
    del all_generalization_scores
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
