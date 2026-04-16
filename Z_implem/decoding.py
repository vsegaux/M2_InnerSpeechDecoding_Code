from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import gc
from tqdm import tqdm
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

for run_idx, cfg in enumerate(tqdm(configs, desc="Configuration loop")):
    tqdm.write(f"Processing for {cfg.test_condition} | {cfg.test_type} ...")

    data_loader = NietoDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_subj_data = []
    # all_generalization_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)

        # Decoding
        subj_mean_score = analysis_class.run_decoding(epochs, subject, use_cache=True)
        times = None if epochs is None else (epochs[0].times if isinstance(epochs, list) else epochs.times)
        subj_df = analysis_class.format_results(subj_mean_score, times, subject)
        results_class.plot_decoding_results(subj_df)
        all_subj_data.append(subj_df)

        # Generalization
        # generalization_scores = analysis_class.run_temporal_generalization(epochs, subject, force_recompute=False)
        # all_generalization_scores.append(generalization_scores)
        # results_class.plot_TGM(subject, generalization_scores, epochs)

        del epochs
        gc.collect()

        if len(all_subj_data) == len(cfg.subjects):
            # Decoding
            trial_df = pd.concat(all_subj_data, ignore_index=True)
            times, sig_clusters = results_class.get_decoding_time_significant_mask(trial_df)
            results_class.plot_group_decoding_results(trial_df, sig_clusters=sig_clusters)

            # Generalization
            # results_class.average_generalization(all_generalization_scores, times)
        
    del all_subj_data
    # del all_generalization_scores
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
