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

    all_decoding_scores = []
    all_generalization_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        times = epochs.times

        # Decoding
        subj_decoding_df = analysis_class.run_decoding(epochs, subject, is_generalizing=False, use_cache=True)
        results_class.plot_decoding_results(subj_decoding_df)
        all_decoding_scores.append(subj_decoding_df)

        # Generalization
        subj_generalization_df = analysis_class.run_decoding(epochs, subject, is_generalizing=True, use_cache=True)
        results_class.plot_generalization_results(subj_generalization_df)
        all_generalization_scores.append(subj_generalization_df)

        del epochs
        gc.collect()

        if len(all_decoding_scores) == len(cfg.subjects):
            # Decoding
            full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
            times, sig_clusters = results_class.get_decoding_time_significant_mask(full_decoding_df, significance_level=0.05)
            results_class.plot_decoding_results(full_decoding_df, sig_clusters=sig_clusters)

            # Generalization
            full_generalization_df = pd.concat(all_generalization_scores, ignore_index=True)
            p_values = results_class.get_generalization_p_values(full_generalization_df)
            results_class.plot_generalization_results(full_generalization_df, p_values=p_values)
        
    del all_decoding_scores
    del all_generalization_scores
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
