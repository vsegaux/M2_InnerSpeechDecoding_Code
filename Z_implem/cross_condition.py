from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import gc
from tqdm import tqdm
import argparse
import pandas as pd
import copy

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))


# Configuration correspond to training conditions (always Pronounced Speech)
# Generalizing to Inner Speech
for run_idx, cfg in enumerate(tqdm(configs, desc="Configuration loop")):
    tqdm.write(f"Processing for {cfg.test_condition} | {cfg.test_type} ...")

    train_data_loader = NietoDataLoader(cfg)
    train_analysis_class = AnalysisHandler(cfg)


    test_config = copy.deepcopy(cfg)
    test_config.test_condition = cfg.test_condition.replace("P", "I")
    test_data_loader = NietoDataLoader(test_config)
    test_analysis_class = AnalysisHandler(test_config)
    test_results_class = ResultsHandler(test_config)

    all_decoding_scores = []
    all_generalization_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        train_epochs = train_data_loader.load_subject_epochs(subject, force_compute=True)

        # Training
        pronounced_decoding_estimator = train_analysis_class.fit_decoding_model(train_epochs, subject, is_generalizing=False)
        pronounced_generalizing_estimator = train_analysis_class.fit_decoding_model(train_epochs, subject, is_generalizing=True)
        del train_epochs
        gc.collect()

        test_epochs = test_data_loader.load_subject_epochs(subject, force_compute=True)

        # Decoding
        subj_decoding_df = test_analysis_class.run_decoding(test_epochs, subject, estimator=pronounced_decoding_estimator, is_generalizing=False, use_cache=True)
        test_results_class.plot_decoding_results(subj_decoding_df)
        all_decoding_scores.append(subj_decoding_df)

        # Generalization
        subj_generalization_df = test_analysis_class.run_decoding(test_epochs, subject, estimator=pronounced_generalizing_estimator, is_generalizing=True, use_cache=True)
        test_results_class.plot_generalization_results(subj_generalization_df)
        all_generalization_scores.append(subj_generalization_df)

        del test_epochs
        gc.collect()

        if len(all_decoding_scores) == len(cfg.subjects):
            # Decoding
            full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
            times, sig_clusters = test_results_class.get_decoding_time_significant_mask(full_decoding_df, significance_level=0.05)
            test_results_class.plot_decoding_results(full_decoding_df, sig_clusters=sig_clusters)

            # Generalization
            full_generalization_df = pd.concat(all_generalization_scores, ignore_index=True)
            p_values = test_results_class.get_generalization_p_values(full_generalization_df)
            test_results_class.plot_generalization_results(full_generalization_df, p_values=p_values)
        
    del all_decoding_scores
    del all_generalization_scores
    del test_data_loader
    del train_data_loader
    del train_analysis_class
    del test_analysis_class
    del test_results_class
    gc.collect()
