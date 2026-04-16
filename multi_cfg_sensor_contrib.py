import mne

from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from script_handlers.validation import validate_analysis_inputs, raise_if_missing
import numpy as np
import copy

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

for run_idx, cfg in enumerate(tqdm(configs, desc="Search light from various configurations")):
    # tqdm.write(f"\n--- RUNNING TRIAL {run_idx + 1} ---")
    if cfg.DBG: print(cfg)

    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_contrib_scores = []
    all_patterns = []
    all_epochs = []
    for subject in tqdm(cfg.subjects, desc=f"Subject processing", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        all_epochs.append(copy.deepcopy(epochs))

        # # Search-light
        # ajd_sensors_contrib_scores = analysis_class.get_zone_sensors_scores(epochs, subject)
        # all_contrib_scores.append(ajd_sensors_contrib_scores)
        # results_class.save_sensor_contrib_fig(ajd_sensors_contrib_scores, epochs, subject)

        # # MNE
        fitted_time_decod = analysis_class.fit_decoding_model(epochs, subject, force_recompute=False)
        patterns = results_class.get_sensor_contrib(fitted_time_decod, epochs, subject, force_recompute=False)
        print(f"Patterns for subject {subject}: {patterns.shape}")
        print(f"Patterns for subject {subject}: {patterns}")
        all_patterns.append(copy.deepcopy(patterns))

        # if len(all_contrib_scores) == 10:
        #     # Search-light
        #     avg_scores = np.asarray(all_contrib_scores).mean(axis=0)
        #     results_class.save_sensor_contrib_fig(avg_scores, epochs, "GROUP")
            
        #     # MNE
        #     results_class.average_sensor_contrib(all_patterns, epochs.info, epochs.times)
        
        # del fitted_time_decod
        # del epochs
        # gc.collect()
    

    combined_epochs = mne.concatenate_epochs(all_epochs, add_offset=True, verbose="ERROR")
    cluster_stats = analysis_class.get_cluster_stats(all_patterns, combined_epochs)

    import pickle
    with open("cluster_t_stats.pkl", "wb") as f:
        pickle.dump(cluster_stats, f)
    # with open("cluster_t_stats.pkl", "rb") as f:
    #     cluster_stats = pickle.load(f)

    

    results_class.vizualize_clusters(cluster_stats, combined_epochs)
    
    del all_contrib_scores
    del all_patterns
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
