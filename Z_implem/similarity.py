from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import gc
from tqdm import tqdm
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
configs = list(Configuration.from_grid_json(args.cfg_path))

# Training loop, saving all estimators
for run_idx, cfg in enumerate(tqdm(configs, desc="Configuration loop")):
    tqdm.write(f"Processing for {cfg.test_condition} | {cfg.test_type} ...")

    data_loader = NietoDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_patterns = []
    all_matrixes = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        times = epochs.times

        # Saves estimator internally
        decoding_estimator = analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
        patterns = results_class.get_MNE_patterns(decoding_estimator, epochs, subject)
        results_class.plot_MNE_patterns(patterns, epochs, subject)
        all_patterns.append(patterns)

        if cfg.num_class_per_test_cond[cfg.test_condition] == 2 and cfg.test_type == "TIME":
            rot_angle_matrix = results_class.get_rotation_angle_matrix(patterns, epochs.times, subject)
            results_class.plot_angle_matrix(rot_angle_matrix, epochs.times, subject)
            all_matrixes.append(rot_angle_matrix)

        if len(all_patterns) == len(cfg.subjects):
            all_patterns = np.asarray(all_patterns)
            # print(f"All patterns shape: {all_patterns.shape}")
            # np.save(f"all_patterns.npy", all_patterns)
            # all_patterns = np.load(f"all_patterns.npy")
            clusters_and_pvals = results_class.get_pattern_significant_clusters(all_patterns, epochs)
            avg_patterns = np.mean(all_patterns, axis=0)
            results_class.plot_MNE_patterns(avg_patterns, epochs, "AVG", clusters_and_pvals=clusters_and_pvals)

            if cfg.num_class_per_test_cond[cfg.test_condition] == 2 and cfg.test_type == "TIME":
                all_matrixes = np.asarray(all_matrixes)
                p_values = results_class._p_values_for_3D_array(all_matrixes, chance_level=0.0)
                results_class.plot_angle_matrix(np.mean(all_matrixes, axis=0), epochs.times, "AVG", p_values=p_values)

        del epochs
        gc.collect()
        
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
