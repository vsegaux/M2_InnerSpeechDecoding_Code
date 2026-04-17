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
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        times = epochs.times

        # Saves estimator internally
        decoding_estimator = analysis_class.fit_decoding_model(epochs, subject, is_generalizing=False)
        patterns = results_class.get_MNE_patterns(decoding_estimator, epochs, subject)
        results_class.plot_MNE_patterns(patterns, epochs, subject)
        all_patterns.append(patterns)

        if len(all_patterns) == len(cfg.subjects):
            all_patterns = np.asarray(all_patterns)
            avg_patterns = np.mean(all_patterns, axis=0)
            # TODO: Significance?
            results_class.plot_MNE_patterns(avg_patterns, epochs, "AVG")

        del epochs
        gc.collect()
        
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
