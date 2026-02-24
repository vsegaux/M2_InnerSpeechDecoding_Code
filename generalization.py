import pandas as pd
from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
from tqdm import tqdm
import argparse
from pathlib import Path

import json

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
cfg = Configuration.from_json(args.cfg_path)

# # TODO: cleanup? should be handled properly...
# with open(args.cfg_path) as f:
#     dat = json.load(f)
#     GS_folder = Path(dat['results_path'], dat['data_type'] or "")


if cfg.DBG: print(cfg)

data_loader = EEGDataLoader(cfg)
analysis_class = AnalysisHandler(cfg)
results_class = ResultsHandler(cfg)

# all_epochs = []
# all_patterns = []
# epochs_info = None
# epoch_start_time = None
epoch_times = None
all_generalization_scores = []

for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
    # epochs = data_loader.load_subject_epochs(subject, type="EEG")
    # if epochs_info is None:
    #     epochs_info = epochs.info
    #     epoch_start_time = epochs.times[0]
    # all_epochs.append(epochs)

    if epoch_times is None:
        epochs = data_loader.load_subject_epochs(subject, type="EEG")
        epoch_times = epochs.times
        del epochs

    # cosmomvpa-style
    # ajd_sensors_contrib_scores = analysis_class.get_adjacent_sensors_scores(epochs, subject)
    # ajd_sensors_contrib_scores = analysis_class.load_adjacent_sensors_scores(subject)
    # sensor_contrib_fig = results_class.save_sensor_contrib_fig(ajd_sensors_contrib_scores, epochs, subject)

    # MNE-Style
    # fitted_time_decod = analysis_class.fit_decoding_model(epochs)
    # sensor_contrib_fig, patterns = results_class.get_sensor_contrib(fitted_time_decod, epochs, subject)
    # all_patterns.append(patterns)
    
    # Generalization Matrix
    # generalization_scores = analysis_class.run_temporal_generalization(epochs, subject)
    generalization_scores = analysis_class.load_generalization_scores(subject)
    all_generalization_scores.append(generalization_scores)

    # results_class.plot_TGM(subject, generalization_scores, epochs)

# results_class.average_sensor_contrib(all_patterns, epochs_info, epoch_start_time)

# group_scores = analysis_class.run_GROUP_temporal_generalization(all_epochs)
# results_class.plot_TGM(subject, group_scores, epochs, "GROUP")

results_class.average_generalization(all_generalization_scores, epoch_times)
    


# import datetime
# timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
# file_path = f"{GS_folder}/GS_{timestamp}.csv"
# summary_df.to_csv(file_path, index=False)