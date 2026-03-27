import pandas as pd
from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
from script_handlers.validation import validate_analysis_inputs, raise_if_missing
import gc
from tqdm import tqdm
import argparse

def estimator_metrics(cfg: Configuration):
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_results = []
    epochs_info = None

    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, type="EEG")
        if epochs_info is None:
            epochs_info = epochs[0].info if isinstance(epochs, list) else epochs.info

        # print(f"epochs type: {type(epochs)}")

        train_epochs, test_epochs = analysis_class.split_epochs(epochs, train_ratio=0.8)
        # train and test epochs can be either list of epoch objects, or directly epochs objects.
        # train_epochs = list(train_epochs)
        # test_epochs = list(test_epochs)
        # print(len(train_epochs))
        # print(f"Train epochs type: {type(train_epochs)}")
        # input()
        fitted_time_decod = analysis_class.fit_decoding_model(train_epochs, subject, force_recompute=False)
        # fitted_time_decod can be a list of SlidingEstimator
        results = results_class.get_model_predictions(fitted_time_decod, test_epochs, subject, force_recompute=False)
        results_df = results_class.results_to_csv(results, test_epochs, subject)
        all_results.append(results_df)
        
        del epochs
        del fitted_time_decod
        gc.collect()
    
    group_df = pd.concat(all_results, ignore_index=True)
    results_class.evaluate_results(group_df)
    

def sensor_contribution(cfg: Configuration):
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_patterns = []
    all_angles = []
    epochs_info = None
    epochs_times = None

    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, type="EEG")
        if epochs_info is None:
            epochs_info = epochs[0].info if isinstance(epochs, list) else epochs.info
            epochs_times = epochs[0].times if isinstance(epochs, list) else epochs.times

        # cosmomvpa-style
        # ajd_sensors_contrib_scores = analysis_class.get_adjacent_sensors_scores(epochs, subject)
        # results_class.save_sensor_contrib_fig(ajd_sensors_contrib_scores, epochs, subject)

        # MNE-Style
        fitted_time_decod = analysis_class.fit_decoding_model(epochs, subject, force_recompute=False)
        # fitted_time_decod can be a list of SlidingEstimator
        patterns = results_class.get_sensor_contrib(fitted_time_decod, epochs, subject, force_recompute=True)
        # rot_angles = results_class.get_rotation_angle_matrix(patterns, epochs_times, subject)
        all_patterns.append(patterns)
        # all_angles.append(rot_angles)

        del epochs
        del fitted_time_decod
        gc.collect()

    # TODO: handle list of list in TFR case!
    # results_class.average_rotation_angles(all_angles, epochs_times)
    results_class.average_sensor_contrib(all_patterns, epochs_info, epochs_times)
    del all_patterns
    del data_loader
    del analysis_class
    del results_class
    gc.collect()


def generalization(cfg: Configuration):
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    epochs_info = None
    epoch_times = None
    all_generalization_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Subject loop", leave=False):
        epochs = data_loader.load_subject_epochs(subject, type="EEG")
        if epochs_info is None:
            epochs_info = epochs.info
            epoch_times = epochs.times

        # Generalization Matrix
        generalization_scores = analysis_class.run_temporal_generalization(epochs, subject, force_recompute=True)
        all_generalization_scores.append(generalization_scores)

        results_class.plot_TGM(subject, generalization_scores, epochs)

        if 'epochs' in locals(): epochs._data = None 
        del epochs
        gc.collect()

    results_class.average_generalization(all_generalization_scores, epoch_times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)

    args = parser.parse_args()

    print(f"Loading configuration file from file: {args.cfg_path}")
    cfg = Configuration.from_json(args.cfg_path)

    missing = validate_analysis_inputs(cfg)
    raise_if_missing(missing, "generalization")

    print(cfg)
    
    # estimator_metrics(cfg)
    print("\nRunning sensor contribution analysis...")
    sensor_contribution(cfg)
    # gc.collect()
    # print("\nRunning temporal generalization analysis...")
    # generalization(cfg)
    