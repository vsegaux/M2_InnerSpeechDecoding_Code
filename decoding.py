import pandas as pd
from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler
import gc
import numpy as np
from tqdm import tqdm
import argparse
import datetime
from pathlib import Path
from lib.utils import ensure_dir
from script_handlers.validation import validate_analysis_inputs, raise_if_missing

def decoding(cfg : Configuration) -> pd.DataFrame:
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    # Runs sliding estimator decoding and save the results and accuracy over time.
    all_subj_data = []
    for subject in tqdm(cfg.subjects, desc=f"Decoding subjects", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)
        subj_mean_score = analysis_class.run_decoding(epochs, subject)
        times = None if epochs is None else (epochs[0].times if isinstance(epochs, list) else epochs.times)
        subj_df = analysis_class.format_results(subj_mean_score, times, subject)
        all_subj_data.append(subj_df)

        del epochs
        gc.collect() # garbage collector

    trial_df = pd.concat(all_subj_data, ignore_index=True)
    results_class.plot_group_results(trial_df)
    metrics = results_class.compute_metrics(trial_df)

    summary_df = pd.DataFrame([metrics])
    del data_loader
    del analysis_class
    del results_class

    return summary_df

def sensor_contribution_searchlight(cfg : Configuration):
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_contrib_scores = []
    for subject in tqdm(cfg.subjects, desc=f"Sliding estimator fitting", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)

        # ajd_sensors_contrib_scores = analysis_class.get_adjacent_sensors_scores(epochs, subject)
        ajd_sensors_contrib_scores = analysis_class.get_zone_sensors_scores(epochs, subject)
        all_contrib_scores.append(ajd_sensors_contrib_scores)
        
        results_class.save_sensor_contrib_fig(ajd_sensors_contrib_scores, epochs, subject)


        if len(all_contrib_scores) == 10:
            print(f"Shape of average scores: {np.asarray(all_contrib_scores).shape}")
            avg_scores = np.asarray(all_contrib_scores).mean(axis=0)
            print(f"Shape of average scores: {avg_scores.shape}")
            results_class.save_sensor_contrib_fig(avg_scores, epochs, "GROUP")
        del epochs
        gc.collect() # garbage collector

    del data_loader
    del analysis_class
    del results_class

    return

def sensor_contribution_MNE(cfg : Configuration):
    data_loader = EEGDataLoader(cfg)
    analysis_class = AnalysisHandler(cfg)
    results_class = ResultsHandler(cfg)

    all_patterns = []
    for subject in tqdm(cfg.subjects, desc=f"Sliding estimator fitting", leave=False):
        epochs = data_loader.load_subject_epochs(subject, force_compute=True)

        fitted_time_decod = analysis_class.fit_decoding_model(epochs, subject, force_recompute=False)
        patterns = results_class.get_sensor_contrib(fitted_time_decod, epochs, subject, force_recompute=False)
        all_patterns.append(patterns)

        if len(all_patterns) == 10:
            results_class.average_sensor_contrib(all_patterns, epochs.info, epochs.times)
        del epochs
        gc.collect() # garbage collector

    del data_loader
    del analysis_class
    del results_class

    return


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)
    parser.add_argument("--decoding", action="store_true")
    parser.add_argument("--sensor_contrib", action="store_true")
    parser.add_argument("--SL", action="store_true")
    args = parser.parse_args()


    cfg = Configuration.from_json(args.cfg_path)
    missing = validate_analysis_inputs(cfg)
    try:
        raise_if_missing(missing, f"given config")
    except Exception as e:
        print(f"[WARN] Validation issue for config: {e}")


    res_folder = Path(cfg.results_path)
    ensure_dir(str(res_folder))


    if args.decoding:
        print(f"Running decoding analysis...")
        summary_df = decoding(cfg)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = f"{res_folder}/DECODING_{timestamp}.csv"
        summary_df.to_csv(file_path, index=False)
        gc.collect()
    if args.sensor_contrib:
        if args.SL:
            print(f"Running searchlight analysis...")
            sensor_contribution_searchlight(cfg)
            gc.collect()
        else:
            print(f"Running MNE-style sensor contribution analysis...")
            sensor_contribution_MNE(cfg)
            gc.collect()