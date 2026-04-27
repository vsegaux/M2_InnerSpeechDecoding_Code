from handlers.config import Configuration
from handlers.data import NietoDataLoader
from handlers.analysis import AnalysisHandler
from handlers.results import ResultsHandler
import gc
from tqdm import tqdm
import argparse
import pandas as pd

do_generalize = False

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
        all_decoding_scores.append(subj_decoding_df)
        subj_generalization_df = None

        # Generalization
        if do_generalize:
            subj_generalization_df = analysis_class.run_decoding(epochs, subject, is_generalizing=True, use_cache=True)
            all_generalization_scores.append(subj_generalization_df)

        if cfg.test_type == "TFR_SEP":
            unique_freqs = subj_decoding_df["freq"].unique()
            for freq in unique_freqs:
                # Decoding
                results_class.plot_decoding_results(subj_decoding_df[subj_decoding_df["freq"] == freq], freq_label=freq)

                # Generalization
                if do_generalize:
                    results_class.plot_generalization_results(subj_generalization_df[subj_generalization_df["freq"] == freq], freq_label=freq)
        else:
            # Decoding
            results_class.plot_decoding_results(subj_decoding_df)

            # Generalization
            if do_generalize:
                results_class.plot_generalization_results(subj_generalization_df)

        del epochs
        gc.collect()

        if len(all_decoding_scores) == len(cfg.subjects):
            # Decoding
            full_decoding_df = pd.concat(all_decoding_scores, ignore_index=True)
            full_generalization_df = None

            # Generalization
            if do_generalize:
                full_generalization_df = pd.concat(all_generalization_scores, ignore_index=True)

            if cfg.test_type == "TFR_SEP":
                unique_freqs = full_decoding_df["freq"].unique()
                # freq_df_list = []
                for freq in unique_freqs:
                    # Decoding
                    freq_df = full_decoding_df[full_decoding_df["freq"] == freq]
                    times, sig_clusters = results_class.get_decoding_time_significant_mask(freq_df, significance_level=0.05)
                    results_class.plot_decoding_results(freq_df, sig_clusters=sig_clusters, freq_label=f"{freq}")
                    # freq_df_list.append(freq_df)
                # results_class.fig_handler.plot_scores(freq_df_list,
                #                                         curve_labels=[f"{key}" for key, val in cfg.tfr_freq_bands.items()],
                #                                         chance_level=(1.0 / cfg.num_class_per_test_cond[cfg.test_condition]),
                #                                         dir_override="IUDLR_TFR_same_fig")

                    # Generalization
                    if do_generalize:
                        freq_generalization_df = full_generalization_df[full_generalization_df["freq"] == freq]
                        p_values = results_class.get_generalization_p_values(freq_generalization_df)
                        results_class.plot_generalization_results(freq_generalization_df, p_values=p_values, freq_label=f"{freq}")

                
                # avg for all frequencies -- Decoding
                avg_dec_df = full_decoding_df.groupby(["subject", "time", "condition"], as_index=False)["score"].mean()
                times, sig_clusters_avg = results_class.get_decoding_time_significant_mask(avg_dec_df, significance_level=0.05)
                results_class.plot_decoding_results(avg_dec_df, sig_clusters=sig_clusters_avg, freq_label="AVG_TFR")

                # avg for all frequencies -- Generalization
                if do_generalize:
                    avg_gen_df = full_generalization_df.groupby(["subject", "train_time", "test_time"], as_index=False)["score"].mean()
                    p_values_avg = results_class.get_generalization_p_values(avg_gen_df)
                    results_class.plot_generalization_results(avg_gen_df, p_values=p_values_avg, freq_label="AVG_TFR")

            else:
                # Decoding
                times, sig_clusters = results_class.get_decoding_time_significant_mask(full_decoding_df, significance_level=0.05)
                results_class.plot_decoding_results(full_decoding_df, sig_clusters=sig_clusters)

                # Generalization
                if do_generalize:
                    p_values = results_class.get_generalization_p_values(full_generalization_df)
                    results_class.plot_generalization_results(full_generalization_df, p_values=p_values)
        
    del all_decoding_scores
    del all_generalization_scores
    del data_loader
    del analysis_class
    del results_class
    gc.collect()
