from script_handlers.config_handler import PreProcessingConfiguration
from script_handlers.preprocess_handler import PreProcessingHandler
from tqdm import tqdm
import argparse
import gc

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")

cfg = PreProcessingConfiguration.from_json(args.cfg_path)
pp_handler = PreProcessingHandler(cfg)

print(cfg)
for N_S in tqdm(cfg.subjects, desc="Subjects"):
    gc.collect() # garbage collector
    for N_B in tqdm(cfg.sessions, desc="Sessions", leave=False):
        gc.collect() # garbage collector
        print("Subject: " + str(N_S))
        print("Session: " + str(N_B))

        raw_data = pp_handler.get_raw_data(N_S, N_B)

        annotated_data = pp_handler.get_annotated_data(N_S, N_B, "updated_eeg.fif") # "automatic_eeg.fif"

        # TODO: Filter EXG channels from the bad ones in the automatic_eeg.fif

        raw_data = pp_handler.set_reference(raw_data)

        # Get annotations and bad channels from the annotated data:
        raw_data = pp_handler.copy_annotations(raw_data, annotated_data)

        if 'annotated_data' in locals(): annotated_data._data = None 
        del annotated_data

        ica, filtered_raw = pp_handler.fit_configured_ica(raw_data)

        pp_handler.save_ica_solution(ica, N_S, N_B)

        # ica = pp_handler.load_ica_solution(N_S, N_B)

        fitted_and_excluded_ica = pp_handler.find_excluded_components_and_report(ica, raw_data, filtered_raw, N_S, N_B)

        pp_handler.save_ica_solution_with_excludes(fitted_and_excluded_ica, N_S, N_B)

        if 'raw_data' in locals(): raw_data._data = None 
        del raw_data
        if 'filtered_raw' in locals(): filtered_raw._data = None 
        del filtered_raw
        if 'ica' in locals(): ica._data = None 
        del ica
        if 'fitted_and_excluded_ica' in locals(): fitted_and_excluded_ica._data = None 
        del fitted_and_excluded_ica

