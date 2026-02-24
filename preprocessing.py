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
        print("Subject: " + str(N_S))
        print("Session: " + str(N_B))

        raw_data = pp_handler.get_raw_data(N_S, N_B)

        raw_data, events = pp_handler.correct_events_and_apply_montage(raw_data, N_S, N_B)

        annotated_data = pp_handler.get_annotated_data(N_S, N_B, "strict_updated_eeg.fif") # "automatic_eeg.fif"

        raw_data = pp_handler.append_annotations_and_bad_channels(raw_data, annotated_data)

        if 'annotated_data' in locals(): annotated_data._data = None 
        del annotated_data
        gc.collect()

        raw_data = pp_handler.apply_configured_filtering(raw_data)

        ready_to_apply_ica = pp_handler.load_ica_solution_with_excludes(N_S, N_B)

        if cfg.DBG: print(f"S{N_S}_B{N_B}: Excluding Independent Components: {ready_to_apply_ica.exclude}")

        raw_data = ready_to_apply_ica.apply(raw_data)

        raw_data = pp_handler.interpolate_bad_channels(raw_data)

        eeg_epochs = pp_handler.get_eeg_epochs(raw_data)

        exg_epochs = pp_handler.get_exg_epochs(raw_data)

        # Fetch kept events indices
        kept_indices = eeg_epochs.selection
        pp_handler.save_events_file(events, kept_indices, N_S, N_B)
        pp_handler.save_eeg(eeg_epochs, N_S, N_B)
        pp_handler.save_exg(exg_epochs, N_S, N_B)

        if 'raw_data' in locals(): raw_data._data = None 
        del raw_data
        if 'eeg_epochs' in locals(): eeg_epochs._data = None 
        del eeg_epochs
        del ready_to_apply_ica
