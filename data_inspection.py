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
    # if N_S != 6: continue
    for N_B in tqdm(cfg.sessions, desc="Sessions", leave=False):
        # if N_B != 3: continue
        # print("Subject: " + str(N_S))
        # print("Session: " + str(N_B))

        # raw_data = pp_handler.get_raw_data(N_S, N_B)

        annotated_data = pp_handler.get_annotated_data(N_S, N_B, "updated_eeg.fif")

        annotated_data, _ = pp_handler.correct_events_and_apply_montage(annotated_data, N_S, N_B)
        annotated_data = pp_handler.tag_faulty_trials(annotated_data, N_S, N_B)

        # filtered_raw = pp_handler.apply_configured_filtering(raw_data)

        filtered_annotated_raw = pp_handler.interactive_inspection(annotated_data, N_S, N_B)

        # filtered_annotated_raw = pp_handler.automatic_inspection(filtered_raw, N_S, N_B)

        # Saving alongside the raw .bdf file
        # pp_handler.save_updated_raw(filtered_annotated_raw, N_S, N_B, "strict_updated_eeg.fif") # "automatic_eeg.fif"

        # del raw_data
        # del filtered_raw
        del filtered_annotated_raw
        # del events

