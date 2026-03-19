from script_handlers.config_handler import PreProcessingConfiguration
from script_handlers.preprocess_handler import PreProcessingHandler
from script_handlers.validation import validate_preprocessing_inputs, raise_if_missing
from tqdm import tqdm
import argparse
import gc

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")

cfg = PreProcessingConfiguration.from_json(args.cfg_path)
pp_handler = PreProcessingHandler(cfg)

missing = validate_preprocessing_inputs(cfg, require_annotations=True, require_filtered_raw=True)
raise_if_missing(missing, "data_inspection")

print(cfg)
for N_S in tqdm(cfg.subjects, desc="Subjects"):
    gc.collect() # garbage collector
    # if N_S != 6: continue
    for N_B in tqdm(cfg.sessions, desc="Sessions", leave=False):
        # if N_B != 3: continue

        # raw_data = pp_handler.get_raw_data(N_S, N_B)
        raw_data = pp_handler.get_raw_filtered(N_S, N_B, "raw_filtered_eeg.fif")

        annotations, bads = pp_handler.get_annotattions_and_bads(N_S, N_B)

        raw_data = pp_handler.append_annotations_and_bad_channels(raw_data, annotations, bads)

        # annotated_data, _ = pp_handler.correct_events_and_apply_montage(raw_data, N_S, N_B)
        # annotated_data = pp_handler.tag_faulty_trials(annotated_data, N_S, N_B)

        # raw_data = pp_handler.apply_configured_filtering(raw_data)

        filtered_annotated_raw = pp_handler.interactive_inspection(raw_data, N_S, N_B)

        # filtered_annotated_raw = pp_handler.automatic_inspection(raw_data, N_S, N_B)

        # Saving alongside the raw .bdf file
        # Saving in a .npy file as a dict with keys "annotations" and "bads"
        pp_handler.save_annotations_and_bads(filtered_annotated_raw, N_S, N_B)
        # pp_handler.save_updated_raw(raw_data, N_S, N_B, "raw_filtered_eeg.fif")

        if 'raw_data' in locals(): raw_data._data = None 
        del raw_data
        # del filtered_raw
        # del annotated_data
        # del events

