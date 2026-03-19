from script_handlers.config_handler import PreProcessingConfiguration
from script_handlers.preprocess_handler import PreProcessingHandler
from script_handlers.validation import validate_preprocessing_inputs, raise_if_missing, config_snapshot
from tqdm import tqdm
import argparse
import gc
import numpy as np

def preprocess_raw_data(cfg):
    pp_handler = PreProcessingHandler(cfg)
    for N_S in tqdm(cfg.subjects, desc="Subjects"):
        gc.collect() # garbage collector
        for N_B in tqdm(cfg.sessions, desc="Sessions", leave=False):
            print("Subject: " + str(N_S))
            print("Session: " + str(N_B))

            raw_data = pp_handler.get_raw_data(N_S, N_B)

            raw_data, events = pp_handler.correct_events_and_apply_montage(raw_data, N_S, N_B)

            # Previously saving EMG channels here.
            # But we are now annotating them with bad periods so they keep aligned with the EEG data.

            annotations, bads = pp_handler.get_annotattions_and_bads(N_S, N_B)

            raw_data = pp_handler.append_annotations_and_bad_channels(raw_data, annotations, bads)

            emg_epochs = pp_handler.get_emg_epochs(raw_data)
            pp_handler.save_emg(emg_epochs, N_S, N_B)

            if 'emg_epochs' in locals(): emg_epochs._data = None 
            del emg_epochs

            del annotations, bads
            gc.collect()

            ready_to_apply_ica = pp_handler.load_ica_solution_with_excludes(N_S, N_B)

            exg_idx_file = pp_handler.get_ica_folder_and_file_name(N_S, N_B, f"mouth_excluded.npy")
            eMg_idx = np.load(exg_idx_file)
            print(f"\nICA exluded indices before removing EMG:\n{ready_to_apply_ica.exclude}")
            ready_to_apply_ica.exclude = [idx for idx in ready_to_apply_ica.exclude if idx not in eMg_idx]
            print(f"\nICA exluded indices after removing EMG:\n{ready_to_apply_ica.exclude}")

            if cfg.DBG: print(f"S{N_S}_B{N_B}: Excluding Independent Components: {ready_to_apply_ica.exclude}")

            raw_data.info['bads'].extend(pp_handler.exg_channels)
            if pp_handler.config.DBG: print(f"Applying ICA with excluded channels (BADs + EXG):\n{raw_data.info['bads']}\n")
            raw_data = ready_to_apply_ica.apply(raw_data, verbose=False)
            raw_data.info['bads'] = [ch for ch in raw_data.info['bads'] if ch not in pp_handler.exg_channels]
            if pp_handler.config.DBG: print(f"Done with ICA. Restored excluded channels (BADs):\n{raw_data.info['bads']}\n")

            raw_data = pp_handler.set_reference(raw_data)

            raw_data = pp_handler.interpolate_bad_channels(raw_data)

            raw_data = pp_handler.apply_configured_filtering(raw_data)

            # raw_data.plot(block=True, verbose=False, scalings={'eeg':150e-6})

            eeg_epochs = pp_handler.get_eeg_epochs(raw_data)

            # Fetch kept events indices
            kept_indices = eeg_epochs.selection
            pp_handler.save_events_file(events, kept_indices, N_S, N_B)
            pp_handler.save_eeg(eeg_epochs, N_S, N_B)

            if 'raw_data' in locals(): raw_data._data = None 
            del raw_data
            if 'eeg_epochs' in locals(): eeg_epochs._data = None 
            del eeg_epochs
            del ready_to_apply_ica

# def compute_TFR(cfg):
#     from script_handlers.data_handler import EEGDataLoader
#     data_handler = EEGDataLoader(cfg)

#     for N_S in tqdm(cfg.subjects, desc="Subjects"):
#         epochs = data_handler.load_subject_epochs(N_S)
#         tfr = data_handler.compute_tfr_from_epochs(epochs, decim=1)

#         data_handler.save_subject_tfr(tfr, N_S)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)
    parser.add_argument("--tfr", action="store_true", help="Compute TFR")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print resolved output paths without processing")
    args = parser.parse_args()

    print(f"Loading configuration file from file: {args.cfg_path}")

    if not args.tfr:
        pp_cfg = PreProcessingConfiguration.from_json(args.cfg_path)

        missing = validate_preprocessing_inputs(pp_cfg, require_annotations=True, require_ica=True)
        raise_if_missing(missing, "preprocessing")

        preprocess_raw_data(pp_cfg)
    # else:
    #     data_cfg = Configuration.from_json(args.cfg_path)
    #     compute_TFR(data_cfg)

    
