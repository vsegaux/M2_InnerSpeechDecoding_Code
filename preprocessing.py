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

        raw_data = pp_handler.tag_faulty_trials(raw_data, N_S, N_B)
        
        raw_data = pp_handler.set_reference(raw_data)

        fitted_ica, filtered_raw = pp_handler.fit_configured_ica(raw_data)

        pp_handler.save_ica_solution(fitted_ica, N_S, N_B)

        # fitted_ica = pp_handler.load_ica_solution(N_S, N_B)

        fitted_and_excluded_ica = pp_handler.find_excluded_components_and_report(fitted_ica, raw_data, filtered_raw, N_S, N_B)

        pp_handler.save_ica_solution_with_excludes(fitted_and_excluded_ica, N_S, N_B)

        # fitted_and_excluded_ica =  pp_handler.load_ica_solution_with_excludes(N_S, N_B)

        # fitted_and_excluded_ica.apply(raw_data)

        # pp_handler.save_events_file(events, N_S, N_B)
        # # saves and deletes the 'memory'
        # pp_handler.save_baseline(baseline_epochs, N_S, N_B)
        # pp_handler.save_eeg(eeg_epochs, N_S, N_B)

        del raw_data
        del filtered_raw
        del events
        del fitted_ica
        del fitted_and_excluded_ica

pp_handler.adhoc_fixes()

# import mne
# # sub-01_ses-01_eeg-epo.fif
# # sub-01_ses-01_baseline-epo.fif
# path_mine = "./ds003626/derivatives/sub-01/ses-01/sub-01_ses-01_baseline-epo.fif"
# path_their = "./data/derivatives/sub-01/ses-01/sub-01_ses-01_baseline-epo.fif"
# my_epochs = mne.read_epochs(path_mine, verbose="ERROR")
# their_epochs = mne.read_epochs(path_their, verbose="ERROR")

# m_data = my_epochs.get_data()
# t_data = their_epochs.get_data()

# # Comparing the data
# print("Comparing my data with their data...")
# if m_data.shape != t_data.shape:
#     print("Data shapes differ:")
#     print(f"My data shape: {m_data.shape}")
#     print(f"Their data shape: {t_data.shape}")
# if not (m_data == t_data).all():
#     diff = m_data - t_data
#     print(f"Max difference: {diff.max()}")
#     print(f"Min difference: {diff.min()}")
#     print(f"Mean difference: {diff.mean()}")

#     # Displaying each min,max,mean for my data and their data for reference
#     print(f"My data - Max: {m_data.max()}, Min: {m_data.min()}, Mean: {m_data.mean()}")
#     print(f"Their data - Max: {t_data.max()}, Min: {t_data.min()}, Mean: {t_data.mean()}")