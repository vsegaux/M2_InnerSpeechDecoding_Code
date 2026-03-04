from script_handlers.config_handler import PreProcessingConfiguration
from script_handlers.preprocess_handler import PreProcessingHandler
from tqdm import tqdm
import argparse
import gc

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial

def process_single_session(session_info, cfg_path):
    N_S, N_B = session_info
    
    cfg = PreProcessingConfiguration.from_json(cfg_path)
    pp_handler = PreProcessingHandler(cfg)
    
    try:
        raw_data = pp_handler.get_raw_data(N_S, N_B)

        annotations, bads = pp_handler.get_annotattions_and_bads(N_S, N_B)

        raw_data, _ = pp_handler.correct_events_and_apply_montage(raw_data, N_S, N_B)

        # Add annotations from the EMG report file
        # Already included in the annotations loaded from the .npy file
        # raw_data = pp_handler.tag_faulty_trials(raw_data, N_S, N_B)
        # Get annotations and bad channels from the annotations .npy:
        raw_data = pp_handler.append_annotations_and_bad_channels(raw_data, annotations, bads)

        # Fitting ICA on the filtered data (1Hz high-pass; 50Hz notch) 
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
        gc.collect()
        
        return f"Success: Sub {N_S} Sess {N_B}"
    except Exception as e:
        return f"Failed: Sub {N_S} Sess {N_B} with error {str(e)}"

if __name__ == "__main__": # Mandatory for 'spawning' subprocesses

    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_path", type=str)

    args = parser.parse_args()

    print(f"Loading configuration file from file: {args.cfg_path}")

    config_class = PreProcessingConfiguration.from_json(args.cfg_path)

    tasks = [(s, b) for s in config_class.subjects for b in config_class.sessions]

    # # removing subject 4, session 1 and 2 as they were already completed before
    # tasks = [task for task in tasks if not (task[0] == 4 and task[1] in [1, 2])]
    # print(tasks)

    # Limiting workers for RAM usage
    num_workers = 2 # max(1, multiprocessing.cpu_count() - 2)
    
    print(f"Starting parallel processing with {num_workers} workers...")
    
    # Use a partial to keep the cfg_path constant
    worker_func = partial(process_single_session, cfg_path=args.cfg_path)
    
    with ProcessPoolExecutor(max_workers=num_workers,
                            mp_context=multiprocessing.get_context('spawn'), # Creates a fresh subprocess
                            max_tasks_per_child=1 # So each subprocess is killed to prevent excessive RAM usage
                            ) as executor:
        results = list(tqdm(executor.map(worker_func, tasks), total=len(tasks)))

    for res in results:
        print(res)
