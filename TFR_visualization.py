from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from tqdm import tqdm
import argparse
import gc
from script_handlers.validation import validate_analysis_inputs, raise_if_missing


parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
cfg = Configuration.from_json(args.cfg_path)

missing = validate_analysis_inputs(cfg)
try:
    raise_if_missing(missing, f"TFR visualization")
except Exception as e:
    print(f"[WARN] Validation issue with configuration: {e}")

grid_results_summary = []

if cfg.DBG: print(cfg)
data_loader = EEGDataLoader(cfg)

for subject in tqdm(cfg.subjects, desc=f"Subjects"):
    epochs = data_loader.load_subject_epochs(subject, visualize_tfr=True, force_default=False)

    del epochs
    gc.collect()