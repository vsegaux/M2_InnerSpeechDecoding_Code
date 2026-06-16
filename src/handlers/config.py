from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import itertools
import json

from handlers.path import ensure_dir

@dataclass
class Configuration:

    subjects: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    sessions: List[int] = field(default_factory=lambda: [1, 2, 3])
    test_condition: str = "PUD"  # Options: "PUD", "PUL", "PUR", "PDL", "PDR", "PLR", "PUDLR"
                                 #          "IUD", "IUL", "IUR", "IDL", "IDR", "ILR", "IUDLR"
    test_type: str = "TIME" # "TFR" for time-freq, TFR_SEP for time-freq with separate frequency bands computation
    
    stim_onset: float = 0
    stim_offset: float = 0.5

    t_start: float = -0.5
    t_end: float = 3.0
    baseline: Optional[Tuple[float, float]] = (-0.3, -0.1) # Early baseline is very noisy
    avg_n_trials: Optional[int] = None
    ds_rate_avg: Optional[int] = None # Final downsampling rate, obtained by averaging appropriatly over times
    ds_decim: Optional[int] = 2 # For speed
    
    classifier_type: str = "logistic"  # Options: "logistic", "svm", "lda"
    logistic_C: float = 1.0 # Smaller => stronger regularization
    logistic_penalty: str = "l2" # Options: "l1", "l2", "elasticnet", "none"
    logistic_class_weight: Optional[str] = "balanced" # Options: None, "balanced"
    cv_folds: int = 4
    pca_components: Optional[float] = None # [0, 1], the amount of variance that needs to be explained is greater than the percentage specified
    hilbert: bool = True
    hilbert_env: bool = False # Hilbert envelop

    # TFR parameters
    tfr_method: str = "morlet"
    tfr_fmin: float = 4.0
    tfr_fmax: float = 31.0
    tfr_baseline_mode: str = "logratio"
    tfr_decim: int = 1
    tfr_n_jobs: int = 8
    tfr_band_average : bool = True
    tfr_freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "Theta": (4, 7),
        "Alpha": (8, 13),
        "Beta": (14, 31),
    })
    tfr_induced : bool = True

    # CNN parameters
    cnn_out_chans: int = 16
    cnn_inner_features: int = 8
    cnn_lr: float = 0.01
    cnn_max_epochs: int = 20
    cnn_batch_size: int = 32
    
    save_fig: bool = True
    data_path: Path = Path("./data")
    results_path: Path = Path("./results")
    res_folder_name_base: str = ""
    data_type: Optional[str] = None
    parametric_path: str = "" # Used to store all the parameters in a string, to identify figures...

    eeg_layout: str = "biosemi128"

    DBG: bool = False

    num_class_per_test_cond: dict = field(default_factory=lambda: {
        "PUD": 2,
        "PUL": 2,
        "PUR": 2,
        "PDL": 2,
        "PDR": 2,
        "PLR": 2,
        "IUD": 2,
        "ILR": 2,
        "IUL": 2,
        "IUR": 2,
        "IDL": 2,
        "IDR": 2,
        "PUDLR": 4,
        "IUDLR": 4,
    })

    class_name_per_test_cond: dict = field(default_factory=lambda: {
        "PUD": ["pronounced/up", "pronounced/down"],
        "PUL": ["pronounced/up", "pronounced/left"],
        "PUR": ["pronounced/up", "pronounced/right"],
        "PDL": ["pronounced/down", "pronounced/left"],
        "PDR": ["pronounced/down", "pronounced/right"],
        "PLR": ["pronounced/left", "pronounced/right"],
        "IUD": ["inner/up", "inner/down"],
        "ILR": ["inner/left", "inner/right"],
        "IUL": ["inner/up", "inner/left"],
        "IUR": ["inner/up", "inner/right"],
        "IDL": ["inner/down", "inner/left"],
        "IDR": ["inner/down", "inner/right"],
        "PUDLR": ["pronounced/up", "pronounced/down", "pronounced/right", "pronounced/left"],
        "IUDLR": ["inner/up", "inner/down", "inner/right", "inner/left"]
    })
    
    def _build_short_parametric_path(self) -> str:
        return f"{self.test_condition}_{self.test_type}"

    def _build_full_parametric_path(self) -> str:
        parts = [self.test_condition, self.test_type, self.classifier_type]

        if "TFR" in self.test_type and self.tfr_induced:
            parts.append(f"INDUCED")
        if "TFR" in self.test_type and self.tfr_band_average:
            parts.append(f"BA")

        if self.pca_components is not None:
            parts.append(f"PCA{self.pca_components}")
        if self.hilbert and self.test_type == "TIME":
            parts.append("hilbert" if not self.hilbert_env else "hilbertEnv")

        if self.avg_n_trials is not None:
            parts.append(f"AVG{self.avg_n_trials}")
        if self.ds_rate_avg is not None:
            parts.append(f"DS{self.ds_rate_avg}")
        if self.ds_decim is not None:
            parts.append(f"DECIM{self.ds_decim}")
        if self.logistic_C is not None and self.classifier_type == "logistic":
            parts.append(f"C{self.logistic_C}")
        if self.logistic_penalty is not None and self.classifier_type == "logistic":
            parts.append(f"{self.logistic_penalty}")
        if self.logistic_class_weight is not None and self.classifier_type == "logistic":
            parts.append(f"{self.logistic_class_weight}")
        if self.cnn_out_chans is not None and self.classifier_type == "cnn":
            parts.append(f"CNN{self.cnn_out_chans}")
        if self.cnn_batch_size is not None and self.classifier_type == "cnn":
            parts.append(f"BS{self.cnn_batch_size}")
        if self.cnn_inner_features is not None and self.classifier_type == "cnn":
            parts.append(f"Feat{self.cnn_inner_features}")
        if self.cnn_lr is not None and self.classifier_type == "cnn":
            parts.append(f"LR{self.cnn_lr}")
        if self.cnn_max_epochs is not None and self.classifier_type == "cnn":
            parts.append(f"E{self.cnn_max_epochs}")

        return "_".join(str(p) for p in parts if str(p) != "")

    def __post_init__(self):
        if isinstance(self.baseline, list):
            self.baseline = tuple(self.baseline)

        self.res_folder_name_base = self._build_short_parametric_path()
        self.parametric_path = self._build_full_parametric_path()
        self.results_path = Path(self.results_path, self.data_type or "", self.res_folder_name_base, self.parametric_path)
        if self.DBG: print(f"\nCreating result folder: {self.results_path}")
        ensure_dir(self.results_path)
        self.to_json(self.results_path / "config.json")

    def __str__(self): # Better print
        header = f"{' CONFIGURATION ':=^30}"
        footer = "=" * 30
        
        lines = [header]
        for f in fields(self):
            value = getattr(self, f.name)
            display_val = "None" if value is None else value
            lines.append(f"{f.name: <18} | {display_val}")
        
        lines.append(footer)
        return "\n".join(lines)
    
    def recompute(self, dir_override=None):
        self.res_folder_name_base = self._build_short_parametric_path()
        self.parametric_path = self._build_full_parametric_path()
        self.results_path = Path(self.results_path.parent.parent, self.res_folder_name_base, self.parametric_path)
        # self.results_path = self.results_path.parent / f"{self.test_condition}_{self.test_type}"
        if dir_override is not None:
            self.results_path = self.results_path.parent.parent / dir_override
        ensure_dir(self.results_path)

    @staticmethod
    def from_json(file_path: str):
        with open(file_path, 'r') as f:
            data = json.load(f)

        # JSON lists become tuples where needed for type consistency.
        if "baseline" in data and data["baseline"] is not None:
            data["baseline"] = tuple(data["baseline"])

        if "tfr_freq_bands" in data and data["tfr_freq_bands"] is not None:
            data["tfr_freq_bands"] = {
                k: tuple(v) if isinstance(v, list) else v
                for k, v in data["tfr_freq_bands"].items()
            }

        return Configuration(**data)

    def to_json(self, file_path: str):
        data = {
                k: (str(v) if isinstance(v, Path) else v) 
                for k, v in self.__dict__.items() 
                if k not in ['class_per_condition', 'subjects', 'sessions']
            }
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)

    @classmethod
    def from_grid_json(cls, file_path: str):
        with open(file_path, 'r') as f:
            grid_data = json.load(f)

        keys = grid_data.keys()
        # 'subjects' and 'sessions' are lists but need to be kept as they are.
        # parsing the rest of the list parameters to create a grid search array
        values = [v if isinstance(v, list) and k != "subjects" and k != "sessions" else [v] 
                  for k, v in grid_data.items()]

        for combination in itertools.product(*values):
            yield cls(**dict(zip(keys, combination)))


@dataclass
class PreProcessingConfiguration:

    subjects: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    sessions: List[int] = field(default_factory=lambda: [1, 2, 3])

    data_dir: Path = Path("./ds003626")
    save_dir: Path = data_dir / "derivatives"
    ica_dir: Path = Path("./ds003626/derivatives/ICA")
    folder_name_base: str = ""

    filter_bool: bool = False
    low_cut : Optional[float] = 0.1 # If None: no high-pass
    high_cut : Optional[float] = 100 # If None: no low-pass

    notch_bool : bool = False # Notch 50 Hz

    baseline_bool : bool = True

    ds_rate: int = 4

    ica_bool: bool = True
    ica_components: Optional[float] = 0.9999 # selects the smallest number of components required to explain the cumulative variance of the data greater than 'ica_components'
    ica_method: str =  "picard" # default ICA would be 'fastica'
    ica_fit_params = dict(extended=True) # for extended 'infomax' or 'picard' method
    ica_random_state: int = 23

    DBG: bool = False

    def __post_init__(self):
        self.folder_name_base = f"LC{self.low_cut}_HC{self.high_cut}_Notch_{self.notch_bool}_DS{self.ds_rate}_ICA{self.ica_bool}_Baseline{self.baseline_bool}"
        self.save_dir = Path(self.save_dir) / self.folder_name_base
        if self.DBG: print(f"\nCreating result folder: {self.save_dir}")
        ensure_dir(self.save_dir)
        self.to_json(self.save_dir / "config.json")

    def __str__(self): # Better print
        header = f"{' CONFIGURATION ':=^30}"
        footer = "=" * 30
        
        lines = [header]
        for f in fields(self):
            value = getattr(self, f.name)
            display_val = "None" if value is None else value
            lines.append(f"{f.name: <18} | {display_val}")
        
        lines.append(footer)
        return "\n".join(lines)

    @staticmethod
    def from_json(file_path: str):
        with open(file_path, 'r') as f:
            data = json.load(f)
        return PreProcessingConfiguration(**data)

    def to_json(self, file_path: str):
        data = {
                k: (str(v) if isinstance(v, Path) else v) 
                for k, v in self.__dict__.items() 
                if k not in ['subjects', 'sessions']
            }
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)

    @classmethod
    def from_grid_json(cls, file_path: str):
        with open(file_path, 'r') as f:
            grid_data = json.load(f)

        keys = grid_data.keys()
        # 'subjects' and 'sessions' are lists but need to be kept as they are.
        # parsing the rest of the list parameters to create a grid search array
        values = [v if isinstance(v, list) and k != "subjects" and k != "sessions" else [v] 
                  for k, v in grid_data.items()]

        for combination in itertools.product(*values):
            yield cls(**dict(zip(keys, combination)))