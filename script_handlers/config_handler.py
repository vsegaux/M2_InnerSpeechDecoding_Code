from dataclasses import dataclass, field, fields
from typing import List, Optional
import json
import itertools
from pathlib import Path
from lib.utils import ensure_dir

@dataclass
class Configuration:

    subjects: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    sessions: List[int] = field(default_factory=lambda: [1, 2, 3])
    test_condition: str = "PUD"  # Options: PUD, PLR, IUD, ILR, PUDLR, IUDLR
    test_type: str = "TIME" # Or "TFR" for time-freq
    
    stim_onset: float = 0
    stim_offset: float = 0.5

    t_start: float = -0.5
    t_end: float = 2.0
    avg_n_trials: Optional[int] = None
    
    classifier_type: str = "logistic"  # Options: "logistic", "svm", "lda"
    logistic_C: float = 1.0 # Smaller => stronger regularization
    logistic_penalty: str = "l2" # Options: "l1", "l2", "elasticnet", "none"
    logistic_class_weight: Optional[str] = None # Options: None, "balanced"
    cv_folds: int = 4
    pca_components: Optional[float] = None # [0, 1], the amount of variance that needs to be explained is greater than the percentage specified
    hilbert: bool = True
    
    save_fig: bool = True
    data_path: Path = Path("./data")
    results_path: Path = Path("./results")
    res_folder_name_base: str = ""
    data_type: Optional[str] = None

    eeg_layout: str = "biosemi128"

    DBG: bool = False

    class_per_condition: dict = field(default_factory=lambda: {
        "PUD": 2,
        "PLR": 2,
        "IUD": 2,
        "ILR": 2,
        "PUDLR": 4,
        "IUDLR": 4,
    })

    def __post_init__(self):
        self.res_folder_name_base = f"{self.test_condition}_{self.test_type}_{self.classifier_type}_{f"PCA {str(self.pca_components)}" if self.pca_components is not None else ""}_{"hilbert" if self.hilbert else ""}_{f"AVG{self.avg_n_trials}" if self.avg_n_trials is not None else""}_{f"LOG_C{self.logistic_C}" if self.logistic_C is not None else""}_{f"LOG_PEN{self.logistic_penalty}" if self.logistic_penalty is not None else""}_{f"LOG_CLASS_WEIGHT{self.logistic_class_weight}" if self.logistic_class_weight is not None else""}"
        self.results_path = Path(self.results_path, self.data_type or "", self.res_folder_name_base)
        if self.DBG: print(f"\nCreating result folder: {self.results_path}")
        ensure_dir(self.results_path)
        self.to_json(self.results_path / "config.json")

    def __str__(self): # Better ptint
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
        # TODO: manage ICA better
        # TODO: manage baseline
        self.save_dir = Path(self.save_dir) / self.folder_name_base
        if self.DBG: print(f"\nCreating result folder: {self.save_dir}")
        ensure_dir(self.save_dir)
        self.to_json(self.save_dir / "config.json")

    def __str__(self): # Better ptint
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