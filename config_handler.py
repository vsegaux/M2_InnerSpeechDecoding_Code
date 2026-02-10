from dataclasses import dataclass, field, fields
from typing import List, Optional
import json
import itertools

@dataclass
class Configuration:

    subjects: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    sessions: List[int] = field(default_factory=lambda: [1, 2, 3])
    test_condition: str = "PUD"  # Options: PUD, PLR, IUD, ILR, PUDLR, IUDLR
    
    stim_onset: float = 0
    stim_offset: float = 0.5

    t_start: float = -0.5
    t_end: float = 2.0
    lp_filter: Optional[float] = None
    avg_n_trials: Optional[int] = None
    
    classifier_type: str = "logistic"  # Options: "logistic", "svm", "lda"
    cv_folds: int = 4
    pca_components: Optional[float] = None # [0, 1], the amount of variance that needs to be explained is greater than the percentage specified
    hilbert: bool = True
    
    save_fig: bool = True
    data_path: str = "./data"
    results_path: str = "./results"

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
        data = {k: v for k, v in self.__dict__.items() if k != 'class_per_condition' and k != 'subjects' and k != 'sessions'}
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