from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ExperimentConfig:

    subjects: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    sessions: List[int] = field(default_factory=lambda: [1, 2, 3])
    test_condition: str = "PUD"  # Options: PUD, PLR, IUD, ILR, PUDLR, IUDLR
    
    stim_onset: float = 0
    stim_offset: float = 0.5

    t_start: float = -0.5
    t_end: float = 2.0
    lp_filter: Optional[float] = 40.0
    
    classifier_type: str = "logistic"  # Options: "logistic", "svm", "lda"
    cv_folds: int = 4
    pca_components: Optional[float] = 0.95 # the amount of variance that needs to be explained is greater than the percentage specified
    hilbert: bool = True
    
    save_fig: bool = True
    data_path: str = "./data"
    results_path: str = "./results"

    eeg_layout: str = "biosemi128"

    class_per_condition: dict = field(default_factory=lambda: {
        "PUD": 2,
        "PLR": 2,
        "IUD": 2,
        "ILR": 2,
        "PUDLR": 4,
        "IUDLR": 4,
    })