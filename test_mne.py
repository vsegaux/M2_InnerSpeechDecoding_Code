from pathlib import Path
import pandas as pd

# TODO: Caching data
# TODO: Caching results
# TODO: Explore on data preprocessing (standardScaler + rest)

# TODO: Grid-search pour les hyperparamètres
    # Data
        # LP frequency/OFF
        # HP Frequency/OFF
        # Normalisation (common avg, autre?)
    # Analysis
        # EEG ou PCA
        # Classifier (SVM, Logistic, LDA, autre?)
        # Hilbert ON/OFF
    

# https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html#decoding-over-time
# King & Dehaene:
# https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html


# https://github.com/lnalborczyk/neurogam
# https://github.com/lnalborczyk/brms_meeg
# https://github.com/adamhaber/pybrms


from config import ExperimentConfig
from data_handler import EEGDataLoader
from analysis_handler import AnalysisHandler
from results_handler import ResultsHandler

cfg = ExperimentConfig(
    subjects= [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    sessions= [1, 2, 3],
    test_condition="PUDLR",
    t_start=-0.5,
    t_end=2,
    lp_filter=40,
    classifier_type="svm",
    cv_folds=4,
    pca_components=None,
    hilbert=True,
    save_fig=True,
    data_path= Path.cwd() / "data",
    results_path= Path.cwd() / "results",
    eeg_layout="biosemi128"
)

data_loader = EEGDataLoader(cfg)
analysis_class = AnalysisHandler(cfg)
results_class = ResultsHandler(cfg)


all_subj_data = []
for subject in cfg.subjects:

    epochs = data_loader.load_subject_epochs(subject)
    
    subj_mean_score = analysis_class.run_decoding(epochs)
    subj_df = analysis_class.format_results(subj_mean_score, epochs.times, subject)

    all_subj_data.append(subj_df)

all_subj_df = pd.concat(all_subj_data, ignore_index=True)


figure = results_class.plot_group_results(all_subj_df)

# figure.show()