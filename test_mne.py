import pandas as pd

# TODO: Caching data
# TODO: Caching results
# TODO: Explore on data preprocessing (standardScaler + rest)
# TODO: file + figure name handler function
# TODO: One result folder/grid-search -> Automatic creation + naming with timestamp
    # + Copy of the initial configuration file for reprocutability

# TODO: Grid-search pour les hyperparamètres
    # Data
        # LP frequency/OFF
        # HP Frequency/OFF
        # Normalisation (common avg, autre?)
        # Standardisation par rapport à la baseline: diviser? zscore? ne pas standardiser?
    # Analysis -> DONE
        # EEG ou PCA
        # Classifier (SVM, Logistic, LDA, autre?)
        # Hilbert ON/OFF
        # TODO: Type de validation croisée: CV: Nb ou "loo" leave one out? -> Bruitage/stochasticité
        # TODO: moyenner des essais => Classifier sur moins d'essai, mais moins bruité aussi
        # TODO: autre classifier


# TODO: 

# https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html#decoding-over-time
# King & Dehaene:
# https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html


# https://github.com/lnalborczyk/neurogam
# https://github.com/lnalborczyk/brms_meeg
# https://github.com/adamhaber/pybrms


from config_handler import Configuration
from data_handler import EEGDataLoader
from analysis_handler import AnalysisHandler
from results_handler import ResultsHandler

cfg = Configuration.from_json("./parameters/default.json")
print(cfg)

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


results_class.plot_group_results(all_subj_df)