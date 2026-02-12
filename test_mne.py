import pandas as pd

# TODO: plot compare with original data
# TODO: Vérifier que les data contaminées sont bien exclues (cf REpORT? EMG)
# TODO: Appliquer ICA sur le signal RAW filtré Passe HAut à 1Hz
    # Fit l'ICA -> sauvegarder
    # Puis appliquer l'ICA sur le signal RAW -> sauvegarder les epochs nettoyés
    # Puis le reste du traitement : epoch, filtrage, etc...
# TODO: vérifier les zones concernées par l'ICA (cf doc MNE)
# TODO: temps freq sur les papiers


# TODO: Explore on data preprocessing (standardScaler + rest)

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
        # TODO: autre classifier


# TODO: 

# https://mne.tools/stable/auto_tutorials/machine-learning/50_decoding.html#decoding-over-time
# King & Dehaene:
# https://mne.tools/stable/auto_examples/decoding/decoding_time_generalization_conditions.html


# https://github.com/lnalborczyk/neurogam
# https://github.com/lnalborczyk/brms_meeg
# https://github.com/adamhaber/pybrms


from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
from script_handlers.analysis_handler import AnalysisHandler
from script_handlers.results_handler import ResultsHandler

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