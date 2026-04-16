from script_handlers.config_handler import Configuration
from script_handlers.path_manager import build_subject_file, build_group_file
import pandas as pd
from mne.decoding import SlidingEstimator, GeneralizingEstimator, cross_val_multiscore, LinearModel
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from mne.decoding import Vectorizer
from sklearn.model_selection import train_test_split
# from sklearn.cluster import KMeans
from scipy.spatial import distance
from tqdm import tqdm
import numpy as np
import mne

import scipy.stats
from mpl_toolkits.axes_grid1 import make_axes_locatable

from mne.channels import find_ch_adjacency
from mne.datasets import sample
from mne.stats import combine_adjacency, spatio_temporal_cluster_test
from mne.viz import plot_compare_evokeds

import torch
import torch.nn as nn
from skorch import NeuralNetClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import LabelEncoder

def cast_to_float32_func(X):
    return X.astype(np.float32)

class BasicMLP(nn.Module): # https://braindecode.org/1.3/auto_examples/advanced_training/plot_temporal_generalization.html

    def __init__(self, n_chans, n_outputs):
        super().__init__()
        self.n_chans = n_chans
        self.n_classes = n_outputs
        self.n_times = 1 # No time window

        # No normalization as it was done with StandardScaler already

        self.model = nn.Sequential( # from Dirani & Pylkänen - 2024
            nn.Linear(self.n_chans, 100),
            nn.ReLU(),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Linear(10, self.n_classes),
        )

    def forward(self, x):
        return self.model(x)

class SingleTimePointCNN(nn.Module):
    def __init__(self, n_classes=2, out_chans=16, inner_features=8):
        super(SingleTimePointCNN, self).__init__()

        # Input shape from MNE SlidingEstimator will be (batch_size, n_features).
        # 1D Convolution treating the features (channels or channels*freqs) as the sequence.
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=out_chans, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # Adaptive pooling to not worry about sizes
        self.pool = nn.AdaptiveMaxPool1d(inner_features)
        
        self.fc = nn.Linear(out_chans * inner_features, n_classes)

    def forward(self, x):
        # We need to add a channel dimension for Conv1d: (batch, channels, length)
        x = x.unsqueeze(1) 
        
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1) 
        x = self.fc(x)
        
        return x

class AnalysisHandler:
    def __init__(self, config: Configuration):
        self.config = config
        self.pipeline = self._build_pipeline()

        if self.config.DBG:
            print(f"Classifier Pipeline steps and parameters:")
            for step in self.pipeline.steps:
                print(f"  {step[0]}: {step[1]}")

    def _build_pipeline(self):

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        cast_to_float32 = FunctionTransformer(cast_to_float32_func, validate=False)
        # steps = []
        # if self.config.test_type == "TFR":
        #     steps.append(Vectorizer())
        steps = [Vectorizer(), StandardScaler(), cast_to_float32]

        if self.config.pca_components is not None:
            steps.append(PCA(n_components=self.config.pca_components))
        
        if self.config.classifier_type.lower() == "logistic":
            if multi_class:
                steps.append(LinearModel(OneVsRestClassifier(LogisticRegression(
                            l1_ratio= 1.0 if self.config.logistic_penalty == "l1" else 0.0, # else being if penalty is "l2".
                            C=self.config.logistic_C,
                            class_weight=self.config.logistic_class_weight,
                            solver='liblinear' if self.config.logistic_penalty == "l1" else 'lbfgs',))))
                # lbfgs yields wrong results for contribution patterns
                # TODO: update searchlight with Xie's method to fetch contrib patterns (CF mail)
                # potentiellement réduire à 16(?) régions plutot que 128 capteurs si trop lent.
            else:
                steps.append(LinearModel(LogisticRegression(
                            l1_ratio= 1.0 if self.config.logistic_penalty == "l1" else 0.0,
                            C=self.config.logistic_C,
                            class_weight=self.config.logistic_class_weight,
                            solver='liblinear' if self.config.logistic_penalty == "l1" else 'lbfgs',)))

        elif self.config.classifier_type.lower() == "svm":
            shape = "ovr" if multi_class else "ovo"
            steps.append(LinearModel(SVC(kernel='linear', decision_function_shape=shape)))

        elif self.config.classifier_type.lower() == "lda":
            steps.append(LinearModel(LinearDiscriminantAnalysis(solver="svd")))

        elif self.config.classifier_type.lower() == "cnn":
            cnn_model = NeuralNetClassifier(
                SingleTimePointCNN(
                    n_classes=self.config.class_per_condition[self.config.test_condition],
                    out_chans=self.config.cnn_out_chans,
                    inner_features=self.config.cnn_inner_features,
                ),
                criterion=nn.CrossEntropyLoss,
                optimizer=torch.optim.Adam,
                lr=self.config.cnn_lr,
                max_epochs=self.config.cnn_max_epochs,
                batch_size=self.config.cnn_batch_size,
                train_split=None, # Disable internal Skorch validation to let sklearn handle CV
                iterator_train__shuffle=True,
                verbose=0, # Keeps the console clean during SlidingEstimator
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            steps.append(cnn_model)

        elif self.config.classifier_type.lower() == "mlp":

            n_chans = 256 if self.config.hilbert else 128 # TIME configuration
            # each band is computed separately, so no multiplication needed:
            n_chans = len(self.config.tfr_freq_bands)*128 if self.config.test_type == "TFR" else n_chans
            # n_chans = 128 if self.config.test_type == "TFR" else n_chans

            mlp_model = NeuralNetClassifier(
                BasicMLP(
                    n_chans= n_chans,
                    n_outputs=self.config.class_per_condition[self.config.test_condition],
                ),
                criterion=nn.CrossEntropyLoss,
                optimizer=torch.optim.Adam,
                optimizer__lr=self.config.cnn_lr, # 0.001 from Dirani & Pylkänen - 2024
                optimizer__weight_decay=0.0001, # L2 regularization from Dirani & Pylkänen - 2024
                lr=self.config.cnn_lr,
                max_epochs=self.config.cnn_max_epochs,
                batch_size=self.config.cnn_batch_size,
                train_split=None, # Disable internal Skorch validation to let sklearn handle CV
                iterator_train__shuffle=True,
                iterator_train__drop_last=True,
                verbose=0, # Keeps the console clean during SlidingEstimator
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            # Not wrapped in LinearModel (TODO: adapt later sensor contrib/patterns etc...)
            steps.append(mlp_model)

        else:
            raise ValueError(f"Unsupported classifier: {self.config.classifier_type}")
            
        return make_pipeline(*steps)

    def load_decoding_results(self, subject_id, is_generalizing=False):
        try:
            if is_generalizing:
                file_path = build_subject_file(self.config.results_path, subject_id, "generalizing_decoding_result.npy", create_dir=False)
            else:
                file_path = build_subject_file(self.config.results_path, subject_id, "sliding_decoding_result.npy", create_dir=False)
            return np.load(file_path)
        except Exception as e:
            if self.config.DBG: print(f"Failed to load existing results for Subject {subject_id}: {e}")
            return None


    def run_decoding(self, data_obj, subject_id, time_decod = None, is_generalizing=False, use_cache = True):

        try:
            if use_cache:
                if is_generalizing:
                    file_path = build_subject_file(self.config.results_path, subject_id, "generalizing_decoding_result.npy", create_dir=False)
                    return np.load(file_path)
                else:
                    file_path = build_subject_file(self.config.results_path, subject_id, "sliding_decoding_result.npy", create_dir=False)
                    return np.load(file_path)
        except Exception as e:
            if self.config.DBG: print(f"Failed to load existing generalizing results for Subject {subject_id}, computing new results...")

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        is_tfr = hasattr(data_obj, 'freqs') # TFR objects have a 'freqs' attribute
        
        if is_tfr:
            if self.config.DBG: print(f"\nExtracting and reshaping TFR data for decoding")
            X = data_obj.get_data() # Shape: (n_epochs, n_channels, n_freqs, n_times)
            
            # Extract dimensions
            # n_epochs, n_channels, n_freqs, n_times = X_raw.shape
            
            # Reshape to 3D for SlidingEstimator: (n_epochs, n_channels * n_freqs, n_times)
            # X = X_raw.reshape(n_epochs, n_channels * n_freqs, n_times)
            
        else:
            if self.config.hilbert == True:
                if self.config.DBG: print(f"\nApplying Hilbert transform")
                data_obj = data_obj.copy().apply_hilbert(picks=None,
                                            n_jobs=-1,
                                            n_fft=None,
                                            verbose=False)
                X_complex = data_obj.get_data()
                real_part = np.real(X_complex)
                imag_part = np.imag(X_complex)

                if self.config.hilbert_env:
                    X = np.abs(X_complex)
                else:
                    X = np.concatenate([real_part, imag_part], axis=1)
            else:
                X = data_obj.get_data()

        y = data_obj.events[:, -1]
        y = LabelEncoder().fit_transform(y)
        
        if self.config.DBG: print(f"\nStarting time decoding with classifier: {self.config.classifier_type.upper()}")
        
        if time_decod is None:
            time_decod = SlidingEstimator(
                self.pipeline, 
                n_jobs=1, 
                scoring= "accuracy" if multi_class else "roc_auc", 
                verbose=False
            )

            scores = cross_val_multiscore(
                time_decod, X, y, 
                cv=self.config.cv_folds, 
                n_jobs=1 if self.config.classifier_type == "mlp" else -1, # # n_jobs=1 because PyTorch models cannot be pickled and pickling is called by joblib when n_jobs > 
                verbose=False
            )

            scores = scores.mean(axis=0)
            file_path = build_subject_file(self.config.results_path, subject_id, "sliding_decoding_result.npy", create_dir=True)
            if use_cache:
                np.save(file=file_path, arr=scores)
            
        else:
            scores = time_decod.score(X, y)
            file_path = build_subject_file(self.config.results_path, subject_id, "generalizing_decoding_result.npy", create_dir=True)
            if use_cache:
                np.save(file=file_path, arr=scores)
        
        return scores
    
    def fit_decoding_model_wrapper(self, epochs, subject_id, is_generalizing=False, force_recompute=False):
        if isinstance(epochs, list):
            fitted_models = []
            for i, band_epochs in enumerate(epochs):
                band_name = list(self.config.tfr_freq_bands.keys())[i]
                model = self.fit_decoding_model(band_epochs, subject_id, band_name, is_generalizing=is_generalizing, force_recompute=force_recompute)
                fitted_models.append(model)
            return fitted_models
        else:
            return self.fit_decoding_model(epochs, subject_id, is_generalizing=is_generalizing, force_recompute=force_recompute)

    def fit_decoding_model(self, epochs, subject_id, band_name=None, is_generalizing=False, force_recompute=False):
        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing sliding estimator for Subject {subject_id}...")
                sliding_est = self._load_estimator(subject_id, is_generalizing=is_generalizing, band_name=band_name)
                if self.config.hilbert and self.config.test_type == "TIME":
                    if self.config.DBG: print(f"\nResults loaded, applying Hilbert transform to epochs")
                    epochs = epochs.copy().apply_hilbert(picks=None,
                                                n_jobs=-1,
                                                n_fft=None,
                                                verbose=False)
                print(f"Loaded existing sliding estimator for Subject {subject_id}")
                return sliding_est
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing sliding estimator found for Subject {subject_id}. Fitting a new one...")

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        if self.config.test_type == "TFR":
            if self.config.DBG: print(f"\nExtracting and reshaping TFR data for decoding")
            X  = epochs.get_data()
            # X = X_raw.reshape(n_epochs, n_channels * n_freqs, n_times)
            
        else: # TIME configuration
            if self.config.hilbert == True:
                if self.config.DBG: print(f"\nApplying Hilbert transform")
                epochs = epochs.copy().apply_hilbert(picks=None,
                                            n_jobs=-1,
                                            n_fft=None,
                                            verbose=False)
                X_complex = epochs.get_data()
                real_part = np.real(X_complex)
                imag_part = np.imag(X_complex)

                if self.config.hilbert_env:
                    X = np.abs(X_complex)
                else:
                    X = np.concatenate([real_part, imag_part], axis=1)
            else:
                X = epochs.get_data()

        y = epochs.events[:, -1]
        y = LabelEncoder().fit_transform(y)
        
        if self.config.DBG: print(f"\nStarting time decoding with classifier: {self.config.classifier_type.upper()}")
        
        if not is_generalizing:
            time_decod = SlidingEstimator(
                self.pipeline, 
                n_jobs=1, 
                scoring= "accuracy" if multi_class else "roc_auc", 
                verbose=self.config.DBG
            )
        else:
            time_decod = GeneralizingEstimator(
                self.pipeline, 
                n_jobs=1, 
                scoring= "accuracy" if multi_class else "roc_auc", 
                verbose=self.config.DBG
            )  
        # fit() return the slidingestimator with weights, cross_val_multiscore doesn't save them and just returns scores.
        time_decod = time_decod.fit(X, y)
        self._save_estimator(time_decod, subject_id, is_generalizing, band_name)
        return time_decod

    def _save_estimator(self, time_decod, subject_id, is_generalizing, band_name=None):
        stem = "generalizing" if is_generalizing else "sliding"
        if band_name:
            filename = f"{stem}_estimator_{band_name}.npy"
        else:
            filename = f"{stem}_estimator.npy"
        output_file = build_subject_file(self.config.results_path, subject_id, filename, create_dir=True)
        np.save(file=output_file, arr=time_decod)
    
    def _load_estimator(self, subject_id, is_generalizing, band_name=None):
        stem = "generalizing" if is_generalizing else "sliding"
        if band_name:
            filename = f"{stem}_estimator_{band_name}.npy"
        else:
            filename = f"{stem}_estimator.npy"
        path = build_subject_file(self.config.results_path, subject_id, filename)
        if self.config.DBG: print(f"\nLoading sliding estimator from: {path}")
        if path.exists():
            return np.load(path, allow_pickle=True).item()

        # Should not arrive here
        raise FileNotFoundError(f"Failed to load sliding estimator for Subject {subject_id}")
        

    def format_results(self, scores, times, subject_id):
        if isinstance(scores, pd.DataFrame):
            # Read them from file already.
            return scores

        if isinstance(scores, list):
            # If scores is a list of arrays (from TFR)
            band_dict = self.config.tfr_freq_bands
            band_names = list(band_dict.keys())
            res_dfs = []
            for i, (band, score) in enumerate(zip(band_names, scores)):
                df = pd.DataFrame({
                    "time": times,
                    "score": score,
                    "subject": subject_id,
                    "condition": self.config.test_condition,
                    "band": band
                })
                res_dfs.append(df)
            res_df = pd.concat(res_dfs, ignore_index=True)
        else:
            res_df = pd.DataFrame({
                "time": times,
                "score": scores,
                "subject": subject_id,
                "condition": self.config.test_condition
            })

        file_path = build_subject_file(self.config.results_path, subject_id, "sliding_decoding_result.csv", create_dir=True)
        res_df.to_csv(file_path, index=False)

        return res_df
    
    def get_adjacent_sensors_scores(self, epochs, subject):

        # try:
        #     if self.config.DBG: print(f"\nTrying to load existing adjacent sensor contribution scores for Subject {subject}...")
        #     scores = self._load_adjacent_sensors_scores(subject)
        #     if scores is not None: return scores
        # except FileNotFoundError:
        #     if self.config.DBG: print(f"No existing adjacent sensor contribution scores found for Subject {subject}. Running adjacent sensor contribution analysis...")

        # TODO: cache this?
        adjacency, ch_names = mne.channels.find_ch_adjacency(info=epochs.info, ch_type="eeg")
        sensors_scores = np.zeros((len(epochs.times), len(ch_names)))

        # looping over channels and their neighbors for searchlight
        for ch_idx, ch in enumerate(ch_names):
            
            ch_neighbors = np.where(adjacency[ch_idx, :].toarray().ravel())[0]

            print("Current channel:", ch_names[ch_idx])
            print("Neighbors:", np.array(ch_names)[ch_neighbors])
            print("Now decoding using adjacent sensors!\n")

            this_channel_scores = self.run_decoding(epochs.copy().pick(np.array(ch_names)[ch_neighbors]), subject, use_cache=False)

            # storing the decoding scores (average across CV folds handled in 'run_decoding()' function) for the current channel
            sensors_scores[:, ch_idx] = this_channel_scores

        output_file = build_subject_file(self.config.results_path, subject, "SL_sensors_contribution.npy", create_dir=True)
        np.save(file=output_file, arr=sensors_scores)

        return sensors_scores
    
    def get_cluster_stats(self, all_patterns, all_epochs):
        # Doc. at: https://mne.tools/stable/auto_tutorials/stats-sensor-space/75_cluster_ftest_spatiotemporal.html
        tail = 1
        alpha_cluster_forming = 0.001

        # # TODO: Handle TFR, and Hilbert...?
        # X = [epochs[event_name].get_data(copy=False) for event_name in epochs.event_id]
        # X = [np.transpose(x, (0, 2, 1)) for x in X]
        # # expected dimension: epochs, times, channels

        X = np.asarray(all_patterns) # (n_subjects, n_channels, n_times)
        X = np.transpose(X, (0, 2, 1))

        print(f"Subject's patterns std: {X.std()}")
        input()
        # expected dimension: subjects, times, channels
        # X.shape = (10, 321, 128)
        print(f"Shape of X: {X.shape}")
        n_subjects = X.shape[0]
        df = n_subjects - 1
        t_thresh = scipy.stats.t.ppf(1 - alpha_cluster_forming / 2, df=df)
        print(f"Calculated t-threshold: {t_thresh}")

        # For an F test we need the degrees of freedom for the numerator
        # (number of conditions - 1) and the denominator (number of observations
        # - number of conditions):
        # n_conditions = len(all_epochs.event_id)
        # n_observations = len(X[0])
        # dfn = n_conditions - 1
        # dfd = n_observations - n_conditions

        # Note: we calculate 1 - alpha_cluster_forming to get the critical value
        # on the right tail
        # f_thresh = scipy.stats.f.ppf(1 - alpha_cluster_forming, dfn=dfn, dfd=dfd)

        adjacency, ch_names = find_ch_adjacency(all_epochs.info, ch_type="eeg")
        # print(type(adjacency))  # it's a sparse matrix!
        # mne.viz.plot_ch_adjacency(all_epochs.info, adjacency, ch_names)

        # run the cluster based permutation analysis
        cluster_stats = mne.stats.spatio_temporal_cluster_1samp_test(
            X,
            n_permutations=10000,
            tail=0,
            #tail=1,
            threshold=t_thresh,
            # threshold=dict(start=0.0, step=0.1),
            adjacency=adjacency,
            max_step=1,
            out_type="mask",
            verbose=True,
            n_jobs=10
            )
        # cluster_stats = spatio_temporal_cluster_test(
        #     X,
        #     n_permutations=1000,
        #     threshold=f_thresh,
        #     tail=tail,
        #     n_jobs=None,
        #     buffer_size=None,
        #     adjacency=adjacency,
        # )
        return cluster_stats

    def get_zone_sensors_scores(self, epochs, subject, n_closest=10):
        try:
            if self.config.DBG: print(f"\nTrying to load existing zone sensor contribution scores for Subject {subject}...")
            scores = self._load_zone_sensors_scores(subject)
            if scores is not None: return scores
        except FileNotFoundError:
            if self.config.DBG: print(f"No existing zone sensor contribution scores found for Subject {subject}. Running zone sensor contribution analysis...")

        ch_names = epochs.info.ch_names
        n_times = len(epochs.times)
        sensors_scores = np.zeros((n_times, len(ch_names)))

        if self.config.DBG: print("Extracting sensor coordinates...")
        positions = np.array([epochs.info['chs'][i]['loc'][:3] for i in range(len(ch_names))])
        dist_matrix = distance.cdist(positions, positions)
        if self.config.DBG: print(dist_matrix)
        # print(f"Clustering {len(ch_names)} sensors into {n_zones} spatial zones...")
        # kmeans = KMeans(n_clusters=n_zones, random_state=42, n_init='auto')
        # zone_labels = kmeans.fit_predict(positions)

        # chan_per_zone = [
        #     ['B12', 'B14', 'B15', 'B16', 'B17', 'B23', 'B24', 'B25', 'B26'],
        #     ['D2', 'D11', 'D12', 'D13', 'D14', 'D18', 'D19', 'D20'],
        #     ['A6', 'A7', 'A8', 'D17', 'D27', 'D28', 'D29'],
        #     ['C15', 'C16', 'C17', 'C18', 'C19', 'C27', 'C28', 'C29'],
        #     ['A15', 'A16', 'A22', 'A23', 'A24', 'A25', 'A28', 'A29'],
        #     ['B20', 'B21', 'B22', 'B30', 'B31', 'B32', 'C2', 'C11'],
        #     ['A4', 'A5', 'A17', 'A18', 'A19', 'A20', 'A21', 'A30'],
        #     ['C3', 'C4', 'C10', 'C12', 'C13', 'C14'],
        #     ['A9', 'A10', 'A11', 'A12', 'A13', 'A14', 'D31', 'D32'],
        #     ['C30', 'C31', 'C32', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10'],
        #     ['C20', 'C21', 'C22', 'C23', 'C24', 'C25', 'C26', 'D3', 'D4'],
        #     ['A1', 'A2', 'A3', 'B1', 'B2', 'C1', 'D1', 'D15', 'D16'],
        #     ['A26', 'A27', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11'],
        #     ['D21', 'D22', 'D23', 'D24', 'D25', 'D26', 'D30'],
        #     ['B27', 'B28', 'B29', 'C5', 'C6', 'C7', 'C8', 'C9'],
        #     ['A31', 'A32', 'B3', 'B4', 'B5', 'B13', 'B18', 'B19']
        # ]

        # for ch_names_in_zone in chan_per_zone:
        for ch_idx, ch in enumerate(tqdm(ch_names, desc=f"Processing channels", leave=False)):
            # ch_indices_in_zone = np.where(zone_labels == zone_idx)[0]
            # ch_names_in_zone = [ch_names[i] for i in ch_indices_in_zone]
            closest_indices = np.argsort(dist_matrix[ch_idx, :])[:n_closest]
            closest_ch_names = np.array(ch_names)[closest_indices]

            # print(f"{ch_names_in_zone}")
            if self.config.DBG: print(f"{ch}: Closest channels:\n{closest_ch_names}")

            zone_scores = self.run_decoding(
                # epochs.copy().pick(ch_names_in_zone), 
                epochs.copy().pick(closest_ch_names.tolist()), 
                subject,
                use_cache=False
            )
            sensors_scores[:, ch_idx] = zone_scores
            # All channels in the zone share the same score
            # for ch_name in ch_names_in_zone:
            #     ch_idx = ch_names.index(ch_name)
            #     sensors_scores[:, ch_idx] = zone_scores

        output_file = build_subject_file(self.config.results_path, subject, "SL_zones_contribution.npy", create_dir=True)
        np.save(file=output_file, arr=sensors_scores)

        return sensors_scores

    # visualising the adjacency matrix -> Sanity check OK
    # mne.viz.plot_ch_adjacency(epochs.info, adjacency, ch_names)
    # plt.savefig(
    #     fname="eeg_sensors_adjacency.png",
    #     dpi=200, facecolor="white", transparent=False
    # )
    
    def _load_adjacent_sensors_scores(self, subject):
        path = build_subject_file(self.config.results_path, subject, "SL_sensors_contribution.npy")
        if path.exists():
            return np.load(path)
        return None
    
    def _load_zone_sensors_scores(self, subject):
        path = build_subject_file(self.config.results_path, subject, "SL_zones_contribution.npy")
        if path.exists():
            return np.load(path)
        return None
    
    def run_temporal_generalization(self, epochs, subject, force_recompute=False):

        if not force_recompute:
            try:
                if self.config.DBG: print(f"\nTrying to load existing generalization scores for Subject {subject}...")
                return self._load_generalization_scores(subject)
            except FileNotFoundError:
                if self.config.DBG: print(f"No existing generalization scores found for Subject {subject}. Running temporal generalization analysis...")

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        if self.config.hilbert == True and self.config.test_type == "TIME":
            if self.config.DBG: print(f"\nApplying Hilbert transform")
            epochs = epochs.copy().apply_hilbert(picks=None,
                                          n_jobs=-1,
                                          n_fft=None,
                                          verbose=False)
            X_complex = epochs.get_data()
            real_part = np.real(X_complex)
            imag_part = np.imag(X_complex)

            if self.config.hilbert_env:
                X = np.abs(X_complex)
            else:
                X = np.concatenate([real_part, imag_part], axis=1)
        else:
            X = epochs.get_data()

        y = epochs.events[:, -1]
        y = LabelEncoder().fit_transform(y)
        
        if self.config.DBG: print(f"\nStarting time generalization with classifier: {self.config.classifier_type.upper()}")
        
        time_gen = GeneralizingEstimator(
            self.pipeline, 
            n_jobs=1 if self.config.classifier_type == "mlp" else 2,
            scoring= "accuracy" if multi_class else "roc_auc", 
            verbose=self.config.DBG
        )

        time_gen_scores = cross_val_multiscore(time_gen, X, y, cv=self.config.cv_folds, n_jobs=6, verbose=self.config.DBG)

        mean_time_gen_scores = time_gen_scores.mean(axis=0)

        output_file = build_subject_file(self.config.results_path, subject, "generalization_scores.npy", create_dir=True)
        np.save(file=output_file, arr=mean_time_gen_scores)

        return mean_time_gen_scores
    
    def _load_generalization_scores(self, subject):
        path = build_subject_file(self.config.results_path, subject, "generalization_scores.npy")
        if path.exists():
            return np.load(path)

        legacy_path = f"{self.config.results_path}/S{subject}_generalization_scores.npy"
        return np.load(legacy_path)

    def run_GROUP_temporal_generalization(self, all_epochs_list):
        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True
        
        X_list = []
        y_list = []
        groups_list = []

        for i, epochs in enumerate(all_epochs_list):
            if self.config.hilbert:
                if self.config.DBG: print(f"Applying Hilbert to Subject {i}")
                curr_epochs = epochs.copy().apply_hilbert(n_jobs=-1, verbose=False)
                X_complex = curr_epochs.get_data()
                if self.config.hilbert_env:
                    X_subj = np.abs(X_complex)
                else:
                    X_subj = np.concatenate([np.real(X_complex), np.imag(X_complex)], axis=1)
            else:
                X_subj = epochs.get_data()

            X_list.append(X_subj)
            y_list.append(epochs.events[:, -1])
            
            groups_list.append(np.full(len(epochs.events), i))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        groups = np.concatenate(groups_list, axis=0)

        y = LabelEncoder().fit_transform(y)

        time_gen = GeneralizingEstimator(
            self.pipeline, 
            n_jobs=1 if self.config.classifier_type == "mlp" else 2,
            scoring="accuracy" if multi_class else "roc_auc", 
            verbose=self.config.DBG
        )

        time_gen_scores = cross_val_multiscore(time_gen, X, y, cv=LeaveOneGroupOut(), groups=groups, n_jobs=6, verbose=self.config.DBG)

        mean_time_gen_scores = time_gen_scores.mean(axis=0)

        output_file = build_group_file(self.config.results_path, "generalization_scores.npy", create_dir=True)
        np.save(file=output_file, arr=mean_time_gen_scores)

        return mean_time_gen_scores
    
    def split_epochs_wrapper(self, epochs, train_ratio=0.8):
        if isinstance(epochs, list):
            print("handling list")
            result_per_band = []
            for i, ep in enumerate(epochs):
                p = self.split_epochs(ep, train_ratio)
                result_per_band.append(p)
            # result_per_band is now a list of (train_epochs, test_epochs) * bands
            # making it a list of (train_epochs*band, test_epochs*band)
            refactored_result = list(zip(*result_per_band))
            return refactored_result
        else:
            print("handling epochs")
            return self.split_epochs(epochs, train_ratio)

    def split_epochs(self, epochs, train_ratio=0.8):
        indices = np.arange(len(epochs))
        y = epochs.events[:, -1]
        
        train_idx, test_idx = train_test_split(
            indices, 
            train_size=train_ratio, 
            stratify=y,
            random_state=42
        )
        if self.config.DBG: print(f"Train indices: {len(train_idx)}, Test indices: {len(test_idx)}")
        return (epochs[train_idx], epochs[test_idx])