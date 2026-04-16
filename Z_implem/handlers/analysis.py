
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
from scipy.spatial import distance
from tqdm import tqdm
import numpy as np
import mne
import scipy.stats
from mne.channels import find_ch_adjacency
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import LabelEncoder

from handlers.path import build_subject_file, build_group_file
from handlers.config import Configuration

def cast_to_float32_func(X):
    return X.astype(np.float32)

class AnalysisHandler:
    def __init__(self, config: Configuration):
        self.config = config
        self.pipeline = self._build_pipeline()

        if self.config.DBG:
            print(f"Classifier Pipeline steps and parameters:")
            for step in self.pipeline.steps:
                print(f"  {step[0]}: {step[1]}")

    def _build_pipeline(self):

        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True

        cast_to_float32 = FunctionTransformer(cast_to_float32_func, validate=False)
        # Vectorizer to safely handle multi-dimensional data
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

    def run_decoding(self, data_obj: mne.Epochs, subject_id, time_decod = None, is_generalizing=False, use_cache = True):

        try:
            if use_cache:
                suffix_str = "generalizing_decoding_result.npy" if is_generalizing else "sliding_decoding_result.npy"
                file_path = build_subject_file(self.config.results_path, subject_id, suffix_str, create_dir=False)
                return np.load(file_path)
        except Exception as e:
            if self.config.DBG: print(f"Failed to load existing generalizing results for Subject {subject_id}, computing new results...")

        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True
        
        if self.config.test_type == "TFR":
            if self.config.DBG: print(f"\nExtracting and reshaping TFR data for decoding")
            X = data_obj.get_data() # Shape: (n_epochs, n_channels, n_freqs, n_times)            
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

        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True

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
    
    def _load_adjacent_sensors_scores(self, subject):
        path = build_subject_file(self.config.results_path, subject, "SL_sensors_contribution.npy")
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

        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True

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
        multi_class = False if self.config.num_class_per_test_cond[self.config.test_condition] == 2 else True
        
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