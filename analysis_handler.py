from config_handler import Configuration
import pandas as pd
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
import numpy as np

from lib.utils import ensure_dir

###################################### Saving score for later study
# print("\nSaving scores for current subject at: ", f"results/{cfg.test_condition}_{subj_n_str}_decoding_scores.npy")
# np.save(f"results/{cfg.test_condition}_{subj_n_str}_LP_{str(cfg.lp_filter)}_decoding_scores.npy", scores)


class AnalysisHandler:
    def __init__(self, config: Configuration):
        self.config = config
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self):

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        steps = [StandardScaler()]

        if self.config.pca_components is not None:
            steps.append(PCA(n_components=self.config.pca_components))
        
        if self.config.classifier_type.lower() == "logistic":
            if multi_class:
                steps.append(OneVsRestClassifier(LogisticRegression(solver="liblinear")))
            else:
                steps.append(LogisticRegression(solver="liblinear"))

        elif self.config.classifier_type.lower() == "svm":
            shape = "ovr" if multi_class else "ovo"
            steps.append(SVC(kernel='linear', decision_function_shape=shape))

        elif self.config.classifier_type.lower() == "lda":
            steps.append(LinearDiscriminantAnalysis(solver="svd"))

        else:
            raise ValueError(f"Unsupported classifier: {self.config.classifier_type}")
            
        return make_pipeline(*steps)

    def run_decoding(self, epochs):

        multi_class = False if self.config.class_per_condition[self.config.test_condition] == 2 else True

        if self.config.hilbert == True:
            if self.config.DBG: print(f"\nApplying Hilbert transform")
            epochs = epochs.apply_hilbert(picks=None,
                                          n_jobs=-1,
                                          n_fft=None,
                                          verbose=False)
            X_complex = epochs.get_data()
            real_part = np.real(X_complex)
            imag_part = np.imag(X_complex)

            X = np.concatenate([real_part, imag_part], axis=1)
        else:
            X = epochs.get_data()

        y = epochs.events[:, -1]
        
        if self.config.DBG: print(f"\nStarting time decoding with classifier: {self.config.classifier_type.upper()}")
        
        time_decod = SlidingEstimator(
            self.pipeline, 
            n_jobs=1, 
            scoring= "accuracy" if multi_class else "roc_auc", 
            verbose=False
        )

        scores = cross_val_multiscore(
            time_decod, X, y, 
            cv=self.config.cv_folds, 
            n_jobs=-1,
            verbose=False
        )
        
        return scores.mean(axis=0)

    def format_results(self, scores, times, subject_id):
        res_df = pd.DataFrame({
            "time": times,
            "score": scores,
            "subject": subject_id,
            "condition": self.config.test_condition
        })

        res_df.to_csv(f"{self.config.results_path}/subj{subject_id}_results.csv", index=False)

        return res_df