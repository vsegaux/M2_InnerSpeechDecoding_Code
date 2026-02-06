import pandas as pd
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline


from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# TODO: Provide options for caching results

###################################### Saving score for later study
# print("\nSaving scores for current subject at: ", f"results/{cfg.test_condition}_{subj_n_str}_decoding_scores.npy")
# np.save(f"results/{cfg.test_condition}_{subj_n_str}_LP_{str(cfg.lp_filter)}_decoding_scores.npy", scores)


class AnalysisHandler:
    def __init__(self, config):
        self.config = config
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self):
        steps = [StandardScaler()] # TODO: explorer les alternatives?
        
        if self.config.classifier_type.lower() == "logistic":
            steps.append(LogisticRegression(solver="liblinear"))
        elif self.config.classifier_type.lower() == "svm":
            steps.append(SVC(kernel='linear', decision_function_shape="ovo")) # TODO 'ovo for 2 classes, 'ovr' for more
        else:
            raise ValueError(f"Unsupported classifier: {self.config.classifier_type}")
            
        return make_pipeline(*steps)

    def run_decoding(self, epochs):
        X = epochs.get_data()
        y = epochs.events[:, -1]
        
        print(f"\nStarting time decoding with classifier: {self.config.classifier_type.upper()}")
        
        time_decod = SlidingEstimator(
            self.pipeline, 
            n_jobs=1, 
            scoring="roc_auc", 
            verbose=True
        )

        scores = cross_val_multiscore(
            time_decod, X, y, 
            cv=self.config.cv_folds, 
            n_jobs=-1,
            verbose=True
        )
        
        print("\n") # To prevent the next print from landing inside the loading bars...
        return scores.mean(axis=0)

    def format_results(self, scores, times, subject_id):
        return pd.DataFrame({
            "time": times,
            "score": scores,
            "subject": subject_id,
            "condition": self.config.test_condition
        })