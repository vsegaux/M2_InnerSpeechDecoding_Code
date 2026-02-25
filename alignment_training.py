from script_handlers.config_handler import Configuration
from script_handlers.data_handler import EEGDataLoader
import argparse
from sklearn.decomposition import PCA

# Still to be explored: https://github.com/ANCPLabOldenburg/MCCA

parser = argparse.ArgumentParser()
parser.add_argument("cfg_path", type=str)

args = parser.parse_args()

print(f"Loading configuration file from file: {args.cfg_path}")
cfg = Configuration.from_json(args.cfg_path)

if cfg.DBG: print(cfg)

from script_handlers.AlignCCA import AlignCCA # https://github.com/coganlab/cross_patient_speech_decoding
import numpy as np
import joblib

def train_cross_subject_alignment(cfg, data_loader: EEGDataLoader, subjects):    
    # Store one aligner per subject pair (S1->S2, S2->S1, etc.)
    aligners = {}
    
    for i, ref_subj in enumerate(subjects):
        print(f"\nFitting alignments TO reference subject S{ref_subj}")
        aligners[ref_subj] = {}  # S{ref} -> {target_subj: AlignCCA}
        
        ref_epochs = data_loader.load_subject_epochs(ref_subj, type="EEG")
        ref_epochs.plot(block=True)
        print(ref_epochs)
        # pca_ref = PCA(n_components=0.95)
        # pca_tgt = PCA(n_components=0.95)

        if cfg.hilbert:
            ref_epochs = ref_epochs.apply_hilbert(picks=None, n_jobs=-1)
            X_ref = np.concatenate([np.real(ref_epochs.get_data()), 
                                  np.imag(ref_epochs.get_data())], axis=1)
        else:
            X_ref = ref_epochs.get_data()  # (n_trials, n_chans, n_times)

        print(f"Reference subject S{ref_subj} data shape: {X_ref.shape}")
        
        y_ref = ref_epochs.events[:, -1]
        
        for target_subj in subjects[i+1:]:  # Avoid self-alignment
            target_epochs = data_loader.load_subject_epochs(target_subj, type="EEG")
            if cfg.hilbert:
                X_target = np.concatenate([np.real(target_epochs.get_data()), 
                                         np.imag(target_epochs.get_data())], axis=1)
            else:
                X_target = target_epochs.get_data()
            
            y_target = target_epochs.events[:, -1]
            
            aligner = AlignCCA(type='class', return_space='b_to_a')  # b=target, a=ref
            
            # reshape_latent_dynamics expects (n_trials, n_features)
            X_ref_flat = X_ref.reshape(X_ref.shape[0], -1)  # (n_trials, n_chans*n_times)
            X_target_flat = X_target.reshape(X_target.shape[0], -1)
            
            # X_ref_flat = pca_ref.fit_transform(X_ref_flat)
            # X_target_flat = pca_tgt.fit_transform(X_target_flat)

            aligner.fit(X_ref_flat, X_target_flat, y_ref, y_target)
            
            aligners[ref_subj][target_subj] = aligner
            print(f"  S{target_subj} -> S{ref_subj} CCA correlations: {aligner.canon_corrs[:5]}")
    
    # Save all pairwise aligners
    joblib.dump(aligners, f"{cfg.results_path}/cross_subject_aligners.joblib")
    return aligners

if __name__ == "__main__":
    data_loader = EEGDataLoader(cfg)
    aligners = train_cross_subject_alignment(cfg, data_loader, cfg.subjects)
    # aligners = joblib.load(f"{cfg.results_path}/cross_subject_aligners.joblib")
    # print("Loaded aligners:")
    # for ref_subj, targets in aligners.items():
    #     for target_subj, aligner in targets.items():
    #         print(f"S{target_subj} -> S{ref_subj} CCA correlations: {aligner.canon_corrs[:5]}")