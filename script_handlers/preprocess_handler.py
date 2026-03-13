from script_handlers.config_handler import PreProcessingConfiguration

import mne
import numpy as np

from pyprep import NoisyChannels

from lib.events_analysis import (
    event_correction,
    add_condition_tag,
    add_block_tag,
    delete_trigger_column,
    check_baseline_tags,
    standardize_labels,
)

from lib.data_extractions import (
    extract_subject_from_bdf,
    get_events_from_raw,
)
from lib.utils import sub_name, ensure_dir
from lib.AdHoc_modification import (
    adhoc_subject_3,
)

from lib.data_extractions import extract_report
from pathlib import Path

class PreProcessingHandler:
    def __init__(self, config: PreProcessingConfiguration):
        self.config = config
        self.report = dict(Age=None, Gender="-", Recording_time=None, Ans_R=None, Ans_W=None)

        # Baseline
        self.T_MIN_BASELINE = 0
        self.T_MAX_BASELINE = 15
        # Trial time
        self.T_MIN = 1
        self.T_MAX = 3.5

        self.event_id = dict(Arriba=31, Abajo=32, Derecha=33, Izquierda=34)
        self.baseline_id = dict(Baseline=13)
        self.MONTAGE = mne.channels.make_standard_montage("biosemi128")

        self.Ref_channels = ["EXG1", "EXG2"]
        self.Gaze_channels = ["EXG3", "EXG4"]
        self.Blinks_channels = ["EXG5", "EXG6"]
        self.Mouth_channels = ["EXG7", "EXG8"]

        self.exg_channels = self.Ref_channels + self.Gaze_channels + self.Blinks_channels + self.Mouth_channels

        # x: -left/+right, y: -back/+front, z: -down/+up
        self.exg_pos = { # Très approximatif... D'après le papier de Nieto :
            # Electrodes EXG3 and EXG4 were located over the participant’s left and right temples, respectively, [...]
            # Electrodes EXG5 and EXG6 [...] were placed above and below the right eye, respectively. [...]
            # electrodes EXG7 and EXG8 were placed over the superior and inferior right orbicularis oris, respectively.
            "EXG1": [-0.075, -0.010, -0.050], # Left ear lobe
            "EXG2": [ 0.075, -0.010, -0.050], # Right ear lobe
            "EXG3": [-0.080,  0.030, -0.010], # Left temple
            "EXG4": [ 0.080,  0.030, -0.010], # Right temple
            "EXG5": [ 0.035,  0.085, -0.020], # Above right eye
            "EXG6": [ 0.035,  0.085, -0.045], # Below right eye
            "EXG7": [ 0.020,  0.090, -0.070], # Superior right orbicularis oris (Mouth)
            "EXG8": [ 0.020,  0.090, -0.095], # Inferior right orbicularis oris (Mouth)
        }

        self.ch_pos = self.MONTAGE.get_positions()['ch_pos']
        self.ch_pos.update(self.exg_pos)
        
        self.custom_montage = mne.channels.make_dig_montage(
            ch_pos=self.ch_pos, 
            coord_frame='head'
        )

        # self.custom_montage.plot(kind="3d")
        
    def get_raw_data(self, subject, session):
        rawdata, num_s = extract_subject_from_bdf(self.config.data_dir, subject, session)
        return rawdata
    
    def get_raw_filtered(self, subject, session, updated_name):
        file_path = self.config.data_dir / (sub_name(subject) + "/ses-0" + str(session))
        file_name = file_path / (sub_name(subject) + "_ses-0" + str(session) + updated_name)
        if self.config.DBG: print(f"Loading updated raw data from {file_name}")
        return mne.io.read_raw(file_name, preload=True, verbose="WARNING")
    
    def get_annotattions_and_bads(self, subject, session):
        file_path = self.config.data_dir / (sub_name(subject) + "/ses-0" + str(session))
        file_name = file_path / (sub_name(subject) + "_ses-0" + str(session) + "_annotations_and_bads.npy")
        if self.config.DBG: print(f"Loading annotations and bads from {file_name}")
        data = np.load(file_name, allow_pickle=True).item()
        return data["annotations"], data["bads"]

    def correct_events_and_set_reference(self, rawdata: mne.io.Raw, subject, session):
        events = get_events_from_raw(rawdata, subject, session)
        if self.config.DBG: print(f"\nChecking events for subject {subject}, session {session}")
        # Check and Correct baseline tags
        events = check_baseline_tags(events)

        # Check and Correct event
        events = event_correction(events=events)

        event_array = events.to_numpy()
        event_array = np.array(event_array, dtype=int)

        rawdata.event = event_array
        rawdata.set_eeg_reference(ref_channels=self.Ref_channels)

        return rawdata, events
    
    def set_reference(self, rawdata: mne.io.Raw) -> mne.io.Raw:
        # Excluding EXG channels so they are not used in the average computation
        rawdata.info['bads'].extend(self.exg_channels)
        if self.config.DBG: print(f"Setting EEG Reference with excluded channels (BADs + EXG):\n{rawdata.info['bads']}\n")
        rawdata.set_eeg_reference(verbose=self.config.DBG)
        rawdata.info['bads'] = [ch for ch in rawdata.info['bads'] if ch not in self.exg_channels]
        if self.config.DBG: print(f"Done with EEG Reference setting. Restored excluded channels (BADs):\n{rawdata.info['bads']}\n")
        return rawdata

    def interactive_inspection(self, rawdata: mne.io.Raw, subject, session):
        print("Click on the channels that need to be marked as bad.")
        print("Press 'a' to toggle annotation mode, then select contaminated spans on the plot.")
        print("Close the plot window to continue.")

        # picks = mne.pick_types(rawdata.info, eeg=True, exclude=self.exg_channels, stim=False)
        # for group in ["A.", "B.", "C.", "D."]:
            # picks = mne.pick_channels_regexp(rawdata.ch_names, regexp=["A.", "B.", "C.", "D."])
        rawdata.plot(block=True, verbose=False, scalings={'eeg':150e-6})
        
        print(rawdata.info["bads"])

        bads_str = ", ".join(rawdata.info["bads"])
        line_to_write = f"Subj{subject}, Block{session}: [{bads_str}]\n"

        with open('inspected_baddies.txt', 'a') as f:
                f.write(line_to_write)
       
        return rawdata
    
    def automatic_inspection(self, rawdata: mne.io.Raw, subject, session):

        pyprep_class = NoisyChannels(rawdata, do_detrend=False) # No detrend since data is already filtered 0.1-40Hz
        pyprep_class.find_all_bads()
        bads_list = pyprep_class.get_bads(verbose=True)

        print(bads_list)
        rawdata.info["bads"] = bads_list

        bads_str = ", ".join(rawdata.info["bads"])
        line_to_write = f"Subj{subject}, Block{session}: [{bads_str}]\n"

        with open('automatic_baddies.txt', 'a') as f:
                f.write(line_to_write)
       
        return rawdata
    
    def correct_events_and_apply_montage(self, rawdata: mne.io.Raw, subject, session):
        events = get_events_from_raw(rawdata, subject, session)
        if self.config.DBG: print(f"\nChecking events for subject {subject}, session {session}")

        events = check_baseline_tags(events)
        events = event_correction(events=events)

        event_array = events.to_numpy()
        event_array = np.array(event_array, dtype=int)

        rawdata.event = event_array    
        rawdata.set_montage(self.custom_montage)
        
        return rawdata, events
    
    def append_annotations_and_bad_channels(self, rawdata: mne.io.Raw, annotations, bads):
        cur_annotations = rawdata.annotations if rawdata.annotations is not None else mne.Annotations([], [], [], orig_time=rawdata.info['meas_date'])
        # print(f"meas time: {rawdata.info['meas_date']}")
        # print(f"origin time of annotated_data: {annotated_data.annotations.orig_time}")
        full_annotations = cur_annotations + annotations
        # set_annotations overrides the previous ones
        rawdata = rawdata.set_annotations(full_annotations)
        rawdata.info['bads'].extend(bads)

        if self.config.DBG: print(f"\nFull annotations: {rawdata.annotations}")
        if self.config.DBG: print(f"Full bad channels: {rawdata.info['bads']}")

        return rawdata

    def save_updated_raw(self, rawdata: mne.io.Raw, subject, session, updated_file_name):
        file_path = self.config.data_dir / (sub_name(subject) + "/ses-0" + str(session))
        file_name = file_path / (sub_name(subject) + "_ses-0" + str(session) + updated_file_name)
        print(f"Saving updated raw data at {file_name}")
        rawdata.save(file_name, fmt="double", split_size="2GB", overwrite=True)

    def save_annotations_and_bads(self, rawdata: mne.io.Raw, subject, session):
        file_path = self.config.data_dir / (sub_name(subject) + "/ses-0" + str(session))
        file_name = file_path / (sub_name(subject) + "_ses-0" + str(session) + "_annotations_and_bads.npy")
        if self.config.DBG: print(f"Saving annotations and bads at {file_name}")
        annotations = rawdata.annotations
        bads = rawdata.info['bads']
        np.save(file_name, {"annotations": annotations, "bads": bads})

    def apply_configured_filtering(self, rawdata: mne.io.Raw) -> mne.io.Raw:
        if self.config.notch_bool:
            if self.config.DBG: print(f"\nApplying Notch filter at 50Hz and harmonics")
            rawdata = mne.io.Raw.notch_filter(rawdata, freqs=np.arange(50, 251, 50), verbose=False)

        if self.config.filter_bool:
            if self.config.DBG: print(f"\nApplying configured filter at LC {self.config.low_cut}Hz and HC {self.config.high_cut}Hz")
            rawdata.filter(self.config.low_cut, self.config.high_cut, verbose=False)

        return rawdata

    def filter_emg(self, rawdata: mne.io.Raw) -> mne.io.Raw:
        if self.config.DBG: print(f"\nApplying Notch filter at 50Hz and harmonics")
        rawdata = mne.io.Raw.notch_filter(rawdata, picks=self.Mouth_channels, freqs=np.arange(50, 101, 50), verbose=False)

        if self.config.DBG: print(f"\nApplying configured filter at LC 15.0Hz and HC 70.0Hz")
        rawdata.filter(7.0, 70.0, picks=self.Mouth_channels, verbose=False)

        return rawdata

    def get_baseline_epochs(self, rawdata: mne.io.Raw) -> mne.Epochs:
        event_array = rawdata.event
        t_baseline = (
            event_array[event_array[:, 2] == 14, 0]
            - event_array[event_array[:, 2] == 13, 0]
        ) / rawdata.info["sfreq"]

        t_baseline = t_baseline[0]

        return mne.Epochs(
            rawdata,
            event_array,
            event_id=self.baseline_id,
            tmin=0,
            tmax=round(t_baseline),
            picks="all",
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=None,
            verbose=self.config.DBG
        )
    
    def get_eeg_epochs(self, rawdata: mne.io.Raw) -> mne.Epochs:
        picks_eeg = mne.pick_types(
            rawdata.info,
            eeg=True,
            exclude=self.exg_channels,
            stim=False,
        )

        if self.config.DBG: print("\nConstructing EEG epochs")

        return mne.Epochs(
            rawdata,
            rawdata.event,
            event_id=self.event_id,
            tmin=-0.5,
            tmax=4,
            picks=picks_eeg,
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=((None, 0) if self.config.baseline_bool else None),
            verbose=self.config.DBG
        )
    
    def get_emg_epochs(self, rawdata: mne.io.Raw) -> mne.Epochs:
        picks_eog = mne.pick_types(
            rawdata.info,
            eeg=False,
            stim=False,
            include=self.Mouth_channels,
        )

        rawdata = self.filter_emg(rawdata)

        return mne.Epochs(
            rawdata,
            rawdata.event,
            event_id=self.event_id,
            tmin=-0.5,
            tmax=4,
            picks=picks_eog,
            preload=True,
            detrend=0,
            decim=self.config.ds_rate,
            baseline=((None, 0) if self.config.baseline_bool else None),
            verbose=self.config.DBG
        )
    
    def tag_faulty_trials(self, rawdata: mne.io.Raw, subjet, session):

        report = extract_report(Path("./data"), session, subjet)

        tagged_trials = report["EMG_trials"]
        integer_trials = np.array([int(i) for i in tagged_trials])
        tagged_trials_len = len(integer_trials)
        if self.config.DBG: print(f"contaminated trials ({tagged_trials_len}): {integer_trials}")

        onsets = []
        durations = []
        # If True (default), annotated segments whose description begins with 'bad' are omitted
        descriptions = ["bad"] * tagged_trials_len

        for trial_idx in integer_trials:
            event_sample = rawdata.event[trial_idx][0]
            if self.config.DBG: print(f"trial {trial_idx}: sample time {event_sample}")
            onsets.append(event_sample / rawdata.info['sfreq'])
            durations.append(4.5) # Based on tmin=-0.5, tmax=4

        annotations = mne.Annotations(onset=onsets, duration=durations, description=descriptions, orig_time=rawdata.info['meas_date'])
        prev_annotations = rawdata.annotations if rawdata.annotations is not None else mne.Annotations([], [], [], orig_time=rawdata.info['meas_date'])
        full_annotations = prev_annotations + annotations
        rawdata.set_annotations(full_annotations)

        return rawdata

    def interpolate_bad_channels(self, rawdata: mne.io.Raw) -> mne.io.Raw:
        if self.config.DBG: print("\nInterpolating bad channels")
        return rawdata.interpolate_bads(exclude=self.exg_channels, verbose=self.config.DBG)

    def get_amplitude_stats(self, epochs):
        data = epochs.get_data(copy=False)  # [epochs, channels, time]
        # ptp across time for each epoch/channel
        ptp = np.ptp(data, axis=-1) 
        rms = np.sqrt(np.mean(data**2, axis=-1))
        return {
            "mean_ptp": np.mean(ptp) * 1e6, # converting to microvolts
            "mean_rms": np.mean(rms) * 1e6,
            "max_ptp": np.max(ptp) * 1e6
        }
    

    def fit_configured_ica(self, rawdata: mne.io.Raw) -> mne.preprocessing.ICA:
        if not self.config.ica_bool: return None

        rawdata.set_montage(self.custom_montage)

        # Following High-pass filtering recommendations
        filt_raw = rawdata.copy().filter(l_freq=1.0, h_freq=None, verbose=False)
        filt_raw = filt_raw.notch_filter(np.arange(50, 251, 50), verbose=False)

        eeg_picks = mne.pick_types(
            rawdata.info,
            eeg=True,
            exclude=self.exg_channels,
            stim=False,
        )

        # Creating the ICA object
        ica = mne.preprocessing.ICA(
            n_components=self.config.ica_components,
            random_state=self.config.ica_random_state,
            method=self.config.ica_method,
            # fit_params=self.config.ica_fit_params,
            max_iter=1500, # 500 for 'picard', too low for some subjects
            verbose=self.config.DBG
        )

        # Fit ICA, calculate components
        # decim = 2 to speed things up a little
        ica.fit(filt_raw, picks=eeg_picks, decim=self.config.ds_rate, verbose=self.config.DBG)

        return ica, filt_raw
    
    def save_ica_solution(self, ica: mne.preprocessing.ICA, subject, session):
        file_name = self.get_ica_folder_and_file_name(subject, session, "_ica.fif")
        ica.save(file_name, overwrite=True, verbose=self.config.DBG)

    def save_ica_solution_with_excludes(self, ica: mne.preprocessing.ICA, subject, session):
        file_name = self.get_ica_folder_and_file_name(subject, session, "_excluded_ica.fif")
        ica.save(file_name, overwrite=True, verbose=self.config.DBG)

    def load_ica_solution(self, subject, session) -> mne.preprocessing.ICA:
        file_name = self.get_ica_folder_and_file_name(subject, session, "_ica.fif")
        ica = mne.preprocessing.read_ica(file_name, verbose=self.config.DBG)
        return ica
    
    def load_ica_solution_with_excludes(self, subject, session) -> mne.preprocessing.ICA:
        file_name = self.get_ica_folder_and_file_name(subject, session, "_excluded_ica.fif")
        ica = mne.preprocessing.read_ica(file_name, verbose=self.config.DBG)
        return ica
    

    def find_excluded_components_and_report(self, ica: mne.preprocessing.ICA, rawdata: mne.io.Raw, filtered_raw: mne.io.Raw, subject, session) -> mne.preprocessing.ICA:
        # Create the report
        report = mne.Report(title=f'ICA_S{subject}_B{session}', verbose=self.config.DBG)
        
        # Add raw epochs
        report.add_raw(filtered_raw, f'RawData_S{subject}_B{session}', psd=True) # butterfly=False -> No more display of the raw channels over time...

        # Add ICA components
        report.add_ica(ica, f'ICA_S{subject}_B{session}', inst=filtered_raw)

        # filt_raw = rawdata.copy().filter(l_freq=1.0, h_freq=None)
        # explained_var_ratio = ica.get_explained_variance_ratio(filt_raw)
        # for channel_type, ratio in explained_var_ratio.items():
        #     print(f"Fraction of {channel_type} variance explained by all components: {ratio}")

        source_fig = ica.plot_sources(filtered_raw, show_scrollbars=False, show=False)
        source_fig_name = self.get_ica_folder_and_file_name(subject, session, "sources.png")
        source_fig.savefig(source_fig_name)

        # 2. Plot all ICA sources
        report.add_figure(source_fig, title=f'ICA Sources - S{subject}_B{session}')
        
        components_fig = ica.plot_components(show=False)
        if isinstance(components_fig, list):
            for idx, fig in enumerate(components_fig):
                report.add_figure(fig, title=f'ICA Component {idx} - S{subject}_B{session}')
        else:
            # components_fig_name = self.get_ica_folder_and_file_name(subject, session, "components.png")
            # components_fig.savefig(components_fig_name)

            # Plot ICA components spatial maps
            report.add_figure(components_fig, title=f'ICA Components - S{subject}_B{session}')

        ica.exclude = []

        print(f"\nDetecting sources correlated with Mouth Movements")
        eMg_idx, scores = ica.find_bads_muscle(rawdata, verbose=True)     
        ica.exclude.extend(eMg_idx)   
        mouth_scores_fig = ica.plot_scores(scores, title=f"ICA components Mouth scores", show=False)

        if len(eMg_idx) > 0:
            fig_sources = ica.plot_sources(rawdata, picks=eMg_idx, show_scrollbars=False, show=False)
            # clear eMg_idx from the exclude list to avoid displaying them in the next plots
            ica.exclude = [idx for idx in ica.exclude if idx not in eMg_idx]

            report.add_figure(fig_sources, title=f'Sources of Mouth Components - S{subject}_B{session}')
            report.add_figure(mouth_scores_fig, title=f'ICA Component Scores Mouth - S{subject}_B{session}')
            
            # Saving the eMg_idx for potential later use:
            exg_idx_file = self.get_ica_folder_and_file_name(subject, session, f"mouth_excluded.npy")
            np.save(exg_idx_file, eMg_idx)

        mouth_scores_fig_name = self.get_ica_folder_and_file_name(subject, session, f"mouth_scores.png")
        mouth_scores_fig.savefig(mouth_scores_fig_name)

        # Detect sources by correlation
        gaze_idx = []
        for ch in self.Gaze_channels:
            print(f"\nDetecting sources correlated with {ch} (Gaze)")
            eog_idx, scores = ica.find_bads_eog(rawdata, ch_name=ch, verbose=False)
            gaze_idx.extend(eog_idx)
            ica.exclude.extend(eog_idx)
            gaze_scores_fig = ica.plot_scores(scores, title=f"ICA components Gaze ({ch}) scores", show=False)

            if len(eog_idx) > 0:
                
                fig_sources = ica.plot_sources(rawdata, picks=eog_idx, show_scrollbars=False, show=False)
                ica.exclude = [idx for idx in ica.exclude if idx not in eog_idx]

                report.add_figure(fig_sources, title=f'Sources of Gaze Components ({ch}) - S{subject}_B{session}')
                report.add_figure(gaze_scores_fig, title=f'ICA Component Scores Gaze ({ch}) - S{subject}_B{session}')

            # gaze_scores_fig_name = self.get_ica_folder_and_file_name(subject, session, f"gaze_scores_{ch}.png")
            # gaze_scores_fig.savefig(gaze_scores_fig_name)

        blink_idx = []
        for ch in self.Blinks_channels:
            print(f"\nDetecting sources correlated with {ch} (Blink)")
            eog_idx, scores = ica.find_bads_eog(rawdata, ch_name=ch, verbose=False)
            blink_idx.extend(eog_idx)
            ica.exclude.extend(eog_idx)
            blink_scores_fig = ica.plot_scores(scores, title=f"ICA components Blink ({ch}) scores", show=False)

            if len(eog_idx) > 0:
                fig_sources = ica.plot_sources(rawdata, picks=eog_idx, show_scrollbars=False, show=False)
                ica.exclude = [idx for idx in ica.exclude if idx not in eog_idx]
                
                report.add_figure(fig_sources, title=f'Sources of Blink Components ({ch}) - S{subject}_B{session}')
                report.add_figure(blink_scores_fig, title=f'ICA Component Scores Blink ({ch}) - S{subject}_B{session}')

            # blink_scores_fig_name = self.get_ica_folder_and_file_name(subject, session, f"blink_scores_{ch}.png")
            # blink_scores_fig.savefig(blink_scores_fig_name)

        # Add all excluded components and remove potential duplicates from the above computation
        ica.exclude.extend(eMg_idx)
        ica.exclude.extend(gaze_idx)
        ica.exclude.extend(blink_idx)
        ica.exclude = sorted(list(set([int(x) for x in ica.exclude])))

        # Add text explaining which components are suggested for exclusion
        exclusion_text = f"Suggested components to exclude for EXG: {ica.exclude}. Total: {len(ica.exclude)} components."
        report.add_html(f'<h3>ICA Exclusion Information</h3><p>{exclusion_text}</p>', title='ICA Exclusions')
        
        # Save the report
        report_file = self.get_ica_folder_and_file_name(subject, session, "_ICA_report.html")
        report.save(report_file, overwrite=True)

        del report
        # Closing all figures to free up memory
        import matplotlib.pyplot as plt
        plt.close('all')
        del fig_sources
        del mouth_scores_fig
        del gaze_scores_fig
        del blink_scores_fig

        return ica

    def save_events_file(self, events, kept_indices, subject, session):

        events['original_idx'] = events.index
        # Standarize and save events
        events = add_condition_tag(events)
        events = add_block_tag(events, N_B=session)
        events = delete_trigger_column(events)
        events = standardize_labels(events)

        if subject == 3 and session == 1:
            if 'condition' in events.columns:
                # ad-hoc modification
                events.loc[80:119, 'condition'] = 2
                if self.config.DBG: print("✓ AdHoc correction applied for S3_B1")
            # Verified OK!
            # code_0_count = (events['condition'] == 0).sum()
            # code_1_count = (events['condition'] == 1).sum() 
            # code_2_count = (events['condition'] == 2).sum()

            # expected_0 = 40  # Pronounced trials
            # expected_1 = 40  # Imagined trials  
            # expected_2 = 120 # Visually guided trials (80 original + 40 corrected)

            # if code_0_count == expected_0 and code_1_count == expected_1 and code_2_count == expected_2:
            #     if self.config.DBG:
            #         print("✓ AdHoc correction successful for Subject 3 Block 1")
            #         print(f"  - condition 0 (Pronounced): {code_0_count} trials")
            #         print(f"  - condition 1 (Imagined): {code_1_count} trials")
            #         print(f"  - condition 2 (Visually guided): {code_2_count} trials")
            # else:
            #     error_msg = (
            #         f"Correction validation failed. Expected: "
            #         f"0={expected_0}, 1={expected_1}, 2={expected_2}. "
            #         f"Got: 0={code_0_count}, 1={code_1_count}, 2={code_2_count}"
            #     )
            #     raise ValueError(error_msg)

        # events = events.iloc[kept_indices].reset_index(drop=True)
        events = events[events['original_idx'].isin(kept_indices)]
        events = events.drop(columns=['original_idx']).reset_index(drop=True)

        if self.config.DBG: print(f"Filtered events: {len(events)} remaining.")

        # Save events
        file_name = self.handle_folder_and_file_name(subject, session, "_events.dat")
        if self.config.DBG: print(f"Saing events file at {file_name}")
        events.to_csv(file_name, index=False)

    def save_baseline(self, baseline_epochs: mne.Epochs, subject, session):
        file_name = self.handle_folder_and_file_name(subject, session, "_baseline-epo.fif")
        if self.config.DBG: print(f"Saing baseline epochs at {file_name}")
        baseline_epochs.save(file_name, fmt="double", split_size="2GB", overwrite=True)

    def save_eeg(self, eeg_epochs: mne.Epochs, subject, session):
        file_name = self.handle_folder_and_file_name(subject, session, "_eeg-epo.fif")
        if self.config.DBG: print(f"Saing eeg epochs at {file_name}")
        eeg_epochs.save(file_name, fmt="double", split_size="2GB", overwrite=True)

    def save_emg(self, emg_epochs: mne.Epochs, subject, session):
        file_name = self.handle_folder_and_file_name(subject, session, "_emg-epo.fif")
        if self.config.DBG: print(f"Saing emg epochs at {file_name}")
        emg_epochs.save(file_name, fmt="double", split_size="2GB", overwrite=True)

    def load_emg(self, subject, session) -> mne.Epochs:
        file_name = self.handle_folder_and_file_name(subject, session, "_emg-epo.fif")
        if self.config.DBG: print(f"Loading emg epochs from {file_name}")
        return mne.read_epochs(file_name, preload=True, verbose="WARNING")
    
    def load_eeg(self, subject, session) -> mne.Epochs:
        file_name = self.handle_folder_and_file_name(subject, session, "_eeg-epo.fif")
        if self.config.DBG: print(f"Loading eeg epochs from {file_name}")
        return mne.read_epochs(file_name, preload=True, verbose="WARNING")

    def adhoc_fixes(self):
        if 3 in self.config.subjects: adhoc_subject_3(root_dir=self.config.save_dir)

    def get_ica_folder_and_file_name(self, subject, session, file_suffix):
        file_path = Path(self.config.ica_dir) / (sub_name(subject) + "/ses-0" + str(session))
        ensure_dir(str(file_path))
        return file_path / (sub_name(subject) + "_ses-0" + str(session) + file_suffix)

    def handle_folder_and_file_name(self, subject, session, file_suffix):
        file_path = Path(self.config.save_dir) / (sub_name(subject) + "/ses-0" + str(session))
        ensure_dir(str(file_path))
        return file_path / (sub_name(subject) + "_ses-0" + str(session) + file_suffix)