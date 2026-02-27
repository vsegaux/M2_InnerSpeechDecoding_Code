# TODO

- Check with Christelle for ICA flat components
- Deepdive into Xie et al.
## Reunion vendredi 27/02
- Vérifier le script/pipeline complet de préprocessing -- Discuter des topos étranges
- Inspecter les données/epochs
    - S1_B1: D8,9,10; A13, B29? C7? C8-C21? et C26-C32
        - 1425-1475
        - 1050-1060
- drive

TODO: vérifier la frequence d'échantillonage, pour etre au minimum a 256, voir 128 au final
TODO: check le signal filtré/prèt à etre epoché! vérifier qu'il ait l'air ok (potentiellement retier/assouplir le reject sur certains sujets)
TODO: Utiliser les epochs RAW EMG si on veut classifier en se basant dessus! -> Avoir une pipeline qui ne les filtre pas-> Permet de décoder sur les periodes de mouvement (overt)

TODO: palette de couleur 'RdBu'? avec la chance à 0

# PreProcessing pipeline
## Step description
1. Inspection visuelle avec premier filtrage entre 0.1 et 40 Hz, on marque les “bad channels” et “bad segments”.
2. Common average referencing (this excludes bad channels by default). TODO: potentiellement à déplacer (après ICA voir après interpolation), à discuter dans l'équipe! + comparer pour un sujet si les composants corrélés sont les memes avec/sans referencing
3. ICA with 1 Hz HP filter (again excluding bad channels), remove artefacts (detected by correlation with EXG channels) 
4. Apply ICA solution to “raw” TODO: Unfiltered!! (0.1-40 Hz) signal.
5. Interpolate bad channels (see https://mne.tools/stable/generated/mne.io.Raw.html#mne.io.Raw.interpolate_bads).
6. Epochs creation, rejecting epochs that we annotated in 1. and further excludes epochs with activity larger than  reject={“eeg": 150e-6}


## 
01. Loads raw for the entire experiment, sets montage
02. Marks bad channels (do not interpolate yet)
03. Fits ICA on a filtered (>1 Hz) copy of raw
04. Finds EOG components and sets ica.exclude
05. Applies ICA to the unfiltered raw, raw_clean = ica.apply(raw.copy())
06. Sets EEG reference (CAR)
07. Interpolates bad channels
08. Create epochs from raw_clean_filtered (1–40 Hz, etc) with reject_by_annotation=True
09. Post-processes epochs, checks metadata, baseline, etc


 ## Steps as implemented
1. data_inspection.py: Manually or automatically inspect the data. Manually inspecting it allows to reject bad channels and annotate bad periods. Automatical inspection only tags bad channels.    
    - Filtering is based on given configuration file, recommendations are [0.1, 40]Hz    
2. ica.py or ica_multiprocess.py:    
    - Fetches both previously inspected ('annotated') data and the raw data.    
    - Raw data is annotated using the inspected data.    
    - Reference is set on raw data using reference channels (EXG1 and EXG2).    
    - Raw data is filtered High-Pass at 1Hz.    
    - Raw data is filtered using a Notch filter with cutting frequencies [50, 100, 150, 200, 250].    
    - ICA is fitted on filtered raw data (excluding EXG channels).    
    - Components to exclude are computed using correlation with EXG channels (3 to 8).    
    - The final ICA solution is saved on disk for later use.    
3. preprocessing.py: Loads raw data and applies the fitted ICA and configured filtering to create and save epochs.
    - Fetches both previously inspected ('annotated') data and the raw data.  
    - Raw data is annotated using the inspected data.    
    - Raw data is filtered using configured filtering, recommended [0.1, 40]Hz.    
    - ICA solution is applied on filtered raw data.    
    - Bad channels are interpolated from the resulting data.    
    - MNE-Epochs are created and saved on disk for both EEG and EXG channels.    
        - Rejection from signal higher than threshold (150e-6 for now) is NOT made here to prevent event indexing issues. This rejection is currently implemented when loading the data.    

# Data
## Raw data location
Raw data was downloaded from [Nieto et al. github page](https://github.com/N-Nieto/Inner_Speech_Dataset) and place in the root directory ds003626/    
    
The full raw .bdf file for each subject can be retrieved at    
```
ds003626\sub-01\ses-01\eeg\sub-01_ses-01_task-innerspeech_eeg.bdf
```

Other raw files are available in the following path:
```
ds003626\sub-01\ses-01\sub-01_ses-01{FILENAME}_eeg.bdf
```

Latest computed annotations and bad channels are saved in .npy files at the following path:
```
ds003626\sub-01\ses-01\sub-01_ses-01_annotations_and_bads.npy
```

The ds003626/derivatives/ folder contains processed data, including the ICA solution and the epochs. The ICA solution is saved for each subject and session in the following path (based on the configuration file used for the preprocessing):
```
ds003626\derivatives\ICA\sub-01\ses-01\sub-01_ses-01_excluded_ica.fif
```

Finally, the preprocessed data (ICA applied, filtered, bad channels interpolated) is saved in the following path:
```
ds003626\derivatives\{DATATYPE}\sub-01\ses-01\sub-01_ses-01_eeg-epo.fif
```
Along with the associated events.dat file.    
'DATATYPE' will depend on the preprocessing configuration, here is the typical example for its value: 'LC0.1_HC40_Notch_True_DS4_ICATrue_BaselineFalse'

# Scripts

## TODOs
Whenever a new parameter is added in the Grid search configuration: 
- Add the parameter to the Config dataclass in config_handler.py, and update the __post_init__ method to include it in the results folder name and path.
- Update the results_handler.py to include the new parameter in the results dictionary that is saved for each run.

## grid_search.py
Tries to find the best classifier and hyperparameters for time decoding of the preprocessed EEG data.
Runs analysis on EEG data based on a .json configuration file. Configuration file path is given as an argument when running the script:

```bash 
python grid_search.py parameters/GS_ICA.json 
```


# Useful commands

## Environment management

Conda environment can be installed using the spec-file.txt as follows:
```bash
conda create --name decoding_env --file spec-file.txt
```

### Using anaconda:

Getting conda to work with git bash on windows (adapt file path if needed):
```bash
source /C/code/Miniconda/etc/profile.d/conda.sh
conda init bash
```

Creating an environment (with optionnal python specific version):
```bash
conda create -n <env-name> python=3.9
```

Activating it:
```bash
conda activate <env-name>
```

And back to base env.:
```bash
conda activate
```

Listing all environments:
```bash
conda info --envs
```

Creating a spec file to build identical envrironment:
```bash
conda list --explicit > spec-file.txt
```

Creating an environment based on the spec-file:
```bash
conda create --name <env-name> --file spec-file.txt
```

Removing an environment:
```bash
conda remove --name <env-name> --all
```

## General purpose

To display the arborescence of a repository (current in the following example), and present files ('//F' argument)
```bash
cmd //c tree //F .
```


