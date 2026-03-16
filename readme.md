# TODO
LUNDI 16/03 14H
    - Algo de detection d'onsets à revoir?
    - Généralisation avec Onsets (_2 pour ceux discutés par mail; _retry pour ceux avec une version 'corrigée' des calculs d'onsets (seuils, fenetre, durée...))
    - Rotation angles à regarder?
    - 


- Vérifier code stats()
- M-CCA pour aligner les participants entre eux (Overt d'abord)
- Inner:
    - Decoding en Tfreq
    - Se limiter à certains capteurs (à définir/justifier)
    - Utiliser d'autres decodeurs (àvoir selon puissance de calcul dispo) -> CNN de "Dirani & Pylkänen - 2024"
- Deepdive into Xie et al.

- Rotation angle: faire varier la régularisation+voir impact sur matrices

- 1. EMG ne garder que les onsets "bien" calculés? + strict sur les thresholds (réduire la fenetre de recherche aussi)
    - afficher onset en fonction de epoch pour chaque sujet, pour voir les tendances

    - Si pas mieux -> oublier les onsets..!
- aligner sur les onsets moyens (par session, par participant)? -> regression de la courbe onsets/epoch par sujet?




# PreProcessing pipeline
## Step description
01. Loads raw data, sets montage
02. Marks bad channels (do not interpolate yet)
03. Detects and annotates muscular artifacts (bad segments), creates annotations on a copy of raw
04. Fits ICA on a filtered (>1 Hz) copy of raw
05. Finds EOG components and sets ica.exclude
06. Applies ICA to the unfiltered raw, raw_clean = ica.apply(raw.copy())
07. Sets EEG reference (CAR)
08. Interpolates bad channels
09. Create epochs from raw_clean_filtered (e.g., 1–40 Hz, etc) with reject_by_annotation=True
10. Post-processes epochs, checks metadata, applies baseline (or not), etc

## Naming
_NO_EMG_ICA: Means EMG components from ICA were NOT TAKEN INTO ACCOUNT ie ARE INCLUDED!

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


