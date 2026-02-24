# TODO

- Check with Christelle for ICA flat components
- Fetch channel contributions
- Try time generalization
- Deepdive into Xie et al.

# PreProcessing pipeline
## Step description
1. Inspection visuelle avec premier filtrage entre 0.1 et 40 Hz, on marque les “bad channels” et “bad segments”.
2. Common average referencing (this excludes bad channels by default).
3. ICA with 1 Hz HP filter (again excluding bad channels), remove artefacts (detected by correlation with EXG channels) 
4. Apply ICA solution to “raw” (0.1-40 Hz) signal.
5. Interpolate bad channels (see https://mne.tools/stable/generated/mne.io.Raw.html#mne.io.Raw.interpolate_bads).
6. Epochs creation, rejecting epochs that we annotated in 1. and further excludes epochs with activity larger than  reject={“eeg": 150e-6}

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


