# TODO

- Remove EXG channels from bad_channels that where automatically computed.
- Compute ICA on manually checked data
    - Fit on raw data, filtered 1Hz and Notch (50Hz)
    - Fetch annotations and bad channels from manual checked
- Compute ICA on automatically checked data:
    - Fit on raw data, filtered 1Hz and Notch (50Hz)
    - Fetch annotations from manual checked
    - Fetch bad channels from auto check
- Apply ICA on raw filtered data [0.1, 40]Hz
- Interpolate bad channels from that data (in both situations from above)
- Epochs creation and rejection of reject={“eeg": 150e-6}

# Data

Database is to be downloaded and place at the root of this repo, inside a 'data' folder (https://sdrive.cnrs.fr/s/sLcaYwy7wYpWgok).

The inner speech dataset git is to be clone directly inside this git repo:
```bash
git clone https://github.com/N-Nieto/Inner_Speech_Dataset.git
```

# Scripts

## TODOs
Whenever a new parameter is added in the Grid search configuration: 
- Add the parameter to the Config dataclass in config_handler.py, and update the __post_init__ method to include it in the results folder name and path.
- Update the results_handler.py to include the new parameter in the results dictionary that is saved for each run.

## grid_search.py
Runs analysis on EEG data based on a .json configuration file.  Configuration file path is given as an argument when running the script:

```bash 
python grid_search.py parameters/GS_my_data.json 
```

Results are saved in a subfolder named after the configuration file (e.g. results/GS_my_data). An example of such results folder structure is given below:
│   GS.csv # metrics for each grid-search parameter combination, averaged  across subjects    
├───PUDLR_lda__hilbert    
│   │   config.json    
│   │   subj10_results.csv    
│   │   subj1_results.csv    
│   │   subj2_results.csv    
│   │   subj3_results.csv    
│   │   subj4_results.csv    
│   │   subj5_results.csv    
│   │   subj6_results.csv    
│   │   subj7_results.csv    
│   │   subj8_results.csv    
│   │   subj9_results.csv    
│   └───figures    
│           decoding_acc_over_time.png    
├───PUDLR_logistic__hilbert    
│   │   config.json        
│   │   subj10_results.csv    
│   │   subj1_results.csv    
│   │   subj2_results.csv    
│   │   subj3_results.csv    
│   │   subj4_results.csv    
│   │   subj5_results.csv    
│   │   subj6_results.csv    
│   │   subj7_results.csv    
│   │   subj8_results.csv    
│   │   subj9_results.csv    
│   └───figures    
│           decoding_acc_over_time.png    
└───PUDLR_svm__hilbert    
    │   config.json    
    │   subj10_results.csv    
    │   subj1_results.csv    
    │   subj2_results.csv    
    │   subj3_results.csv    
    │   subj4_results.csv    
    │   subj5_results.csv    
    │   subj6_results.csv    
    │   subj7_results.csv    
    │   subj8_results.csv    
    │   subj9_results.csv    
    └───figures    
            decoding_acc_over_time.png    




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


