# Installation

## Data downloading
Raw data is to be downloaded from [Nieto et al. github page](https://github.com/N-Nieto/Inner_Speech_Dataset) and placed in the root directory ds003626/   

My data folder organization can be found in the data_tree.txt file. Most of its creation should be automatic once the data is downloaded.
    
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

# PreProcessing pipeline

Preprocessing is responsible for computing MNE Epochs from the raw .bdf files, it can be run as follows (after having created the appropriate .json file for the configuration, example .json are given in the src/parameters/ folder):

```bash
cd src/
python preprocessing.py parameters/preprocessing.json
```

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

## Naming specificity
_NO_EMG_ICA (or NEMG): Means EMG components from ICA were *not taken into account* (ie *are included*)!

# Finding the best decoding parameters
A grid search algorithm was implemented to test multiple parameter configurations at once (see src/parameters/grid_search.py, note that any parameter contained in the src/handlers/condig.Configuration class can be added and set in the json file), allowing for automated tests.

```bash 
cd src/
python grid_search.py parameters/grid_search.json 
```

# Decoding
The main decoding script can be launched as follows :

```bash 
cd src/
python decoding.py parameters/decoding.json 
```

Its behaviour is similar to the grid search script, but it does not provide the metrics for all configurations in the end.    
The decoding script can also execute the temporal generalization, based on the 'do_generalize' boolean defined line 10. All the results (figures and temporary data) will be saved in the path provided in the .json configuration file.

Note: if parameters are added to the configuration files, appropriate naming handling should also be made in the '__post_init__' function.

# Cross-condition generalizing
Cross-condition decoding and generalizing can be run as follows :

```bash 
cd src/
python cross_cond.py parameters/cross_cond.json 
```

The 'test_condition' field corresponds to the training condition (to be set using one of the following values : "PUD", "PUL", "PUR","PDL", "PDR", "PLR", "PUDLR"). Testing condition will always be set to "IUD", "IUL", "IUR","IDL", "IDR", "ILR", "IUDLR" (hardcoded).

# Computing similarity matrixes
Similarity matrixes can be run as follows :

```bash 
cd src/
python similarity.py parameters/similarity.json 
```

Similarity matrixes are computed based on [this github function (L168)](https://github.com/TheNeuromancer/CoefficientGeometry/blob/main/standalone_functions.py)     
Similarity computation uses the patterns computed for decoding/generalizing, so re-using the same result folder will automatically fetch the trained classifiers, if configuration matches.

# Aggregating results
When decoding, generalizing and similarity matrixes where obtained separately for the various possible condition pairs, they can be aggregated together using the 'pair vs all' script. It can be run as follows :

```bash 
cd src/
python pair_vs_all.py parameters/pair_vs_all.json 
```

This script is highly hardcoded and barely modular. A few options are available as boolean values in the lines 12-14.

# Representation Similarity Analysis

Reference RDMs are computed using the 'get_reference_RDMs' function, which relies on external github repository and models.
The Master's project reference RDMs that were computed are saved for reference in the src/ref_rdms folder, and can be copied/moved as needed.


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

Activating the environment:
```bash
conda activate <env-name>
```

Returning to base environment:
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

Removing an environment:
```bash
conda remove --name <env-name> --all
```

## General purpose

To display the arborescence of a repository (current in the following example), and present files ('//F' argument)
```bash
cmd //c tree //F .
```

To delete files based on their name, recursively (remove '-delete' to just list them):
```bash
find . -name "*.h5" -type f -delete
```

To copy folders/files with some excludes: 
Windows style
```bash
robocopy ./source/ ./target/ /E /XF *.npy *.csv
```
Linux style
```bash
rsync -av --exclude="*.npy" --exclude="*.csv" ./source/ ./target/ 
```

# Contact information
[Contact](mailto:virgile.segaux@univ-amu.fr)   
