# Data

Database is to be downloaded and place at the root of this repo, inside a 'data' folder (https://sdrive.cnrs.fr/s/sLcaYwy7wYpWgok).

The inner speech dataset git is to be clone directly inside this git repo:
```bash
git clone https://github.com/N-Nieto/Inner_Speech_Dataset.git
```

# Scripts

- exploration.py (Inner_Speech_Dataset exploration tutorial adaptation)
- mne_explore.py (Starting dataset importation with MNE)

# Useful commands

## Environment management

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


