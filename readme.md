# TODO

=> Jardinage TFR baseline, géré
=> Fixer TFR ou TIME, TFR FULL ou par bande? FINAL_TFR_FULL
=> Sensor contribution? TIME d'abord?
==> MNE vs searchlight?

=> RSA/decoding par paires


=> Xie et al. 2022: structure de dissimilarité paire à paire entre les mots préservée entre inner et overt speech?? isoler des proprietés interprétable -> est-ce que les mots diffèrent les uns des autres?
==> decoding: oneVSrest? par paire? train Up/Down test right/left? -> axes UD/LR bien différents?
==> comparer à des matrices 'modèles' (corrélations) obtenues selon similarité ortho/phonémique/etc...;; ou à une matrice qui aggrègent celles-ci?

==> Decoding pour voir où et quand se trouve l'info (capteurs, temps)
==> Puis voir les matrices de dissimilarités
==> RSA à bien comprendre en général 

- Vérifier code stats()
- M-CCA pour aligner les participants entre eux (Overt d'abord)
- Inner:
    - Decoding en Tfreq
    - Se limiter à certains capteurs (à définir/justifier)
    - Utiliser d'autres decodeurs (àvoir selon puissance de calcul dispo) -> CNN de "Dirani & Pylkänen - 2024"
- Deepdive into Xie et al.

# Report TODO:
- CTRL+F (TODO in the FAQ document) https://sdrive.cnrs.fr/s/PMHGsRTFNygAQBe?dir=/Report&editing=false&openfile=true
- include signed anti-plagia charter : https://www.grenoble-inp.fr/medias/fichier/anti-plagiarism-charter_1593801252618-pdf
- find the anti-plagiarism charter, sign it and include it into your internship report. Include a
paragraph detailing which AI-tools were used, if any, and how they were used to write the internship
report.
- Discuss and select with your internship supervisor a model paper (“article type”), which will guide
you for the structure of your internship report and send it to the Master’s directors (to be done before
May, 1st).
- Your internship report should be finalized and sent, at the latest, a full week before your defense. To
compute your exact deadline
- The “external reviewer” will be selected by your internship supervisor(s), in agreement and after
discussions with you. The criteria for external reviewers are as follows
## External reviewer criteria:
- The external reviewer is another researcher (i.e., a “permanent” researcher or teacher, or a post-
doctoral researcher or equivalent, but not a PhD student), preferably expert in the research
domain of your internship project, and at least familiar enough with the domain to provide a
pertinent evaluation;
- The external reviewer is not a member of the research team(s) of the internship supervisor(s).
This is an easy criterion to verify for most French labs, but it can be tricky for some labs (small
ones) or some private companies, which are not structured in “research teams”. If you are in
doubt concerning the eligibility of a potential external reviewer, contact us.
- The external reviewer is not involved in ongoing or past collaborations with the internship
supervisor(s) on a topic closely related to your research project. To verify this criterion, in practice,
we verify the researchers’ publication lists (at least up to 10 years prior; older collaborations do
not count), and lists of funded projects when available.
-  Select, with your internship supervisor(s), an external reviewer for your defense, verify that he·she
satisfies the criteria above, and contact them to get their agreement, inform them of their role (send them
this whole document, or copy-paste Section 12), check that he·she is able to attend the defense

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

To delete files based on their name, recursively (remove '-delete' to just list them):
```bash
find . -name "*.h5" -type f -delete
```

# Soutenance

Concernant la présentation, ça s'est plutôt bien passé, ils ont posé beaucoup de questions pendant que je présentais. Ils ont par exemple demander pourquoi est-ce qu'on s'attendrait à observer des différences entre Overt et Covert speech production, ou pourquoi est-ce que la production de covert speech serait plus 'distribuée' que la production overt. J'ai eu du mal à fournir des réponses.
Aussi, pour le décodage de covert speech, Elin proposait de regarder si les patterns observés pendant la présentation du stimuli étaient les même que pour l'overt speech afin de vérifier que les participants étaient bien attentifs à ce moment là et pour vérifier aussi le bon fonctionnement du pipeline en général.
Il y a eu un peu de confusion sur les résultats de decoding et les matrices de généralisation avec train time/test time, dans quelle(s) condition(s).. Il faudra que j'améliore cette partie pour que ce soit plus clair. On a fait beaucoup d'aller-retour entre les slides à cause des questions donc ça n'a pas aidé, mais je pense qu'il faut que ce soit plus clairement présenté.
Il y a aussi eu des questions sur la procédure exacte de passation de l'expérience par Nieto et al. (à quel points les essais étaient randomisés entre les conditions overt, covert, typiquement) aux-quelles je n'ai pas forcément su répondre précisément donc ça aussi il faudra que je l'ai mieux en tête le jour de la soutenance.
Dans l'ensemble il faut que je sois bien meilleur sur la partie théorique pour la vraie soutenance.