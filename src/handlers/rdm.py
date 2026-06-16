import numpy as np
import epitran
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import squareform
from mne_rsa import rsa, rdm_epochs, plot_rdms
import mne
from tqdm import tqdm

from handlers.config import Configuration
from handlers.figures import FigureHandler
from handlers.path import build_common_cfg_file, build_common_cfg_dir
# from handlers.analysis import AnalysisHandler
# from handlers.results import ResultsHandler
# import gc
# from tqdm import tqdm
# import argparse
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns


class RDMHandler:
    def __init__(self, config: Configuration):
        self.config = config

        self.common_dir = Path(self.config.results_path).parent.parent / "RDM"

        self.fig_handler = FigureHandler(config)

        self.words_es = ["arriba", "abajo", "derecha", "izquierda"]
        self.words_en = ["up", "down", "right", "left"]

        self.overt_conditions = ["PUD", "PUL", "PUR","PDL", "PDR", "PLR"]
        self.covert_conditions = ["IUD", "IUL", "IUR", "IDL", "IDR", "ILR"]

        self.axis_category = {
            "arriba": "vertical",
            "abajo": "vertical",
            "derecha": "horizontal",
            "izquierda": "horizontal"
            }

    def _normalized_levenshtein(self, a: str, b: str, method: str = "distance") -> float:
        from rapidfuzz.distance import Levenshtein
        """
        Normalized Levenshtein distance in [0, 1].
        0 = identical, 1 = maximally different relative to string length.
        """
        
        if method == "distance":
            return Levenshtein.distance(a, b) / (len(a) + len(b))
            # return Levenshtein.distance(a, b) / (max(len(a), len(b)))
            # return Levenshtein.normalized_distance(a, b)
        elif method == "similarity":
            return 1.0 - Levenshtein.normalized_similarity(a, b)
        else:
            raise ValueError("Invalid method. Use 'distance' or 'similarity'.")

    def _build_rdm_from_strings(self, items, method="distance"):
        """
        Build an NxN RDM from a list of strings using normalized Levenshtein distance.
        """

        n = len(items)
        rdm = np.zeros((n, n), dtype=float)
        
        for i in range(n):
            for j in range(n):
                rdm[i, j] = self._normalized_levenshtein(items[i], items[j], method=method)

        return rdm
        
    def _build_semantic_rdm(self, items):
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        # Installed manually since download is failing every time...
        model_path = "handlers/paraphrase-multilingual-MiniLM-L12-v2"
        model = SentenceTransformer(model_path)

        embeddings = model.encode(items, convert_to_numpy=True)
        sim = cosine_similarity(embeddings)
        semantic_rdm = 1.0 - sim

        np.fill_diagonal(semantic_rdm, 0.0)
        return semantic_rdm

    def _build_axis_rdm(self, axis_dict):
        n = len(self.words_es)
        axis_rdm = np.zeros((n, n), dtype=float)

        for i, wi in enumerate(self.words_es):
            for j, wj in enumerate(self.words_es):
                axis_rdm[i, j] = 0.0 if axis_dict[wi] == axis_dict[wj] else 1.0

        return axis_rdm
    
    def _build_phonological_rdm(self, items):
        epi = epitran.Epitran("spa-Latn")
        # Convert each word to IPA / phonological string
        phon_strings = [epi.transliterate(w) for w in items]
        return self._build_rdm_from_strings(phon_strings, method="distance")
    
    def _pixel_overlap(self, image1, image2):
        from PIL import Image
        """
        PO (pixel overlap) is defined as 1/np.srt(npixels) * np.sqrt(sum(intensity(pixel1) - intensity(pixel2))**2)
        see also https://stackoverflow.com/questions/16068150/euclidean-distances-between-several-images-and-one-base-image
        df = np.asarray(x - y)                # the difference between the images
        dst = np.sqrt(np.sum(df**2, axis=1))  # their euclidean distances
        """

        # importing images in grayscale
        img1 = np.asarray(Image.open(image1).convert("L")).astype(np.float32)
        img2 = np.asarray(Image.open(image2).convert("L")).astype(np.float32)

        # commuting the total number of pixels
        npixels = img1.shape[0] * img1.shape[1]

        # computing the average pixel overal
        df = img1 - img2
        PO = np.sqrt(np.sum(df**2)) / np.sqrt(npixels)

        return(PO)
    
    def perimetricComplexity(self, image_file):
        from PIL import Image, ImageChops, ImageStat
        import itertools, functools
        import math

        """
        Calculates perimetric complexity of an image,
        based on the Pelli algorithm as described here:
        http://www.mathematica-journal.com/2012/02/perimetric-complexity-of-binary-digital-images/
        See the above link for a more detailed discussion of the offsets used below.
        I've only tried this out on images with the contrast ramped up, so there's only black & white, no grey. 

        Citation: D. G. Pelli, C. W. Burns, B. Farell, and D. C. Moore-Page,
        “Feature Detection and Letter Identification,”
        Vision Research, 46(28), 2006 pp. 4646-4674.
        www.psych.nyu.edu/pelli/pubs/pelli2006letters.pdf.

        args: image_file (str) path to image file.
        """
        img = Image.open(image_file)
        
        # See link above for description of these offsets. 
        # Briefly, they represent various ways an image can be shifted by one pixel (up, up&right, right, right&down, etc.)
        offsets1 = [x for x in itertools.product([-1,1,0], repeat=2) if x != (0,0)]
        offsets2 = [x for x in offsets1 if abs(x[0]-x[1]) == 1]

        # Get 1-pixel perimeter
        offsets = []
        offsets.append(img)
        for x_offset, y_offset in offsets1:
            offsets.append(ImageChops.offset(img, x_offset, y_offset))
        composite = functools.reduce(lambda x,y: ImageChops.darker(x, y), offsets)
        perimeter = ImageChops.subtract(img,composite)
        perimeter = ImageChops.invert(perimeter)

        # Thicken perimeter to 3 pixels
        offsets = []
        for x_offset, y_offset in offsets2:
            offsets.append(ImageChops.offset(perimeter, x_offset, y_offset))
        composite = functools.reduce(lambda x,y: ImageChops.darker(x, y), offsets)
        composite = ImageChops.invert(composite)
        perimeter = ImageStat.Stat(composite).sum[0]/(255*3) #adjusting for the fact that 255 is the max value in the RGB color system, and that we'd thickened the perimeter to 3 pixels

        # Calculate ink area
        img = ImageChops.invert(img)
        inkArea = ImageStat.Stat(img).sum[0]/255 #adjusting for the fact that 255 is the max value in the RGB color system
        PC = perimeter**2/(inkArea*4*math.pi)
        
        return(PC)

    def _build_visual_rdm(self, picture_pathes):
        from scipy.spatial.distance import correlation
        import torch
        import torchvision.transforms as transforms
        from PIL import Image
        import cornet # https://github.com/dicarlolab/CORnet

        # loading a pretrained CorNet-S -> might not work directly, I had to download it manually and place it in the proper directory.
        model = cornet.cornet_s(pretrained=False)

        # loading the manually downloaded weights from a local file
        dir_override = build_common_cfg_dir(self.common_dir, new_repo="ref")
        # Downloaded manually
        checkpoint = torch.load(dir_override / "cornet_s.pth", map_location=torch.device("cpu"), weights_only=False)

        # applying the weights to the model
        model.load_state_dict(checkpoint["state_dict"])
        model.to("cpu")
        model.eval()

        # defining image preprocessing
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        #  extracting the actual model
        cornet_s = model.module

        # defining layers of interest
        layers = {
            "V1": cornet_s.V1, 
            "V2": cornet_s.V2, 
            "V4": cornet_s.V4, 
            "IT": cornet_s.IT, 
            "decoder": cornet_s.decoder
        }

        # defining a function to extract embeddings at different layers
        def extract_features(image_path, layers):
            
            img = Image.open(image_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to("cuda" if torch.cuda.is_available() else "cpu")
            
            activations = {}

            # defining hooks to extract features from specific layers
            def get_activation(name):                
                def hook(model, input, output):                    
                    activations[name] = output.detach().cpu().flatten().numpy()                    
                return hook

            # list to store hooks for removal later
            hooks = []
            
            for name, layer in layers.items():                
                hook = layer.register_forward_hook(get_activation(name))
                hooks.append(hook)

            # forward pass through the model
            with torch.no_grad():                
                cornet_s(img_tensor)

            # removing hooks to free memory
            for hook in hooks:                
                hook.remove()

            # returning extracted features
            return activations

        # extracting embeddings for each image
        # dictionary to store features per layer
        features_per_layer = {layer: [] for layer in layers.keys()}

        # reordering image list based on `splitted_list_of_items`
        ordered_image_list = picture_pathes

        # for image_name in image_list:
        for image_path in ordered_image_list:
            features = extract_features(image_path, layers)
            for layer, embedding in features.items():
                features_per_layer[layer].append(embedding)

        n = len(picture_pathes)

        # PC = [self.perimetricComplexity(path) for path in picture_pathes]
        rdms = []
        for layer, features in features_per_layer.items():
            cur_rdm = np.zeros((n, n), dtype=float)
            print(f"Computing RDM for layer: {layer}")
            print(f"Features shape: {np.array(features).shape}")
            for i in range(n):
                for j in range(n):
                    cur_rdm[i, j] = correlation(features[i], features[j])
            np.fill_diagonal(cur_rdm, 0.0)
            rdms.append(cur_rdm)

        return rdms

    def get_reference_RDMs(self) -> tuple:
        try:
            orthographic_df = pd.read_csv(build_common_cfg_file(self.common_dir, "orthographic", ".csv", new_repo="ref"), index_col=0)
            phonological_df = pd.read_csv(build_common_cfg_file(self.common_dir, "phonological", ".csv", new_repo="ref"), index_col=0)
            semantic_df = pd.read_csv(build_common_cfg_file(self.common_dir, "semantic", ".csv", new_repo="ref"), index_col=0)
            axis_df = pd.read_csv(build_common_cfg_file(self.common_dir, "axis", ".csv", new_repo="ref"), index_col=0)
            visual_dfs = []
            for i in range(5):
                visual_df = pd.read_csv(build_common_cfg_file(self.common_dir, f"visual_{i}", ".csv", new_repo="ref"), index_col=0)
                visual_dfs.append(visual_df)
            dir_override = build_common_cfg_dir(self.common_dir, new_repo="ref")
            self.fig_handler.plot_rdm(orthographic_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Orthographic", dir_override=dir_override)
            self.fig_handler.plot_rdm(phonological_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Phonological", dir_override=dir_override)
            self.fig_handler.plot_rdm(semantic_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Semantic", dir_override=dir_override)
            self.fig_handler.plot_rdm(axis_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str="Axis", dir_override=dir_override)
            for i, visual_df in enumerate(visual_dfs):
                self.fig_handler.plot_rdm(visual_df.to_numpy(dtype=float), items=self.words_es, rdm_type_str=f"Visual_{i}", dir_override=dir_override)
            return orthographic_df, phonological_df, semantic_df, axis_df, visual_dfs
        except FileNotFoundError:
            print("Reference RDM files not found.")
            input()
            pass

        orthographic_rdm = self._build_rdm_from_strings(self.words_es)
        phonological_rdm = self._build_phonological_rdm(self.words_es)
        semantic_rdm = self._build_semantic_rdm(self.words_es)
        axis_rdm = self._build_axis_rdm(self.axis_category)

        common_dir = build_common_cfg_dir(self.common_dir, new_repo="ref")
        image_paths = [f"{common_dir}/{word}.png" for word in self.words_en]
        visual_rdms = self._build_visual_rdm(image_paths)

        dir_override = build_common_cfg_dir(self.common_dir, new_repo="ref")
        visual_dfs = []
        for i, vis_rdm in enumerate(visual_rdms):
            visual_df = pd.DataFrame(vis_rdm, index=self.words_es, columns=self.words_es)
            visual_df.to_csv(build_common_cfg_file(self.common_dir, f"visual_{i}", ".csv", new_repo="ref"))
            visual_dfs.append(visual_df)
            self.fig_handler.plot_rdm(vis_rdm, items=self.words_es, rdm_type_str=f"Visual_{i}", dir_override=dir_override)

        orthographic_df = pd.DataFrame(orthographic_rdm, index=self.words_es, columns=self.words_es)
        phonological_df = pd.DataFrame(phonological_rdm, index=self.words_es, columns=self.words_es)
        semantic_df = pd.DataFrame(semantic_rdm, index=self.words_es, columns=self.words_es)
        axis_df = pd.DataFrame(axis_rdm, index=self.words_es, columns=self.words_es)
        
        orthographic_df.to_csv(build_common_cfg_file(self.common_dir, "orthographic", ".csv", new_repo="ref"))
        phonological_df.to_csv(build_common_cfg_file(self.common_dir, "phonological", ".csv", new_repo="ref"))
        semantic_df.to_csv(build_common_cfg_file(self.common_dir, "semantic", ".csv", new_repo="ref"))
        axis_df.to_csv(build_common_cfg_file(self.common_dir, "axis", ".csv", new_repo="ref"))
                
        self.fig_handler.plot_rdm(orthographic_rdm, items=self.words_es, rdm_type_str="Orthographic", dir_override=dir_override)
        self.fig_handler.plot_rdm(phonological_rdm, items=self.words_es, rdm_type_str="Phonological", dir_override=dir_override)
        self.fig_handler.plot_rdm(semantic_rdm, items=self.words_es, rdm_type_str="Semantic", dir_override=dir_override)
        self.fig_handler.plot_rdm(axis_rdm, items=self.words_es, rdm_type_str="Axis", dir_override=dir_override)
        

        return orthographic_df, phonological_df, semantic_df, axis_df, visual_dfs

    def get_res_fig_dir_override(self):
        return build_common_cfg_dir(self.common_dir, new_repo="fig")


    def build_decoding_rdm(self, pair_dict : dict):
        # pair_dict[condition] => (time, score, subject, condition)
        has_freq = "freq" in pair_dict["PUD"].columns

        # A bit dirty...
        subjects = np.sort(pair_dict["PUD"]["subject"].unique())
        n_times = len(np.sort(pair_dict["PUD"]["time"].unique()))
        n_subs = len(subjects)

        if has_freq:
            # You can also explicitly use self.config.tfr_freq_bands here if preferred
            freqs = np.sort(pair_dict["PUD"]["freq"].unique())
            n_freqs = len(freqs) # Should be 3 based on your tfr_freq_bands
            
            vect_inner_subj = np.zeros((n_subs, n_freqs, len(self.covert_conditions), n_times))
            vect_pron_subj = np.zeros((n_subs, n_freqs, len(self.overt_conditions), n_times))
        else:
            vect_inner_subj = np.zeros((n_subs, len(self.covert_conditions), n_times))
            vect_pron_subj = np.zeros((n_subs, len(self.overt_conditions), n_times))
        
        for i, pair in enumerate(self.covert_conditions):
            for s_idx, subj in enumerate(subjects):
                if has_freq:
                    for f_idx, freq in enumerate(freqs):
                        mask = (pair_dict[pair]["subject"] == subj) & (pair_dict[pair]["freq"] == freq)
                        subj_data = pair_dict[pair][mask]
                        vect_inner_subj[s_idx, f_idx, i, :] = subj_data.sort_values("time")["score"].values
                else:
                    subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
                    vect_inner_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values
            
        for i, pair in enumerate(self.overt_conditions):
            for s_idx, subj in enumerate(subjects):
                if has_freq:
                    for f_idx, freq in enumerate(freqs):
                        mask = (pair_dict[pair]["subject"] == subj) & (pair_dict[pair]["freq"] == freq)
                        subj_data = pair_dict[pair][mask]
                        vect_pron_subj[s_idx, f_idx, i, :] = subj_data.sort_values("time")["score"].values
                else:
                    subj_data = pair_dict[pair][pair_dict[pair]["subject"] == subj]
                    vect_pron_subj[s_idx, i, :] = subj_data.sort_values("time")["score"].values

        n_words = len(self.words_es)
        
        if has_freq:
            inner_rdms = np.zeros((n_subs, n_freqs, n_words, n_words, n_times))
            pron_rdms = np.zeros((n_subs, n_freqs, n_words, n_words, n_times))
        else:
            inner_rdms = np.zeros((n_subs, n_words, n_words, n_times))
            pron_rdms = np.zeros((n_subs, n_words, n_words, n_times))
        
        # Dirty again...
        # ["UD", "UL", "UR","DL", "DR", "LR"]
        row_idx, col_idx = [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]

        if has_freq:
            inner_rdms[:, :, row_idx, col_idx, :] = vect_inner_subj 
            inner_rdms[:, :, col_idx, row_idx, :] = vect_inner_subj 
            pron_rdms[:, :, row_idx, col_idx, :] = vect_pron_subj
            pron_rdms[:, :, col_idx, row_idx, :] = vect_pron_subj
        else:
            inner_rdms[:, row_idx, col_idx, :] = vect_inner_subj 
            inner_rdms[:, col_idx, row_idx, :] = vect_inner_subj 
            pron_rdms[:, row_idx, col_idx, :] = vect_pron_subj
            pron_rdms[:, col_idx, row_idx, :] = vect_pron_subj

        return inner_rdms, pron_rdms


    def compute_rsa_timecourse(self, decoding_rdm_3d, model_rdm_2d, metric='spearman'):
        # decoding_rdm_3d.shape = (n_classes, n_classes, n_times)
        # model_rdm_2d.shape = (n_classes, n_classes) or (n_classes, n_classes, n_times)
        n_times = decoding_rdm_3d.shape[-1]

        rsa_scores = np.zeros(n_times)
        for t in tqdm(range(n_times), leave=False):
            data_t = decoding_rdm_3d[:, :, t]
            model_data_t = model_rdm_2d[:, :, t] if model_rdm_2d.ndim == 3 else model_rdm_2d
            
            # Back to vectors
            model_condensed = squareform(model_data_t, checks=False)
            data_condensed = squareform(data_t, checks=False)

            rsa_scores[t] = rsa(data_condensed, model_condensed, metric=metric)

        return rsa_scores

    def compute_epochs_rdms(self, epochs, subject, condition, dist_metric="sqeuclidean"):

        with mne.use_log_level("WARNING"):
            eeg_rdm_gen = rdm_epochs(
                epochs=epochs,
                labels=epochs.events[:, 2],
                n_folds=5,
                dist_metric=dist_metric,
                # not using noise covariance with dist_metric="sqeuclidean", as it seems to make the results worse...
                # noise_cov=noise_cov,
                spatial_radius=None,
                temporal_radius=0.001
                )
        times = epochs.times
        neural_rdms_list = list(tqdm(eeg_rdm_gen, total=len(times)))
        condensed_rdms = np.array(neural_rdms_list).T
        n_classes = len(np.unique(epochs.events[:, 2]))
        n_times = len(times)
        full_rdm_3d = np.zeros((n_classes, n_classes, n_times))
        row_idx, col_idx = [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]
        full_rdm_3d[row_idx, col_idx, :] = condensed_rdms # Upper triangle
        full_rdm_3d[col_idx, row_idx, :] = condensed_rdms # Lower triangle

        # MNE style
        # self.fig_handler.plot_rdm_movie(neural_rdms_list, times, subject=subject, condition=condition, dir_override=self.get_res_fig_dir_override())
        # Personalized style
        # self.fig_handler.plot_rdm_over_time(full_rdm_3d, times, subject=subject, bin_avg=False, title=f"{condition} RDM SELF", dir_override=self.get_res_fig_dir_override())

        return full_rdm_3d
