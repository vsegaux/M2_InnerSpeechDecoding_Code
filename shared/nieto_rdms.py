# pip install numpy pandas matplotlib seaborn epitran sentence-transformers scikit-learn rapidfuzz

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rapidfuzz.distance import Levenshtein
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import epitran

# data (up, down, right, left)
words = ["arriba", "abajo", "derecha", "izquierda"]
# "up", "down", "right", "left"

# ["UD", "UL", "UR", "DL", "DR", "LR"]

# helper functions
def normalized_levenshtein(a: str, b: str, method: str = "distance") -> float:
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

# check https://rapidfuzz.github.io/Levenshtein/levenshtein.html
# could also use this
# dissimilarity = Levenshtein.distance(items[ii-1], items[jj-1])
# normalised ratio is defined as distance / (len1 + len2)
# dissimilarity = 1 - Levenshtein.ratio(items[ii-1], items[jj-1])

def build_rdm_from_strings(items, method="distance"):
    """
    Build an NxN RDM from a list of strings using normalized Levenshtein distance.
    """

    n = len(items)
    rdm = np.zeros((n, n), dtype=float)
    
    for i in range(n):

        for j in range(n):

            rdm[i, j] = normalized_levenshtein(items[i], items[j], method=method)

    return rdm


def plot_rdm(rdm, labels, title):

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        rdm,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        cmap="viridis",
        square=True,
        cbar_kws={"label": "Dissimilarity"},
        vmin=0,
        vmax=np.max(rdm) if np.max(rdm) > 0 else 1
        )
    
    plt.title(title)
    plt.tight_layout()
    # plt.show()
    plt.savefig(f"{title.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')


method="distance"
# ----------------------------
# 1) Orthographic RDM
# ----------------------------
orthographic_rdm = build_rdm_from_strings(words, method=method)

# ----------------------------
# 2) Phonological RDM
# ----------------------------
# Epitran language code for Spanish in Latin script
epi = epitran.Epitran("spa-Latn")

# Convert each word to IPA / phonological string
phon_strings = [epi.transliterate(w) for w in words]

phonological_rdm = build_rdm_from_strings(phon_strings, method=method)

# ----------------------------
# 3) Semantic RDM
# ----------------------------
# A multilingual embedding model is preferable for Spanish words.
# You can change the model if needed.
# model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# model = SentenceTransformer(model_name)
model_path = "shared/paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_path)

embeddings = model.encode(words, convert_to_numpy=True)
sim = cosine_similarity(embeddings)
semantic_rdm = 1.0 - sim

# Numerical cleanup
np.fill_diagonal(semantic_rdm, 0.0)

# ----------------------------
# 4) Left-right vs up-down axis RDM
# ----------------------------
# We encode category membership:
# arriba / abajo -> "vertical"
# derecha / izquierda -> "horizontal"
axis_category = {
    "arriba": "vertical",
    "abajo": "vertical",
    "derecha": "horizontal",
    "izquierda": "horizontal"
    }

n = len(words)
axis_rdm = np.zeros((n, n), dtype=float)

for i, wi in enumerate(words):

    for j, wj in enumerate(words):

        # 0 if same axis, 1 if different axis
        axis_rdm[i, j] = 0.0 if axis_category[wi] == axis_category[wj] else 1.0


# ----------------------------
# Wrap as DataFrames
# ----------------------------
orthographic_df = pd.DataFrame(orthographic_rdm, index=words, columns=words)
phonological_df = pd.DataFrame(phonological_rdm, index=words, columns=words)
semantic_df = pd.DataFrame(semantic_rdm, index=words, columns=words)
axis_df = pd.DataFrame(axis_rdm, index=words, columns=words)

print("Orthographic RDM")
print(orthographic_df.round(3), "\n")

print("Phonological strings")

for w, p in zip(words, phon_strings):

    print(f"{w:>10s} -> {p}")

print()

print("Phonological RDM")
print(phonological_df.round(3), "\n")

print("Semantic RDM")
print(semantic_df.round(3), "\n")

print("Axis RDM (left-right vs up-down)")
print(axis_df.round(3), "\n")


# visualise the RDMs
plot_rdm(orthographic_rdm, words, f"Orthographic RDM ({method})")
plot_rdm(phonological_rdm, phon_strings, f"Phonological RDM ({method})")
plot_rdm(semantic_rdm, words, "Semantic RDM")
plot_rdm(axis_rdm, words, "Axis RDM left-right vs up-down")

# saving vectors to disk in the proper order:
# ["UD", "UL", "UR", "DL", "DR", "LR"]

print(f"Up vs Down Orthographic RDM: {orthographic_rdm[0, 1]}")
print(f"Up vs Left Orthographic RDM: {orthographic_rdm[0, 3]}")
print(f"Up vs Right Orthographic RDM: {orthographic_rdm[0, 2]}")
print(f"Down vs Left Orthographic RDM: {orthographic_rdm[1, 3]}")
print(f"Down vs Right Orthographic RDM: {orthographic_rdm[1, 2]}")
print(f"Left vs Right Orthographic RDM: {orthographic_rdm[2, 3]}")

np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UD_ortho_rdm.npy", orthographic_rdm[0, 1])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UL_ortho_rdm.npy", orthographic_rdm[0, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UR_ortho_rdm.npy", orthographic_rdm[0, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DL_ortho_rdm.npy", orthographic_rdm[1, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DR_ortho_rdm.npy", orthographic_rdm[1, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/LR_ortho_rdm.npy", orthographic_rdm[2, 3])

np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UD_phono_rdm.npy", phonological_rdm[0, 1])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UL_phono_rdm.npy", phonological_rdm[0, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UR_phono_rdm.npy", phonological_rdm[0, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DL_phono_rdm.npy", phonological_rdm[1, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DR_phono_rdm.npy", phonological_rdm[1, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/LR_phono_rdm.npy", phonological_rdm[2, 3])

np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UD_seman_rdm.npy", semantic_rdm[0, 1])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UL_seman_rdm.npy", semantic_rdm[0, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UR_seman_rdm.npy", semantic_rdm[0, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DL_seman_rdm.npy", semantic_rdm[1, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DR_seman_rdm.npy", semantic_rdm[1, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/LR_seman_rdm.npy", semantic_rdm[2, 3])

np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UD_axis_rdm.npy", axis_rdm[0, 1])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UL_axis_rdm.npy", axis_rdm[0, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/UR_axis_rdm.npy", axis_rdm[0, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DL_axis_rdm.npy", axis_rdm[1, 3])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/DR_axis_rdm.npy", axis_rdm[1, 2])
np.save(f"./results/A_PAIRWISE/LC1HC40NOTCHDS4ICANEMG/RDMs/LR_axis_rdm.npy", axis_rdm[2, 3])
