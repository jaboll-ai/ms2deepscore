
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

from hyperp import *
from sampling import prepare_candidate_data, select_nlets
from ms2deepscore.fingerprint_similarity_computations import (
    compute_fingerprint_similarity_matrix,
)
from ms2deepscore.wrapper_functions.training_wrapper_functions import (
    load_spectra_in_ionmode,
)


CACHE_FOLDER = Path("./runs/new_sample_cache")
STRATEGY = "similarity_chain"
OUTPUT = Path(f"./runs/{STRATEGY}_histogram.csv")


def get_nlet_indices(selection, n):
    # Support a raw array or the cached SelectedNletSchedule.
    if isinstance(selection, np.ndarray):
        return selection

    for name in ("nlet_indices", "selected_nlets", "indices"):
        value = getattr(selection, name, None)
        if value is not None:
            array = np.asarray(value)
            if array.ndim == 2 and array.shape[1] == n:
                return array

    raise AttributeError(
        "Could not find N-let indices in SelectedNletSchedule. "
        f"Available attributes: {vars(selection).keys()}"
    )


training_spectra = load_spectra_in_ionmode(
    settings.training_spectra_file_name,
    settings.ionisation_mode,
)

(
    candidate_matrix,
    _,
    inchikeys14_unique,
    fingerprints,
    candidate_manifest,
) = prepare_candidate_data(
    training_spectra, settings, CACHE_FOLDER
)

selection = select_nlets(
    available_pairs_per_bin_matrix=candidate_matrix,
    inchikeys14_unique=inchikeys14_unique,
    candidate_manifest=candidate_manifest,
    settings=settings,
    n=N,
    strategy=STRATEGY,
    pair_data_folder=CACHE_FOLDER,
    fingerprints=fingerprints,
)

nlets = get_nlet_indices(selection, N)
print(f"Analyzing {len(nlets):,} cached N-lets")

edges = np.linspace(0.0, 1.0, 11)

anchor_counts = np.zeros(10, dtype=np.int64)
indirect_counts = np.zeros(10, dtype=np.int64)

for indices in tqdm(nlets, desc="Calculating histograms"):
    indices = np.asarray(indices, dtype=np.int64)

    if isinstance(fingerprints, np.ndarray):
        selected_fingerprints = fingerprints[indices]
    else:
        selected_fingerprints = [fingerprints[i] for i in indices]

    matrix = np.asarray(
        compute_fingerprint_similarity_matrix(
            selected_fingerprints,
            selected_fingerprints,
            fingerprint_type=settings.fingerprint_type,
        )
    )

    # Anchor-to-partner: 7 relationships for N=8.
    anchor = matrix[0, 1:]

    # Indirect: 21 relationships for N=8.
    i, j = np.triu_indices(N - 1, k=1)
    indirect = matrix[1:, 1:][i, j]

    anchor_counts += np.histogram(anchor, bins=edges)[0]
    indirect_counts += np.histogram(indirect, bins=edges)[0]

all_counts = anchor_counts + indirect_counts

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "bin_start",
        "bin_end",
        "anchor_count",
        "indirect_count",
        "all_count",
        "anchor_percent",
        "indirect_percent",
        "all_percent",
    ])

    for k in range(10):
        writer.writerow([
            edges[k],
            edges[k + 1],
            anchor_counts[k],
            indirect_counts[k],
            all_counts[k],
            100 * anchor_counts[k] / anchor_counts.sum(),
            100 * indirect_counts[k] / indirect_counts.sum(),
            100 * all_counts[k] / all_counts.sum(),
        ])

print(f"Saved histogram to {OUTPUT}")
