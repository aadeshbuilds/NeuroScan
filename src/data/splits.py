import numpy as np


def make_patient_splits(manifest, seed, fractions):
    """Add a 'split' column. Whole patients are assigned, never single cases."""
    assert abs(sum(fractions.values()) - 1.0) < 1e-9, "fractions must sum to 1"
    patients = np.array(sorted(manifest["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = round(fractions["train"] * n)
    n_val = round(fractions["val"] * n)
    split_of = {}
    for p in patients[:n_train]:
        split_of[p] = "train"
    for p in patients[n_train:n_train + n_val]:
        split_of[p] = "val"
    for p in patients[n_train + n_val:]:
        split_of[p] = "test"
    out = manifest.copy()
    out["split"] = out["patient_id"].map(split_of)
    return out
