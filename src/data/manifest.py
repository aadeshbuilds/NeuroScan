import re
import zipfile
import pandas as pd

KINDS = {"seg", "t1n", "t1c", "t2w", "t2f"}
_FILE = re.compile(r"/(BraTS-GLI-(\d{5})-(\d{3}))-(seg|t1n|t1c|t2w|t2f)\.nii\.gz$")


def build_manifest(zip_path):
    """One row per case: case_id, patient_id (5 digits), scan (3 digits).
    Reads only the zip's file list. Raises if any case is missing a file."""
    found = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = _FILE.search(name)
            if m:
                case_id, patient_id, scan, kind = m.groups()
                d = found.setdefault(case_id, {"patient_id": patient_id, "scan": scan, "kinds": set()})
                d["kinds"].add(kind)
    rows = []
    for case_id, d in sorted(found.items()):
        missing = KINDS - d["kinds"]
        if missing:
            raise ValueError(f"{case_id} is missing files: {sorted(missing)}")
        rows.append({"case_id": case_id, "patient_id": d["patient_id"], "scan": d["scan"]})
    return pd.DataFrame(rows)
