import zipfile
import pandas as pd
import pytest
from src.data.manifest import build_manifest
from src.data.splits import make_patient_splits

FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
KINDS = ["seg", "t1n", "t1c", "t2w", "t2f"]


def fake_manifest(n_patients=100, two_scan_every=5):
    rows = []
    for i in range(n_patients):
        pid = f"{i:05d}"
        rows.append({"case_id": f"BraTS-GLI-{pid}-000", "patient_id": pid, "scan": "000"})
        if i % two_scan_every == 0:
            rows.append({"case_id": f"BraTS-GLI-{pid}-001", "patient_id": pid, "scan": "001"})
    return pd.DataFrame(rows)


def test_no_patient_in_two_splits():
    out = make_patient_splits(fake_manifest(), 42, FRAC)
    assert (out.groupby("patient_id")["split"].nunique() == 1).all()


def test_every_case_assigned_and_none_lost():
    m = fake_manifest()
    out = make_patient_splits(m, 42, FRAC)
    assert len(out) == len(m)
    assert set(out["split"]) == {"train", "val", "test"}
    assert out["split"].notna().all()


def test_patient_counts_follow_fractions():
    out = make_patient_splits(fake_manifest(100), 42, FRAC)
    per = out.drop_duplicates("patient_id")["split"].value_counts()
    assert (per["train"], per["val"], per["test"]) == (70, 15, 15)


def test_same_seed_same_split_different_seed_differs():
    m = fake_manifest()
    a = make_patient_splits(m, 42, FRAC)["split"].tolist()
    b = make_patient_splits(m, 42, FRAC)["split"].tolist()
    c = make_patient_splits(m, 7, FRAC)["split"].tolist()
    assert a == b
    assert a != c


def _make_zip(path, cases, drop=None):
    with zipfile.ZipFile(path, "w") as z:
        for cid in cases:
            for kind in KINDS:
                if drop == (cid, kind):
                    continue
                z.writestr(f"ROOT/{cid}/{cid}-{kind}.nii.gz", b"x")


def test_manifest_parses_cases_and_patients(tmp_path):
    p = tmp_path / "t.zip"
    _make_zip(p, ["BraTS-GLI-00008-000", "BraTS-GLI-00008-001", "BraTS-GLI-00009-000"])
    m = build_manifest(p)
    assert list(m["case_id"]) == ["BraTS-GLI-00008-000", "BraTS-GLI-00008-001", "BraTS-GLI-00009-000"]
    assert list(m["patient_id"]) == ["00008", "00008", "00009"]


def test_manifest_fails_on_missing_file(tmp_path):
    p = tmp_path / "t.zip"
    _make_zip(p, ["BraTS-GLI-00008-000"], drop=("BraTS-GLI-00008-000", "t2f"))
    with pytest.raises(ValueError):
        build_manifest(p)
