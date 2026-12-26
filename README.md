# NeuroScan

3D brain tumour (glioma) segmentation from four MRI sequences, with error
analysis and uncertainty maps. PyTorch, BraTS 2023 pre-treatment data.

**Research and learning project. Not a medical device and not for diagnosis.**

![Demo: scan, prediction, ground truth and uncertainty](docs/images/demo.png)

![3D view of the predicted tumour](docs/images/view3d.png)

*MRI images: BraTS 2023 (syn51156910), CC BY-NC 4.0, shown with model overlays.*

![Modality reliance chart](docs/images/modality_reliance.png)

## What it does
- 3D U-Net (base 16, instance norm, ~5.6M parameters), 96^3 patches,
  sliding-window inference
- Regions scored: whole tumour (WT), tumour core (TC), enhancing tumour (ET)
- Streamlit demo: slice viewer, uncertainty map, 3D view, NIfTI upload

## Test set results
170 held-out patients. The three dropout models (dropout off) were chosen
before testing and evaluated once.

| Seed | WT | TC | ET | Mean |
|---|---|---|---|---|
| 42 | 0.903 | 0.879 | 0.850 | 0.877 |
| 43 | 0.900 | 0.884 | 0.852 | 0.879 |
| 44 | 0.902 | 0.867 | 0.838 | 0.869 |
| **Average** | **0.902** | **0.877** | **0.847** | **0.875** |

Test scores are higher than validation, possibly because the 30 validation
patients are harder; this was not checked. Both come from the same BraTS
collection, so this is not an external validation.

## Results (validation: 30 patients; 120 training patients)
Mean Dice over WT, TC, ET. "Best" is the checkpoint chosen on these same
30 patients, so it is slightly optimistic.

| Model | Seeds | Best | Step 10,000 |
|---|---|---|---|
| 2D U-Net baseline (15 epochs) | 1 | 0.817 | - |
| 3D, Dice + cross-entropy | 3 | 0.826 | 0.823 |
| 3D, cross-entropy only | 3 | 0.832 | 0.825 |
| 3D, Dice only | 3 | 0.825 | 0.820 |
| 3D, Dice + CE, dropout 0.2 | 3 | 0.833 | 0.833 |

### Things that did not help
- **Loss choice:** no clear winner.
- **Random flips** (1 seed): 0.818, no measurable gain.
- **MC Dropout** (10 passes): error AUROC 0.806, the same as one normal pass.

### Which scans the model relies on
One sequence blanked at test time, no retraining (3-seed average).

| Blanked | WT | TC | ET |
|---|---|---|---|
| none | 0.879 | 0.831 | 0.766 |
| T1 | 0.777 | 0.634 | 0.563 |
| T1 contrast | 0.847 | 0.272 | 0.049 |
| T2 | 0.859 | 0.797 | 0.749 |
| FLAIR | 0.285 | 0.212 | 0.115 |

This shows reliance, not what a model trained without a scan could reach.

### Uncertainty
Softmax entropy from a single pass (one seed): error AUROC 0.806;
patient-level uncertainty vs Dice, rank correlation -0.82.
It fails on some cases: one patient is confidently wrong (AUROC 0.29).

### Failure cases seen
Bright white matter predicted as edema, a large cystic core mostly missed,
core and edema confused, and false enhancing tumour.

## Limitations
- Trained on 120 of 793 available training patients
- Small validation set; single-run differences under ~0.03 mean little
- Glioma, pre-treatment, BraTS-preprocessed scans only (co-registered,
  skull-stripped, 1 mm). Not tested on healthy brains or other conditions
- Not reviewed by a radiologist

## Planned for v2
Not built yet. The main question: can segmentation still work when an MRI
sequence is missing?

- Train with random sequences blanked, and compare with the v1 reliance table
- Train on all 793 training patients instead of 120
- Compare against nnU-Net as a standard strong baseline
- Later: raw DICOM input and testing on data from another source

The v1 test scores are now known, so v2 choices will be made on validation
only, and any reuse of the v1 test patients will be stated.

## Project structure

    NeuroScan/
    ├── app/            Streamlit demo
    ├── configs/        training settings, one YAML per experiment
    ├── data/splits/    patient-level train, val and test lists (no scans)
    ├── docs/           data citations and README images
    ├── experiments/    logs, configs and notes for the runs
    ├── reports/        results tables
    ├── scripts/        data prep, training, analysis and evaluation
    ├── src/
    │   ├── data/         loading, preprocessing, splits, patches
    │   ├── models/       2D and 3D U-Net
    │   ├── training/     losses and training loops
    │   ├── evaluation/   Dice metrics, sliding-window inference
    │   └── inference/    preparing uploaded scans
    └── tests/          pytest unit tests

## Run it
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # get the data from Synapse (syn51156910) under its terms, into data/raw/
    python scripts/make_dev_subset.py
    python scripts/preprocess_dev.py
    python scripts/train_3d.py --config configs/training3d_dropout.yaml \
        --name dropout_seed42 --cache --amp      # --amp needs a CUDA GPU
    streamlit run app/streamlit_app.py

Model weights are not in the repository. All results: `reports/results.csv`.

## Data and licence
BraTS 2023 data is CC BY-NC 4.0 (non-commercial, with attribution), and models
trained on it are treated the same way. Data used in this publication were
obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project
through Synapse ID (syn51156910). Citations: `docs/data_citations.md`.
