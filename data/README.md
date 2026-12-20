# Data

Raw data is NOT committed to git (see .gitignore). Download it yourself and put it in data/raw/.

## Primary dataset (v1): BraTS 2023 adult glioma, pre-treatment
- Source: BraTS 2023 Challenge on Synapse, Data/BraTS-GLI (synapse.org/brats2023; project syn51156910, folder syn51514105). Needs a free Synapse account and data access.
- File: ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip (syn51514132, 13.17 GB)
- md5 of our copy: 1abc1e06776230cc440977e4472dd5e1 (Synapse reports the same md5 for syn51514132)
- Verified from the zip listing: 1251 cases, each with 5 files (seg, t1n, t1c, t2w, t2f); 1133 unique 5-digit patient IDs (suffix 000 x1133, suffix 001 x118)
- Modality names: t1n = T1, t1c = T1ce, t2w = T2, t2f = FLAIR. Channel order used in this project: [t1n, t1c, t2w, t2f]. Always look files up by suffix, never by position.
- SPLITS MUST BE GROUPED BY THE 5-DIGIT PATIENT ID, not by case folder (118 patients have a second case).
- Label values: to be confirmed from the seg files (do not assume).

## Secondary dataset (possible v2 transfer test): BraTS 2024 adult glioma, post-treatment
- Source: BraTS 2024 Challenge on Synapse, BraTS-GLI folder syn59059776
- File: BraTS2024-BraTS-GLI-TrainingData.zip (syn60086071, version 2, labels corrected 17 June 2024)
- md5 (matches the Synapse changelog for v2): 1d910b17d6cd32e38aa6296b8dfb7c77
- Verified from the zip listing: 1350 cases from 613 unique patient IDs, up to 10 timepoints per patient (suffix 100-109)
- This is post-surgery data. It is NOT the pre-operative BraTS 2021/2023 data and it has an extra resection cavity label. Not used in v1.
- Downloaded with scripts/download_brats.py (needs a Synapse token with View + Download scopes).
