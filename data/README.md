# Data

Raw data is NOT committed to git (see .gitignore). Download it yourself:

## Source
- BraTS 2024 Challenge, BraTS-GLI (adult glioma) on Synapse
- Folder: syn59059776
- File: BraTS2024-BraTS-GLI-TrainingData.zip (syn60086071, version 2)
- Requires a free Synapse account and approved data access

## Version check
- Version 2 (labels corrected 17 June 2024)
- Expected md5: 1d910b17d6cd32e38aa6296b8dfb7c77
- Verify with: md5 data/raw/BraTS2024-BraTS-GLI-TrainingData.zip

## How to download
1. Create a Synapse personal access token (View + Download scopes)
2. export SYNAPSE_AUTH_TOKEN=<your token>
3. python scripts/download_brats.py

## Notes
- This release contains the BraTS 2021 glioma cases plus others; case counts to be confirmed from the files on disk.
- Label conventions to be confirmed from the files (do not assume).
