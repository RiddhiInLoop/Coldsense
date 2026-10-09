# Real External Datasets Directory (`data/real/`)

This directory contains real external dataset metadata inspected during the project audit.

## Included Datasets

### 1. `saeraj_banana_metadata.csv`
- **Origin**: Kaggle dataset `saeraj/banana-image-dataset`
- **Specimens**: 12 banana specimens across 8 days (96 records)
- **Verified Findings**:
  - `days_remaining` is a linear countdown (`8 - day_number`) representing photoshoot duration.
  - Contains **zero** cold storage environmental parameters (temperature, humidity, atmospheric control).
  - Suitable for visual ripeness stage feature extraction, but **not** a biological remaining shelf life label.
- **Usage**: Used to train the Tier 1 MobileNetV3 visual perception model (`models/vision_backbone_mobilenetv3.pth`).

### Ground Truth Policy:
Under no circumstances are the records in this folder to be misrepresented as biological cold chain shelf life data. Real cold storage facility observation data will be deposited here once ongoing chamber collection trials are completed.
