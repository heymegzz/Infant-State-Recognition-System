# Session Log

- [x] P0 / Week 1: Repo init, dataset audit
  - 512 files, 8 classes confirmed
  - Hungry: 74.6% of dataset
  - Found sample-rate confound:
    - hungry = 100% at 8 kHz
    - cold_hot, lonely, scared = 100% at 44.1 kHz
    - burping, discomfort, tired = mixed
  - Decision:
    - Standardize every audio file to 8 kHz during loading.
  - Dataset limitation documented for future report.

- [ ] Week 2:
  - MFCC extraction
  - Spectral centroid
  - Zero Crossing Rate