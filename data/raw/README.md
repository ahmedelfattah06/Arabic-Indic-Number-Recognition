# Raw data (not tracked by Git)

Place the MADBase CSV archive here:

```text
data/raw/dataset/
├── MADBase_CSV.zip
└── extracted/
    ├── csvTrainImages 60k x 784.csv
    ├── csvTrainLabel 60k x 1.csv
    ├── csvTestImages.csv
    └── csvTestLabel 10k x 1.csv
```

Download command and provenance are documented in `data/README.md`.

`collected_samples/` contains volunteer handwriting, one digit per image, in
class folders `0/` … `9/`. See the collection protocol in `data/README.md`.
These images are personal data: obtain consent before sharing or committing them.
