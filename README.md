# Recyclable Waste Classification (CS441 FA26 final project)

Classifies a phone photo of a household item into the recycling stream it belongs to:
glass, metal, paper (incl. cardboard), or plastic.

## Data
- **Training**: [TrashNet](https://github.com/garythung/trashnet) `dataset-resized` (2,390 images after
  merging cardboard into paper and dropping the mixed `trash` class).
- **Evaluation**: our own phone photos of household items, varied objects, backgrounds and lighting,
  in `test_photos/<class>/` (one level above this folder).

## Run
```bash
pip install -r requirements.txt
python features.py --trashnet path/to/dataset-resized --out feats/trashnet.npz
python features.py --photos   ../test_photos          --out feats/myphotos.npz
python evaluate.py --train feats/trashnet.npz --test feats/myphotos.npz --out results
python predict.py feats/trashnet.npz some_photo.jpg      # demo
```

## Models compared
| features | classifier |
|---|---|
| raw 32x32 RGB pixels | KNN (baseline) |
| raw 32x32 RGB pixels | PCA + RBF SVM |
| ImageNet ResNet50 (frozen) | KNN (cosine) |
| ImageNet ResNet50 (frozen) | RBF SVM |
| ImageNet ResNet50 (frozen) | logistic regression |
| ImageNet MobileNetV2 (frozen) | RBF SVM |

Hyperparameters by 5-fold CV on 80% of TrashNet. Reported: accuracy with 95% bootstrap CI,
confusion matrices, per-class recall, pairwise exact McNemar tests with Holm correction.

## Results (our 96 phone photos: 8 objects x 3 shots per class)
| model | TrashNet test (n=478) | our photos (n=96) | 95% CI, item-level bootstrap |
|---|---|---|---|
| Raw pixels + KNN (baseline) | 51.7% | 29.2% | 20.8-37.5% |
| Raw pixels + PCA + SVM | 63.0% | 28.1% | 18.8-38.5% |
| ResNet50 + KNN | 91.0% | 71.9% | 59.4-83.3% |
| ResNet50 + SVM (chosen by CV) | 93.5% | 69.8% | 58.3-80.2% |
| MobileNetV2 + SVM | 91.4% | 75.0% | 62.5-86.5% |
| ResNet50 + LogReg | 92.5% | 79.2% | 68.8-89.6% |

Every pretrained-feature model beats both raw-pixel models (McNemar, Holm-adjusted p < 1e-7).
Differences among the pretrained-feature models are not significant. Full numbers:
`results/results.json`; failure cases: `results/mistakes_*.csv`.
