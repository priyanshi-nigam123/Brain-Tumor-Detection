# 🧠 Brain Tumor Detection from MRI Scans

Deep learning model that classifies brain MRI images into **four categories**: glioma, meningioma, pituitary tumor, or no tumor. Built with transfer learning on **EfficientNetB0**, it reaches **93.1% accuracy** on a held-out test set of 1,324 scans, up from an 82% VGG16 baseline.

**Live demo:** https://brain-tumor-detection-m8t9h2df3pfc6ms7mxmjde.streamlit.app/

<img width="1908" height="861" alt="image" src="https://github.com/user-attachments/assets/bcb65227-e052-4038-9785-3f6a204da89f" />


> ⚠️ **Disclaimer:** This is an educational project. It is not a medical device and must not be used for diagnosis.

## At a glance

| | |
|---|---|
| **Task** | 4-class MRI image classification |
| **Classes** | glioma · meningioma · pituitary · no tumor |
| **Model** | EfficientNetB0 (ImageNet pretrained) with a custom classification head |
| **Input** | 224 × 224 RGB image |
| **Test accuracy** | **93.13%** |
| **Macro F1 / Weighted F1** | 0.926 / 0.930 |
| **Framework** | TensorFlow / Keras |

## From 82% to 93%: what changed

My first version used VGG16 and stopped at 82% accuracy. These changes made the difference:

| | Version 1 | Version 2 |
|---|---|---|
| Model | VGG16 | **EfficientNetB0** |
| Image size | 128 × 128 | **224 × 224** |
| Epochs | 10 | **up to 40** with early stopping |
| Regularization | basic | **BatchNormalization + Dropout** in the head |
| Augmentation | minimal | **rotation, shifts, flips, zoom, shear, brightness** |
| Class imbalance | ignored | **class weights** |
| Learning rate | fixed | **ReduceLROnPlateau** scheduling |
| Test accuracy | 82% | **93.1%** |

## Dataset

- **Classes:** glioma, meningioma, no tumor, pituitary
- **Training folder:** 5,741 images, split 80/20 into **4,593 train** and **1,148 validation**
- **Test set:** **1,324 images**, kept completely separate
- **Source:** TODO (add the dataset link, e.g. its Kaggle page)

The classes are mildly imbalanced, so balanced class weights were used during training (about 0.89 to 1.09 per class).

## Model architecture

```
EfficientNetB0 (ImageNet weights, last 30 layers fine-tuned, BatchNorm layers kept frozen)
        ↓
GlobalAveragePooling2D
        ↓
Dense(512) → BatchNorm → Dropout(0.5)
Dense(256) → BatchNorm → Dropout(0.4)
Dense(128) → BatchNorm → Dropout(0.3)
        ↓
Dense(4, softmax)
```

**Training setup**

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 1e-4 |
| Loss | Sparse categorical cross-entropy |
| Batch size | 32 |
| Callbacks | EarlyStopping (patience 5), ReduceLROnPlateau (factor 0.5, patience 3), ModelCheckpoint (best validation loss) |

## Results

Evaluated on the 1,324 test images the model never saw during training.

| Metric | Score |
|---|---|
| Accuracy | **93.13%** |
| F1-score (weighted) | 0.9302 |
| F1-score (macro) | 0.9263 |

### Per-class performance

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| glioma | 0.874 | 0.950 | 0.911 | 300 |
| meningioma | 0.939 | 0.801 | 0.864 | 306 |
| no tumor | 0.980 | 0.970 | 0.975 | 405 |
| pituitary | 0.923 | 0.990 | 0.955 | 313 |

**What this shows:** the model is very reliable at spotting healthy scans (no tumor) and pituitary tumors. The weakest spot is **meningioma recall (80%)**: roughly one in five meningioma scans is classified as another type.

### Sample predictions

Random test scans with the true label, the model's prediction and its confidence (green = correct, red = wrong).

<img width="1436" height="609" alt="image" src="https://github.com/user-attachments/assets/75008fe2-c7e2-4961-998e-7c09a0915670" />
<img width="1494" height="373" alt="image" src="https://github.com/user-attachments/assets/846a32d2-41c2-42ff-b0d3-41a986ff26db" />



### Confusion matrix

<img width="941" height="653" alt="image" src="https://github.com/user-attachments/assets/86590a42-f0a6-4e9e-9e56-8d4e1ef6840e" />


### Training curves

<img width="1486" height="488" alt="image" src="https://github.com/user-attachments/assets/fe84b87e-d3ed-4f6d-91bc-cdbeb3486d8c" />


## Tech stack

Python · TensorFlow / Keras · scikit-learn · NumPy · Pandas · Matplotlib · Seaborn 

## Run the notebook

1. Open `Brain_Tumor_Detection.ipynb` 
2. Put the dataset (with `Training` and `Testing` folders) in your Google Drive and update `train_dir` and `test_dir`
3. Run all cells

The trained model is saved as `brain_tumor_efficientnet_model.keras`.

## Project structure

```
├── Brain_Tumor_Detection.ipynb   # Training and evaluation
├── images/                       # Plots used in this README
└── README.md
```

## Limitations

- Test accuracy (93.1%) is below the 95% target I set; meningioma detection needs the most improvement
- The model was trained on one dataset, so it may not generalize to scans from different machines or hospitals
- It classifies a single image and does not locate the tumor
- No clinical validation of any kind

## Future work

- Add **Grad-CAM** heatmaps to show which regions the model uses for its decision
- Try larger models (EfficientNetB3, ResNet50) and compare
- Improve meningioma recall with targeted augmentation or more data

## Author

**Priyanshi Nigam**
GitHub: [priyanshi-nigam123](https://github.com/priyanshi-nigam123)
