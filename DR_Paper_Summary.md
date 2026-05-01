# Automated Diabetic Retinopathy Severity Classification Using Transfer Learning with DenseNet201

**Author:** Balachandar Jeganathan (ASML, San Jose, CA)
**Journal:** Current Journal of Applied Science and Technology (CJAST), 2026

---

## Abstract

An automated deep learning system was developed to classify Diabetic Retinopathy (DR) severity from retinal fundus images using the DenseNet201 architecture with ImageNet transfer learning. The model classifies images into five severity stages and achieves **94% overall accuracy**, a weighted precision of **0.949**, and a weighted F1 score of **0.937** on a 500-image validation set.

---

## Background

Diabetic Retinopathy is a microvascular complication of diabetes that progressively damages retinal blood vessels, potentially leading to blindness. It affects approximately **93 million people worldwide**, yet roughly half are unaware of their condition due to the lack of early symptoms. It is the leading cause of blindness in adults aged 20–64 in the United States (~12% of all new blindness cases).

Manual screening by ophthalmologists is limited by specialist availability, inter-grader variability, and sheer patient volume — motivating automated AI-based solutions.

---

## The Five DR Severity Classes

| Level | Label | Description |
|---|---|---|
| 0 | No DR | No signs of disease |
| 1 | Mild NPDR | Microaneurysms only |
| 2 | Moderate NPDR | Hemorrhages, exudates, cotton wool spots |
| 3 | Severe NPDR | Extensive hemorrhages, vascular abnormalities |
| 4 | Proliferative DR | Abnormal new blood vessel growth; risk of blindness |

---

## Data Source

**Dataset:** Diabetic Retinopathy 224×224 Gaussian Filtered
**Source:** Kaggle — [sovitrath/diabetic-retinopathy-224x224-gaussian-filtered](https://www.kaggle.com/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered)

### Original Class Distribution

| Level | Label | Samples | Percentage |
|---|---|---|---|
| 0 | No DR | 1,805 | 49.3% |
| 1 | Mild NPDR | 370 | 10.1% |
| 2 | Moderate NPDR | 999 | 27.3% |.  
| 3 | Severe NPDR | 193 | 5.3% |
| 4 | Proliferative DR | 295 | 8.0% |
| | **Total** | **3,662** | **100%** |

### After Augmentation

| Level | Label | Original | After Augmentation |
|---|---|---|---|
| 0 | No DR | 1,805 | 1,805 |
| 1 | Mild NPDR | 370 | 870 (+500) |
| 2 | Moderate NPDR | 999 | 1,499 (+500) |
| 3 | Severe NPDR | 193 | 693 (+500) |
| 4 | Proliferative DR | 295 | 795 (+500) |
| | **Total** | **3,662** | **5,662** |

- Images are **224×224 pixels**, 3-channel RGB
- Pre-processed with a **Gaussian filter** to enhance clinical features
- **75/25 stratified train-test split** to preserve class proportions

---

## Methodology

### Preprocessing
- PNG images decoded into float tensors, pixel values normalized to [0.0, 1.0]
- Data cached as pickle files to speed up repeated loading

### Data Augmentation
Targeted augmentation applied to minority classes (~500 synthetic images each):
- Random horizontal flipping
- Random rotation (±20°)

### Model Architecture (DenseNet201)

| Layer | Output Shape | Parameters |
|---|---|---|
| DenseNet201 (backbone) | (None, 7, 7, 1920) | 18,321,984 |
| GlobalAveragePooling2D | (None, 1920) | 0 |
| Dropout (0.5) | (None, 1920) | 0 |
| BatchNormalization | (None, 1920) | 7,680 |
| Dense / Softmax (5 classes) | (None, 5) | 9,605 |
| **Total** | | **18,339,269** |

### Training Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | DenseNet201 |
| Pretrained Weights | ImageNet |
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 16 |
| Epochs | 20 |
| Dropout Rate | 0.5 |
| Input Size | 224 × 224 × 3 |

---

## Results

### Overall Performance

| Metric | Value |
|---|---|
| Overall Accuracy | **94.0%** |
| Weighted Precision | **0.949** |
| Weighted F1 Score | **0.937** |
| Validation Samples | 500 |

### Per-Class Performance

| Class | Precision | Recall | F1 Score | Support |
|---|---|---|---|---|
| No DR | 1.000 | 0.992 | 0.996 | 248 |
| Mild NPDR | 1.000 | 0.741 | 0.851 | 58 |
| Moderate NPDR | 0.832 | 1.000 | 0.908 | 134 |
| Severe NPDR | 1.000 | 0.618 | 0.764 | 34 |
| Proliferative DR | 0.960 | 0.923 | 0.941 | 26 |

### Comparison with Other Architectures

| Architecture | Parameters | Accuracy | F1 Score |
|---|---|---|---|
| VGG16 | 138M | 88% | 0.85 |
| ResNet50 | 25.6M | 91% | 0.89 |
| InceptionV3 | 23.8M | 90% | 0.88 |
| **DenseNet201 (Proposed)** | **18.3M** | **94%** | **0.937** |

DenseNet201 achieves the best results with the **fewest parameters**, thanks to its dense connectivity enabling efficient feature reuse.

---

## Limitations

1. **Loss function**: Binary cross-entropy used instead of the more theoretically appropriate categorical cross-entropy
2. **Validation overlap**: Validation samples may overlap with training data — a fully held-out set was not established
3. **Single dataset**: Generalizability to other clinical settings or camera types is unvalidated
4. **Ordinal structure ignored**: The model treats severity as flat categories rather than an ordered progression

---

## Future Work

- Replace binary with **categorical cross-entropy**
- Implement **k-fold cross-validation** for more reliable evaluation
- **Ensemble methods** combining DenseNet201, ResNet50, and InceptionV3
- **Attention mechanisms** (e.g., Squeeze-and-Excitation blocks)
- **Grad-CAM explainability** for clinical interpretability
- Test on larger datasets: **EyePACS** and **APTOS 2019**
- Explore lightweight models (**MobileNet, EfficientNet**) for mobile deployment

---

## Key References

- Gulshan et al. (2016) — Inception-v3 achieves expert-level binary DR detection (*JAMA*)
- Huang et al. (2017) — DenseNet architecture (*CVPR*)
- Ting et al. (2017) — Deep learning for DR across multiethnic populations (*JAMA*)
- Tsiknakis et al. (2021) — Comprehensive review of deep learning for DR (*Computers in Biology and Medicine*)
- Senapati et al. (2024) — Systematic review of AI for DR detection (*Informatics in Medicine Unlocked*)
- Rath, S. R. (2020) — Kaggle dataset used in this study

---

*© 2026 Balachandar Jeganathan. Open Access under Creative Commons Attribution License (CC BY 4.0).*
