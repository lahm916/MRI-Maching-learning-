# Multi-Label Knee MRI Injury Classifier (8-Algorithm Ensemble)

An end-to-end medical imaging machine learning pipeline that classifies knee MRI exams across three clinical targets (**General Abnormality**, **ACL Tear**, and **Meniscus Tear**) using the **Stanford MRNet** dataset.

## Architecture Overview
1. **3-Plane Deep Feature Extraction (`src/extract_features.py`):** Extracts spatial embeddings across **Axial, Coronal, and Sagittal** MRI planes using a frozen pre-trained **ResNet50** backbone (`6,144` features per exam).
2. **Dimensionality Reduction:** Applies `StandardScaler` and **PCA (`50` components)** to prevent overfitting on 1,250 volumetric MRI studies.
3. **Unified 8-Algorithm Soft-Voting Ensemble (`src/train_ensemble.py`):** Combines 8 diverse classifiers wrapped in a `MultiOutputClassifier` to predict all three knee pathologies simultaneously.

## Validation ROC-AUC Benchmark Results

| Model | Abnormal AUC | ACL Tear AUC | Meniscus Tear AUC | Mean AUC |
| :--- | :---: | :---: | :---: | :---: |
| **8-Model Soft Voting Ensemble** | **0.9048** | **0.8625** | **0.7316** | **0.8330** |
| Logistic Regression | **0.9276** | 0.8566 | 0.7325 | **0.8389** |
| Artificial Neural Network (MLP) | 0.9192 | **0.8673** | 0.6782 | 0.8216 |
| Support Vector Machine (RBF SVM) | 0.9074 | 0.8527 | 0.7093 | 0.8231 |
| Gradient Boosting (XGBoost) | 0.8918 | 0.8263 | 0.7172 | 0.8118 |
| Random Forest | 0.8480 | 0.8457 | 0.7002 | 0.7980 |
| k-Nearest Neighbors (k-NN) | 0.8219 | 0.7825 | **0.7630** | 0.7891 |
| Gaussian Naive Bayes | 0.7352 | 0.7859 | 0.7229 | 0.7480 |
| Decision Tree | 0.6669 | 0.6169 | 0.5626 | 0.6155 |

### Key Takeaways
- **Consistent Cross-Pathology Stability:** While individual algorithms fluctuate across injury types (e.g., ANN excels on ACL tears at `0.8673` but drops to `0.6782` on meniscus tears; k-NN leads on meniscus tears at `0.7630` but lags on ACL tears), the **8-Model Ensemble** maintains strong, reliable AUC across all three conditions (`0.9048` / `0.8625` / `0.7316`).
- **Regularized Linear & Neural Models Lead on PCA Embeddings:** Logistic Regression, ANN, and calibrated RBF SVM outperform single tree-based models on compressed 3-plane ResNet50 features.

## How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Stanford MRNet-v1.0 inside data/raw/MRNet-v1.0/ and extract features
python src/extract_features.py

# 3. Train and benchmark all 8 models + combined ensemble
python src/train_ensemble.py
```

## References & Acknowledgments
1. **Stanford MRNet Dataset:** Bien, N., Rajpurkar, P., Ball, R. L., Irvin, J., Park, A., Jones, E., Bereket, M., Patel, B. N., Yeom, K. W., Shpanskaya, K., Halabi, S., Zucker, E., Fanton, G., Amanatullah, D. F., Beaulieu, C. F., Riley, G. M., Stewart, R. J., Blankenberg, F. G., Larson, D. B., Jones, R. H., Langlotz, C. P., Ng, A. Y., & Lungren, M. P. (2018). *Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet*. **PLOS Medicine**, 15(11), e1002699. https://doi.org
2. **ResNet50 Feature Extractor:** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. **Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)**, 770–778.
