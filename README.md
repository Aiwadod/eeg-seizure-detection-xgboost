# 🧠 Early Detection of Epileptic Seizures from EEG using XGBoost

A machine-learning pipeline that classifies each one-second EEG segment as **seizure** or **non-seizure**, using **24 physiologically-motivated features** and an **Optuna-tuned XGBoost** model, compared against three classical baselines.

> Course project — CEAI 321 Introduction to Machine Learning, University of Jeddah (Spring 2026)
> 📄 **Paper:** [Early Detection of Epileptic Seizures from EEG Signals using XGBoost: A Comparative Study with Classical Machine Learning Baselines](https://drive.google.com/file/d/1pBtBdAeq2eHJF2Bp_a6QPPbgH1bbZ1l8/view)

---

## Highlights

- **98.4% test accuracy, 0.992 ROC-AUC, 0.959 F1** with only a 1.1% train–test gap
- Engineered **24 features** per segment instead of using 178 raw samples
- Bayesian hyperparameter search with **Optuna** (60 trials, 5-fold CV, AUC objective) improved accuracy from 96.5% to 98.4%
- Handled a **1:4 class imbalance** with `scale_pos_weight` and balanced class weights
- Fair comparison: all models share the same split, features, and evaluation protocol

## Results (held-out test set, 2,300 segments)

| Model | Train Acc | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost (tuned)** | 0.9952 | **0.9842** | **0.9608** | **0.9565** | **0.9586** | **0.9921** |
| KNN (k = 5) | 0.9532 | 0.9482 | 0.8731 | 0.9050 | 0.8888 | 0.9560 |
| Decision Tree | 0.9991 | 0.9374 | 0.8568 | 0.8652 | 0.8610 | 0.9152 |
| Logistic Regression | 0.7912 | 0.7853 | 0.5837 | 0.7218 | 0.6455 | 0.8830 |

The tuned XGBoost misses only 20 of 460 seizure segments (4.3% false-negative rate). Line length and amplitude statistics are the most important features, which matches EEG physiology.

## Approach

**Data.** UCI Bonn *Epileptic Seizure Recognition* dataset (Kaggle): 11,500 one-second segments of single-channel EEG at 178 Hz. The original 5 classes were mapped to a binary task (seizure vs. non-seizure), giving 2,300 vs. 9,200 rows. Stratified 80/20 train–test split.

**Feature engineering (24 features per segment).**
- Time-domain statistics: mean, std, variance, min, max, median, IQR, skewness, kurtosis, RMS, mean absolute amplitude
- Non-linear descriptors: line length, zero crossings
- Hjorth parameters: activity, mobility, complexity
- Spectral features: relative band power (delta, theta, alpha, beta, gamma), spectral centroid, peak frequency

**Models.** XGBoost (main model) vs. a single Decision Tree, Logistic Regression (L2), and KNN (k = 5). Scaling is applied inside each CV fold for the distance-based and linear models.

**Final XGBoost settings.** n_estimators = 600, max_depth = 6, learning_rate = 0.058, subsample = 0.85, colsample_bytree = 0.80, min_child_weight = 3, reg_lambda = 1.5, scale_pos_weight = 4.

## Tech stack

Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · Optuna · Matplotlib

## Team

**Abdulwadod Badogaish** · Abdullah Bafageeh · Fahad Alharthi · Majed Alansari

## References

- R. G. Andrzejak et al., *Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity*, Physical Review E, 2001
- T. Chen, C. Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016
- T. Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019
