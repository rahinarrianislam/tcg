import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
import shap
import matplotlib.pyplot as plt
import optuna
import warnings 
import re

# Suppress console spam for clean output
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# 1. Load extracted features
print("Loading heartbeat dataset...")
df = pd.read_csv("ptbxl_10cdf_features.csv")

# Drop plausible blank labels
df = df.dropna(subset=['Label'])
meta_cols = ['Label', 'patient_id', 'ecg_id', 'strat_fold', 'age', 'sex', 'hrv_mean', 'hrv_std']
feature_cols = [col for col in df.columns if col not in meta_cols and not re.search(r"_p\d+$", col)]

print("Data is already collapsed to median-beat patient profiles.")
patient_df = df.copy()

# Split data using PTB-Xl set folds
# Folds 1-9 for training, Fold 10 for unseen test set
train_df = patient_df[patient_df['strat_fold'] <= 9]
test_df = patient_df[patient_df['strat_fold'] == 10]

# Isolate features from metadata 
final_feature_cols = feature_cols
X_train = train_df[final_feature_cols]
y_train_raw = train_df['Label']

X_test = test_df[final_feature_cols]
y_test_raw = test_df['Label']

# Encode text labels into integers for model
le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

cv_groups = (train_df['strat_fold'].values - 1) // 3  # Mathematically map folds 1-9 into 3 CV groups

print(f"Training on {len(X_train)} records...")
print(f"Testing on {len(X_test)} unseen records...")

# Optuna objective for Bayesian hyperparameter optimization
def objective(trial):
    
    # Prevent dead search space
    max_depth = trial.suggest_int('max_depth', 5, 12)
    max_possible_leaves = min(150, (2 ** max_depth) - 1)

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, max_possible_leaves),
        'max_depth': max_depth,
        'min_child_weight': trial.suggest_float('min_child_weight', 0.001, 10.0, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'subsample_freq': 1,   # subsampling activation
        'class_weight': 'balanced',  # gradient penalization
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    cv_scores = []
    best_iters = []

    for g in range(3):
        # Boolean masks for patient-isolated folds
        tr = cv_groups != g
        va = cv_groups == g
        
        m = lgb.LGBMClassifier(**params)

        # Implement early stopping inside CV
        m.fit(X_train[tr], y_train[tr],
              eval_set=[(X_train[va], y_train[va])],
              callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)])
        
        preds = m.predict_proba(X_train[va])
        present = np.unique(y_train[va])
        cv_scores.append(roc_auc_score(y_train[va], preds[:, present] / preds[:, present].sum(axis=1, keepdims=True),
                                       multi_class='ovr', average='macro', labels=present))
        # Save exact tree count
        best_iters.append(m.best_iteration_)

    # Log ideal tree count into Optuna trial
    trial.set_user_attr('best_iter', int(np.mean(best_iters)))

    return np.mean(cv_scores)

print("\nRunning Bayesian hyperparameter optimization via Optuna...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50) # Run 50 model combinations

print("\nBest hyperparameters found:")
print(study.best_params)

print("\nTraining final optimized LightGBM model...")
best_params = dict(study.best_params)
best_params['n_estimators'] = study.best_trial.user_attrs['best_iter']

model = lgb.LGBMClassifier(**best_params, subsample_freq=1, class_weight='balanced',
                           random_state=42, n_jobs=-1, verbose=-1)

model.fit(X_train, y_train)

# Predict & evaluate
print("\nEvaluating model on Test Set (Fold 10)...")
y_pred = model.predict(X_test)

print(f"\nOverall Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")

proba = model.predict_proba(X_test)
print(f"Macro AUROC: {roc_auc_score(y_test, proba, multi_class='ovr', average='macro'):.4f}")

print("Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nGenerating SHAP explainability on PTB-XL Fold 10...")
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_test)

# Fix for SHAP multiclass 3D array behavior
if not isinstance(sv, list):
    sv = [sv[:, :, i] for i in range(sv.shape[2])]

plt.figure(figsize=(12, 8))
shap.summary_plot(sv, X_test, class_names=le.classes_, show=False)
plt.title("SHAP Summary Plot: PTB-XL 12-CDF Features")
plt.tight_layout()
plt.savefig("ptbxl_shap_explainability.png", dpi=200, bbox_inches='tight')
print("SHAP plot saved as 'ptbxl_shap_explainability.png'")