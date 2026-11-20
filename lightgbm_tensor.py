import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

from train_tensor import CLASSES, load_cohort


def summarize_ecgs(examples):
    features = []
    labels = []

    for sequence, label in examples:
        # sequence is [90 fitted qty, # of beats]
        # summarize each qty across beats
        beat_mean = sequence.mean(dim=1).numpy()
        beat_std = sequence.std(dim=1, unbiased=False).numpy()
        features.append(np.concatenate([beat_mean, beat_std]))
        labels.append(label)

    return np.stack(features), np.array(labels)

def main():
    cohort = load_cohort()
    x_train, y_train = summarize_ecgs(cohort["train"])
    x_val, y_val = summarize_ecgs(cohort["validation"])
    x_test, y_test = summarize_ecgs(cohort["test"])

    # attempt small set of tree sizes
    best_auc = -1.0
    best_model = None
    for num_leaves in (4, 8, 16):
        for n_estimators in (50, 100, 200):
            model = LGBMClassifier(
                objective="multiclass",
                num_leaves=num_leaves,
                n_estimators=n_estimators,
                learning_rate=0.05,
                min_child_samples=10,
                random_state=0,
                verbosity=-1
            )
            model.fit(x_train, y_train)
            val_auc = roc_auc_score(
                y_val, model.predict_proba(x_val),
                multi_class="ovr", average="macro",
            )
            print(f"Leaves {num_leaves:2d} | Trees {n_estimators:3d} | "
                  f"Validation macro AUROC score {val_auc:.4f}")
            if val_auc > best_auc:
                best_auc = val_auc
                best_model = model

            
    # evaluate model on test ECGs
    probabilities = best_model.predict_proba(x_test)
    predictions = best_model.classes_[probabilities.argmax(axis=1)]
    test_auc = roc_auc_score(
        y_test, probabilities, multi_class="ovr", average="macro",
    )

    print(f"\nBest validation macro AUROC: {best_auc:.4f}")
    print(f"Test macro ARUCO: {test_auc:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(classification_report(
        y_test, predictions, labels=list(range(len(CLASSES))),
        target_names=CLASSES, zero_division=0,
    ))

if __name__ == "__main__":
    main()