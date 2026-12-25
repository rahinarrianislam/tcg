"""Classify ECGs from beat statistics and timing differences."""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

from models.cnn.train_tensor import CLASSES, load_cohort


def summarize_ecgs(examples):
    features = []
    labels = []

    for sequence, label in examples:
        # sequence is [90 fitted qty, # of beats]
        # summarize each qty across beats
        beat_mean = sequence.mean(dim=1).numpy()
        beat_std = sequence.std(dim=1, unbiased=False).numpy()
        beat_median = np.median(sequence.numpy(), axis=1)
        
        # Recover [lead, component, field, beat]
        mid = sequence.reshape(3, 10, 3, -1)[:, :, 1, :].numpy()
        # Differences between fitted midpoints are proxies for timing, not annotated intervals.
        intervals = np.stack([
            mid[:, 8] - mid[:, 4],   # T+ minus R+
            mid[:, 4] - mid[:, 5],   # R+ minus R-
            mid[:, 8] - mid[:, 9],   # T+ minus T-
        ])

        # add spread & median of paired differences
        features.append(np.concatenate([
            beat_mean, beat_std, beat_median,
            intervals.std(axis=-1).ravel(),
            np.median(intervals, axis=-1).ravel(),
        ]))

        labels.append(label)

    return np.stack(features), np.array(labels)

def main():
    test_ids = []
    cohort = load_cohort(test_ids=test_ids)
    x_train, y_train = summarize_ecgs(cohort["train"])
    x_val, y_val = summarize_ecgs(cohort["validation"])
    x_test, y_test = summarize_ecgs(cohort["test"])

    # attempt small set of tree sizes
    best_acc = -1.0
    best_model = None
    for num_leaves in (16,):
        for n_estimators in (400,):
            model = LGBMClassifier(
                objective="multiclass",
                num_leaves=num_leaves,
                n_estimators=n_estimators,
                learning_rate=0.05,
                min_child_samples=50,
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
            val_acc = accuracy_score(y_val, model.predict(x_val))
            print(f"  Validation accuracy: {val_acc:.2%}")
            print(f" Training accuracy: {accuracy_score(y_train, model.predict(x_train)):.2%}")
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = model

    print(f"Selected model training accuracy: {accuracy_score(y_train, best_model.predict(x_train)):.2%}")
    from sklearn.base import clone

    # change class weighting
    weighted_model = clone(best_model).set_params(class_weight="balanced")
    weighted_model.fit(x_train, y_train)

    norm = CLASSES.index("NORM")
    for name, candidate in (("Original", best_model), ("Balanced", weighted_model)):
        pred = candidate.predict(x_val)
        abnormal_as_normal = ((y_val != norm) & (pred == norm)).sum()
        normal_as_abnormal = ((y_val == norm) & (pred != norm)).sum()
        print(
            f"{name} validation | accuracy {accuracy_score(y_val, pred):.2%} | "
            f"abnormal called normal {abnormal_as_normal}/{(y_val != norm).sum()} | "
            f"normal called abnormal {normal_as_abnormal}/{(y_val == norm).sum()}"
        )        
    

    # evaluate model on test ECGs
    probabilities = best_model.predict_proba(x_test)
    predictions = best_model.classes_[probabilities.argmax(axis=1)]

    import ast
    from pathlib import Path
    import pandas as pd

    root = Path("ptb-xl/1.0.3")
    records = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    mapping = statements.loc[
        statements["diagnostic"].eq(1), "diagnostic_class"
    ].dropna().to_dict()

    rows = []
    # Join predictions back to diagnostic codes using the retained test IDs.
    for ecg_id, actual, predicted in zip(test_ids, y_test, predictions, strict=True):
        codes = ast.literal_eval(records.at[ecg_id, "scp_codes"])
        annotated = {mapping[c] for c in codes if c in mapping}
        true_label = CLASSES[actual]
        predicted_label = CLASSES[predicted]
        rows.append({
            "ecg_id": ecg_id,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "annotated_classes": "|".join(sorted(annotated)),
            "single_class": len(annotated) == 1,
            "correct": predicted_label == true_label,
            "matches_any_annotation": predicted_label in annotated,
        })

    audit = pd.DataFrame(rows)
    audit.to_csv("lightgbm_test_audit.csv", index=False)

    errors = audit.loc[~audit["correct"]]
    single = audit.loc[audit["single_class"]]
    print(f"Errors matching another annotated class: "
        f"{errors['matches_any_annotation'].sum()}/{len(errors)}")
    print(f"Accuracy on single-superclass ECGs: {single['correct'].mean():.2%} "
        f"({single['correct'].sum()}/{len(single)})")

    test_auc = roc_auc_score(
        y_test, probabilities, multi_class="ovr", average="macro",
    )

    print(f"\nBest validation accuracy: {best_acc:.2%}")
    print(f"Test macro AUROC: {test_auc:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(classification_report(
        y_test, predictions, labels=list(range(len(CLASSES))),
        target_names=CLASSES, zero_division=0,
    ))

if __name__ == "__main__":
    main()