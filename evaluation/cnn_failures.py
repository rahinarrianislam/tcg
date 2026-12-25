"""Inspect CNN errors by diagnostic class."""

import ast
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

DATA = "ptb-xl/1.0.3"

# match to probability-column order in (cnn_baseline.py)
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

# rebuild lookup so labels can be retrieved via ECG ID
df = pd.read_csv(f"{DATA}/ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
scp = pd.read_csv(f"{DATA}/scp_statements.csv", index_col=0)
c2s = scp[scp.diagnostic ==1].diagnostic_class.dropna().to_dict()

def lab(codes):
    d = {c: v for c, v in codes.items() if c in c2s}
    return c2s[max(d, key=d.get)] if d else None

df["Label"] = df["scp_codes"].apply(lab)

# Load fold-10 predictions from CNN run
ids = np.load("cnn_test_ecg_id.npy")
p = np.load("cnn_test_proba.npy")

# df.loc[ids] orders true labels like probability rows
# argmax selects largest-probability class for every recording
# Recover labels in prediction order even if metadata rows have moved.
y = df.loc[ids, "Label"].map({c: i for i, c in enumerate(CLASSES)}).values
pred = p.argmax(1)

# method of counting ECGs: row = true diagnosis; column = predicted diagnosis
# off-diagonal cell is classification error type
cm = confusion_matrix(y, pred, labels=range(5))
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))

# divide each cell by its true class' row total
print(pd.DataFrame((cm / cm.sum(1, keepdims=True)).round(2), 
                   index=CLASSES, columns=CLASSES))

# compare probability score of each class w/ binary true label
for i, c in enumerate(CLASSES):
    print(c, "AUROC", round(roc_auc_score(y == i, p[:, i]), 4))
    