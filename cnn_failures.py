import ast
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

DATA = "ptb-xl/1.0.3"
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
df = pd.read_csv(f"{DATA}/ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
scp = pd.read_csv(f"{DATA}/scp_statements.csv", index_col=0)
c2s = scp[scp.diagnostic ==1].diagnostic_class.dropna().to_dict()

def lab(codes):
    d = {c: v for c, v in codes.items() if c in c2s}
    return c2s[max(d, key=d.get)] if d else None

df["Label"] = df["scp_codes"].apply(lab)
ids = np.load("cnn_test_ecg_id.npy")
p = np.load("cnn_test_proba.npy")
y = df.loc[ids, "Label"].map({c: i for i, c in enumerate(CLASSES)}).values
pred = p.argmax(1)
cm = confusion_matrix(y, pred, labels=range(5))
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
print(pd.DataFrame((cm / cm.sum(1, keepdims=True)).round(2), index=CLASSES, columns=CLASSES))
for i, c in enumerate(CLASSES):
    print(c, "AUROC", round(roc_auc_score(y == i, p[:, i]), 4))
    