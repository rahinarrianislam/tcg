"""Train a twelve-lead waveform CNN on PTB-XL."""

import ast
import numpy as np
import pandas as pd
import wfdb
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

# disable PyTorch MkLDNN CPU backend
torch.backends.mkldnn.enabled = False

DATA = "ptb-xl/1.0.3"

# fixed input channel order & output class order
LEADS = ["I", "II", "III", "aVR", 
         "aVL", "aVF", "V1", "V2", "V3",
         "V4", "V5", "V6"]
CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
EPOCHS = 12

# seed model initialization, randomized training-record permutations 
torch.manual_seed(0)
np.random.seed(0)

df = pd.read_csv(f"{DATA}/ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
scp = pd.read_csv(f"{DATA}/scp_statements.csv", index_col=0)
code_to_super = scp[scp.diagnostic ==1 ].diagnostic_class.dropna().to_dict()

# assign superclass of highest-scored mapped diagnostic
# each retained recording obtains one target class
def get_label(codes):
    diag = {c: v for c, v in codes.items() if c in code_to_super}
    return code_to_super[max(diag, key=diag.get)] if diag else None

df["Label"] = df["scp_codes"].apply(get_label)
df = df.dropna(subset=["Label"])

def load(lr, hr): 
    try: 
        sig, meta = wfdb.rdsamp(f"{DATA}/{lr}")
        step = 1
    except Exception:
        sig, meta = wfdb.rdsamp(f"{DATA}/{hr}")
        step = 5
    header_leads = [name.strip().upper() for name in meta["sig_name"]]
    columns = [header_leads.index(lead.upper()) for lead in LEADS]
    x = sig[:, columns].T.astype(np.float32)
    if step == 5:
        x = resample_poly(x, 1, 5, axis=1).astype(np.float32)
    return np.nan_to_num(x[:, :1000])

print("Loading signals...", flush=True)
X = np.stack(Parallel(n_jobs=-1)(delayed(load)(a, b) for a, b in zip(df.filename_lr, df.filename_hr)))
y = df.Label.map({c: i for i, c in enumerate(CLASSES)}).values.astype(np.int64)
folds = df.strat_fold.values
tr, va, te = folds <= 8, folds == 9, folds == 10
# Estimate a scale for each lead using training ECGs alone.
mu = X[tr].mean(axis=(0, 2), keepdims=True)
sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
X = ((X - mu) / sd).astype(np.float32)
Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
print(len(Xtr), len(Xva), len(Xte), flush=True)

class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sk = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if (stride != 1 or cin != cout) else nn.Identity())
    
    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return torch.relu(h + self.sk(x))
    
class Net(nn.Module):
    def __init__(self, cin=3, n_cls=5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, 16, 15, 2, 7, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.blocks = nn.Sequential(Block(16, 16, 1), Block(16, 32, 2), Block(32, 64, 2), Block(64, 64, 2))
        self.head = nn.Linear(64, n_cls)
    def forward(self, x):
        # Pool over time to obtain one prediction per ECG.
        return self.head(self.blocks(self.stem(x)).mean(-1))
    

# Inverse frequencies give rare classes more weight in the loss.
cnt = np.bincount(ytr, minlength=5)
loss_fn = nn.CrossEntropyLoss(weight = torch.tensor(len(ytr) / (5 * cnt), dtype = torch.float32))
model = Net(cin=len(LEADS))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)

@torch.no_grad()
def predict(Xn):
    model.eval()
    return np.concatenate([torch.softmax(model(torch.from_numpy(Xn[i:i + 512])), 1).numpy()
                           for i in range(0, len(Xn), 512)])


best, best_state = 0, None
try:
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(Xtr_t[b]), ytr_t[b]).backward()
            opt.step()
        val_acc = accuracy_score(yva, predict(Xva).argmax(axis=1))
        print(f"Epoch {ep + 1} | validation accuracy {val_acc:.2%}", flush=True)
        if val_acc > best:
            best, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
except KeyboardInterrupt:
    print("Stopped early, evaluating best epoch.")

model.load_state_dict(best_state)
torch.save(best_state, "cnn_12lead_best.pt")
pt = predict(Xte)
pred = pt.argmax(1)
print(f"\nTest (fold 10): accuracy {accuracy_score(yte, pred):.4f}, "
      f"macro AUROC {roc_auc_score(yte, pt, multi_class='ovr', average='macro'):.4f}")
for i, c in enumerate(CLASSES):
    print(c, round(roc_auc_score(yte == i, pt[:, i]), 4))
print(classification_report(yte, pred, target_names=CLASSES))
np.save("cnn_12lead_test_proba.npy", pt)
np.save("cnn_12lead_test_ecg_id.npy", df.index.values[te])