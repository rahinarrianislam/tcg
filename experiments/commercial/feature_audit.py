"""Audit commercial ECG feature availability and integrity."""

from pathlib import Path
import pandas as pd

FEATURES = Path("ptbxl_plus/features")
OUTPUT = Path("results/commercial")
MATCHED = OUTPUT / "matched_cohort.csv"

SOURCES = {
    "GE_12SL": "12sl_features.csv",
    "Glasgow": "unig_features.csv",
    "ECGDeli": "ecgdeli_features.csv",
}

ALL_LEADS = set("I II III AVR AVL AVF V1 V2 V3 V4 V5 V6".split())
TARGET_LEADS = {"II", "V1", "V5"}


def classify_column(col):
    # Distinguish global features from lead-specific feature families.
    tokens = set(col.upper().split("_"))
    leads = tokens & ALL_LEADS

    if "GLOBAL" in tokens or not leads:
        return "global"

    if leads.issubset(TARGET_LEADS):
        return "target_3lead"

    return "other_lead"


def main():
    # Restrict the audit to recordings shared by the matched benchmark.
    matched_ids = set(pd.read_csv(MATCHED, usecols=["ecg_id"])["ecg_id"])
    rows = []

    for name, fname in SOURCES.items():
        df = pd.read_csv(FEATURES / fname, low_memory=False)
        df = df.loc[df["ecg_id"].isin(matched_ids)].copy()
        feat_cols = [c for c in df.columns if c != "ecg_id"]

        non_numeric = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]
        all_nan = [c for c in feat_cols if df[c].isna().all()]
        constant = [c for c in feat_cols if df[c].nunique(dropna=True) <= 1]

        cats = pd.Series({c: classify_column(c) for c in feat_cols})
        t3_cols = cats[cats == "target_3lead"].index.tolist()
        global_cols = cats[cats == "global"].index.tolist()
        other_cols = cats[cats == "other_lead"].index.tolist()

        col_missing = df[feat_cols].isna().mean()
        high_missing = (col_missing > 0.20).sum()

        rows.append({
            "source": name,
            "total_feats": len(feat_cols),
            "target_3lead": len(t3_cols),
            "global": len(global_cols),
            "other_lead": len(other_cols),
            "non_numeric": len(non_numeric),
            "all_nan": len(all_nan),
            "constant": len(constant),
            "gt_20pct_missing_cols": int(high_missing),
            "overall_missing": round(float(col_missing.mean()), 5),
            "target_3lead_missing": round(float(df[t3_cols].isna().mean().mean()), 5) if t3_cols else None,
        })

        print(f"\n=== {name} ===")
        print(f"Non-numeric cols ({len(non_numeric)}): {non_numeric[:10]}")
        print(f"Constant cols ({len(constant)}): {constant[:10]}")
        print(f"Sample global cols ({len(global_cols)}): {global_cols[:10]}")
        print(f"Sample II/V1/V5 cols ({len(t3_cols)}): {t3_cols[:10]}")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "feature_audit_summary.csv", index=False)
    print("\n=== FEATURE AUDIT SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
