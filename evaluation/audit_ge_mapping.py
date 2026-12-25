"""Map GE statements to PTB-XL diagnostic classes."""

import ast
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path("ptb-xl/1.0.3")
PLUS = Path("ptbxl_plus")
OUT = Path("ge_mapping_audit")
CLASSES = {"CD", "HYP", "MI", "NORM", "STTC"}


def read_pairs(value):
    if pd.isna(value) or not str(value).strip():
        return []
    return ast.literal_eval(value)


def joined(values):
    return "|".join(sorted(values))


def main():
    OUT.mkdir(exist_ok=True)

    # use ECG IDs from transformer experiment
    filename = "seed_000_control.csv"
    candidates = [
        Path("archive/12sl/transformer_12sl_informative_v1") / filename,
        Path("transformer_12sl_informative_v1") / filename,
    ]
    predictions = next((p for p in candidates if p.is_file()), None)
    if predictions is None:
        raise FileNotFoundError(f"Couldn't find {filename} in: {candidates}")

    ids = pd.read_csv(predictions)["ecg_id"]
    if len(ids) != 2146 or not ids.is_unique:
        raise ValueError(f"Expected 2146 unique validation IDs; found {len(ids)} rows.")

    records = pd.read_csv(ROOT / "ptbxl_database.csv").set_index("ecg_id")
    validation = records.loc[ids]
    if not validation["strat_fold"].eq(9).all():
        raise ValueError("The prediction file contains ECGs outside of Fold 9.")


    ge = pd.read_csv(PLUS / "12sl_statements.csv").set_index("ecg_id")
    # A duplicate report would give one ECG more than one interpretation.
    if not ge.index.is_unique:
        raise ValueError("Duplicate ECG IDs in GE statements file.")

    # build candidate crosswalk
    scp = pd.read_csv(ROOT / "scp_statements.csv", index_col=0)
    scp_class = scp.loc[scp["diagnostic"].eq(1), "diagnostic_class"].dropna()

    mapping_file = PLUS / "ptbxlToSNOMED.csv"
    if not mapping_file.exists():
        url = (
            "https://physionet.org/files/ptb-xl-plus/1.0.1/"
            "labels/mapping/ptbxlToSNOMED.csv"
        )
        mapping = pd.read_csv(url, usecols=range(10))
        temporary = mapping_file.with_suffix(".tmp")
        mapping.to_csv(temporary, index=False)
        temporary.replace(mapping_file)
    else:
        mapping = pd.read_csv(mapping_file)

    concept_classes = defaultdict(set)
    crosswalk = []
    # Expand the crosswalk before scoring so a concept can map to multiple classes.
    for _, row in mapping.iterrows():
        code = row["Acronym"]
        label = scp_class.get(code)
        if label not in CLASSES:
            continue
        for j in range(1, 5):
            value = row[f"id{j}"]
            if pd.isna(value):
                continue
            concept = int(value)
            concept_classes[concept].add(label)
            crosswalk.append({
                "concept_id": concept,
                "description": row[f"name{j}"],
                "scp_code": code,
                "superclass": label,
            })

    pd.DataFrame(crosswalk).to_csv(OUT / "candidate_crosswalk.csv", index=False)

    # compare GE interpretations against PTB-XL reference labels
    results = []
    # Keep missing reports distinct from reports with no mapped diagnosis.
    for ecg_id, row in validation.iterrows():
        reference = ast.literal_eval(row["scp_codes"])
        ref_classes = {scp_class[c] for c in reference if c in scp_class}

        
        has_report = ecg_id in ge.index
        if has_report:
            report = ge.loc[ecg_id]
            statements = read_pairs(report["statements_ext"])
            concepts = read_pairs(report["statements_ext_snomed"])
        else:
            statements, concepts = [], []


        # preserve GE's overall interpretation
        explicit = {str(code) for code, score in statements if float(score) == 100}
        overall_codes = explicit & {"NML", "ABR", "BORDE", "AB"}
        overall_names = {
            "NML": "normal",
            "ABR": "otherwise normal",
            "BORDE": "borderline",
            "AB": "abnormal",
        }
        overall = joined(overall_names[c] for c in overall_codes)


        # audit unqualified findings from uncertain
        definite, uncertain, ambiguous = set(), set(), set()
        for concept, score in concepts:
            labels = concept_classes.get(int(concept), set()) - {"NORM"}

            # set aside concepts mapping to x > 1 disease class
            if len(labels) > 1:
                ambiguous.add(str(concept))
                continue
            if float(score) == 100:
                definite.update(labels)
            elif float(score) > 0:
                uncertain.update(labels)

        if not has_report or not statements:
            bucket = "missing or empty report"
        elif len(overall_codes) > 1 or ("NML" in explicit and definite):
            bucket = "conflicting statements: review"
        elif ambiguous:
            bucket = "ambiguous concept mapping: review"
        elif len(definite) > 1:
            bucket = "multiple definite disease classes"
        elif len(definite) == 1:
            bucket = "one definite disease class"
        elif "NML" in explicit:
            bucket = "explicit normal"
        elif "ABR" in explicit:
            bucket = "otherwise normal"
        elif uncertain:
            bucket = "uncertain disease class only"
        else:
            bucket = "no definite 5-class mapping"

        results.append({
            "ecg_id": ecg_id,
            "patient_id": row["patient_id"],
            "reference_classes_as_listed": joined(ref_classes),
            "reference_scp_codes": row["scp_codes"],
            "ge_overall": overall,
            "ge_definite_disease_classes": joined(definite),
            "ge_uncertain_disease_classes": joined(uncertain),
            "ambiguous_concept_ids": joined(ambiguous),
            "mapping_bucket": bucket,
            "ge_statements": repr(statements),
        })

    audit = pd.DataFrame(results)
    audit.to_csv(OUT / "fold9_ge_mapping.csv", index=False)

    comparison = audit.merge(
        pd.read_csv(predictions)[["ecg_id", "actual", "predicted"]],
        on="ecg_id", validate="one_to_one",
    )
    from models.cnn.tcg_tensor_cnn import CLASSES as MODEL_CLASSES
    norm = MODEL_CLASSES.index("NORM")
    abnormal = comparison.loc[comparison["actual"].ne(norm)]

    print(f"\nReference-abnormal ECGs: {len(abnormal)}")
    print(pd.crosstab(
        abnormal["ge_overall"].eq("normal").rename("GE called normal"),
        abnormal["predicted"].eq(norm).rename("Transformer called NORM"),
    ).reindex(index=[False, True], columns=[False, True], fill_value=0))

    print(f"\nAudited {len(audit)} Fold 9 ECGs from {predictions}")
    print("\nMapping coverage: ")
    for bucket, count in Counter(audit["mapping_bucket"]).most_common():
        print(f"{count:5d} {count / len(audit):6.2%} {bucket}")

    print("\nGE overall interpretation (independent of disease mapping): ")
    print(audit["ge_overall"].replace("", "(none recorded)").value_counts().to_string())

    missed = abnormal.loc[abnormal["predicted"].eq(norm)]
    print("\nTransformer false-normal calls by reference class & GE interpretation.")
    print(pd.crosstab(
        missed["actual"].map(dict(enumerate(MODEL_CLASSES))),
        missed["ge_overall"],
        margins=True,
        margins_name="Total",
    ))

    flagged = missed.loc[missed["ge_overall"].eq("abnormal")].copy()
    flagged["reference_class"] = flagged["actual"].map(dict(enumerate(MODEL_CLASSES)))

    # count match even if GE names other definite classes
    flagged["same_class"] = [
        label in classes.split("|")
        for label, classes in zip(
            flagged["reference_class"], flagged["ge_definite_disease_classes"]
        )
    ]

    print("\nGE findings when Transformer predicted NORM and GE called the ECG abnormal.")
    print(flagged.groupby("reference_class")["same_class"].agg(
        ge_abnormal="size",
        same_class="sum",
    ).to_string())

    examples = (
        audit.sample(frac=1, random_state=42)
        .groupby("mapping_bucket", sort=False)
        .head(5)
        .sort_values(["mapping_bucket", "ecg_id"])
    )
    examples.to_csv(OUT / "examples_for_review.csv", index=False)
    print(f"\nSaved audit tables in {OUT}/")


if __name__ == "__main__":
    main()