import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score

# Diagnosis-specific identifiers from the released mapping tables.
ENDPOINTS = {
    "1AVB": 314379,
    "AFIB": 313217,
    "CLBBB": 4267892,
    "CRBBB": 4088337,
    "IRBBB": 4088338,
    "IVCD": 44784220,
    "LAFB": 4295336,
    "LAO/LAE": 43022066,
    "LVH": 4184746,
    "PAC": 4115173,
    "SBRAD": 4171683,
    "STACH": 4007310,
}

EPS = 1e-9


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mappings(path):
    with Path(path).open(
        newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.reader(f, strict=True)
        header = [v.strip() for v in next(reader)]
        named = [v for v in header if v]

        require(
            len(named) == len(set(named)),
            f"Duplicate headers: {path}",
        )

        cols = [
            i for i, k in enumerate(header)
            if k in {f"id{j}" for j in range(1, 6)}
        ]

        require(
            "Acronym" in header and len(cols) >= 4,
            f"Mapping schema: {path}",
        )

        code_col = header.index("Acronym")
        result = {}
        padded = overflow = blank = 0

        for row in reader:
            # Normalize only empty trailing fields.
            if len(row) > len(header):
                require(
                    not any(
                        v.strip()
                        for v in row[len(header):]
                    ),
                    f"Nonempty overflow: {path}:{reader.line_num}",
                )

                overflow += 1
                row = row[:len(header)]

            elif len(row) < len(header):
                padded += 1
                row += [""] * (len(header) - len(row))

            code = row[code_col].strip()

            values = [
                row[i].strip()
                for i in cols if row[i].strip()
            ]

            if not code:
                require(
                    not values,
                    f"Mapped IDs without acronym: {path}:{reader.line_num}",
                )
                blank += 1
                continue

            items = set()

            for value in values:
                require(
                    value.isascii()
                    and value.isdecimal()
                    and int(value) > 0,
                    f"Invalid concept ID: {path}:{reader.line_num}: {value!r}",
                )

                items.add(int(value))

            result.setdefault(code, set()).update(items)

    print(
        "PASS | Mapping CSV", Path(path).name,
        "acronyms", len(result),
        "extra empty fields", overflow,
        "short rows", padded,
        "blank acronym rows", blank,
    )

    return result


def parse_pairs(value):
    rows = ast.literal_eval(value)

    require(
        isinstance(rows, (list, tuple)),
        "Expected label list",
    )

    result = {}

    for key, value in rows:
        k = int(key)
        v = float(value)

        require(
            np.isfinite(v) and 0 <= v <= 100,
            "Invalid certainty",
        )

        result[k] = max(result.get(k, 0.), v)

    return result


def ge_labels(path, ids):
    index = {int(v): i for i, v in enumerate(ids)}

    available = np.zeros(len(ids), dtype=bool)
    scores = np.zeros((len(ids), len(ENDPOINTS)))
    seen = set()

    with Path(path).open(
        newline="", encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "ecg_id",
            "statements_ext",
            "statements_ext_snomed",
        }

        require(
            required.issubset(reader.fieldnames),
            "12SL table schema",
        )

        for row in reader:
            ecg = int(row["ecg_id"])

            if ecg not in index:
                continue

            require(ecg not in seen, "Duplicate 12SL ECG")
            seen.add(ecg)

            i = index[ecg]
            native = row["statements_ext"].strip()
            mapped = row["statements_ext_snomed"].strip()

            if not native or not mapped:
                continue

            if not ast.literal_eval(native):
                continue

            labels = parse_pairs(mapped)

            if not labels:
                continue

            scores[i] = [
                labels.get(c, 0.)
                for c in ENDPOINTS.values()
            ]

            available[i] = True

    return available, scores


def cutoff(scores, allowed):
    neg = np.sort(scores)[::-1]
    n = len(neg)

    require(
        n > 0 and 0 <= allowed <= n,
        "Negative threshold support",
    )

    if allowed == n:
        return -np.inf

    t = np.nextafter(neg[allowed], np.inf)

    require(
        (neg >= t).sum() <= allowed,
        "Tied threshold",
    )

    return t


def statistics(y, d):
    tp = (y & d).sum(axis=0)
    fp = (~y & d).sum(axis=0)
    fn = (y & ~d).sum(axis=0)
    tn = (~y & ~d).sum(axis=0)

    sens = tp / (tp + fn)
    spec = tn / (tn + fp)

    ppv = np.divide(
        tp, tp + fp,
        out=np.full(len(tp), np.nan),
        where=tp + fp > 0,
    )

    return np.stack(
        [tp, fn, fp, tn, sens, spec, ppv],
        axis=1,
    )


def bootstrap(y, ge, tcg, patients, out):
    _, idx = np.unique(
        patients, return_inverse=True
    )
    n = idx.max() + 1

    # Patient-level counts and paired differences.
    x = np.stack([
        y,
        ~y,
        y * (tcg.astype(int) - ge),
        ~y * (ge.astype(int) - tcg),
    ], axis=1)

    totals = np.zeros(
        (n, 4, y.shape[1]), dtype=np.float64
    )

    np.add.at(totals, idx, x)

    def estimate(s):
        require(
            np.all(s[..., :2, :] > 0),
            "Empty bootstrap endpoint",
        )

        return np.stack([
            s[..., 2, :] / s[..., 0, :],
            s[..., 3, :] / s[..., 1, :],
        ], axis=-2).mean(axis=-1)

    point = estimate(totals.sum(0))
    rng = np.random.default_rng(20270102)
    draws = []

    for _ in range(50):
        w = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(100)
        ])

        s = (
            w @ totals.reshape(n, -1)
        ).reshape(100, 4, -1)

        draws.append(estimate(s))

    draws = np.concatenate(draws)
    se = draws.std(0, ddof=1)

    v = np.divide(
        draws - point, se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    critical = np.quantile(
        np.abs(v).max(axis=1), .95
    )

    lo = point - critical * se
    hi = point + critical * se

    print("\n=== PAIRED MACRO DIFFERENCES | TCG MINUS 12SL ===")

    for j, metric in enumerate(
        ("sensitivity", "specificity")
    ):
        print(
            metric,
            *np.round([point[j], lo[j], hi[j]], 6)
        )

    np.savez_compressed(
        out / "bootstrap.npz",
        point=point,
        lower=lo,
        upper=hi,
        draws=draws,
    )


def tests():
    x = np.array([.9, .9, .5, .1])

    require(
        (x >= cutoff(x, 1)).sum() == 0,
        "Tied cutoff regression",
    )
    require(
        (x >= cutoff(x, 4)).sum() == 4,
        "All negative allowance",
    )
    require(
        parse_pairs(
            "[(12, 35), (12, 100), (13, 50)]"
        ) == {12: 100., 13: 50.},
        "Certainty parser",
    )

    y = np.array([[True], [True], [False], [False]])
    d = np.array([[True], [False], [True], [False]])

    np.testing.assert_allclose(
        statistics(y, d)[0],
        [1, 1, 1, 1, .5, .5, .5],
    )

    print(
        "PASS | Certainty parsing, tied thresholds "
        "and confusion counts"
    )


def main():
    source, cal, out, labels, pm, gm = map(
        Path, sys.argv[1:7]
    )

    paths = [
        source / "candidate_manifest.json",
        source / "candidate_scores.npz",
        cal / "crossfit.npz",
        cal / "manifest.json",
        labels, pm, gm,
    ]

    hashes = {str(p): digest(p) for p in paths}
    manifest = json.loads(paths[0].read_text())

    require(
        manifest["prediction_sha256"] == hashes[str(paths[1])],
        "H5 archive hash",
    )

    with np.load(paths[1], allow_pickle=False) as f:
        h = {
            k: f[k] for k in (
                "ecg_id", "patient_id", "target",
                "codes", "keep", "arms",
                "candidate5_scores",
            )
        }

    with np.load(paths[2], allow_pickle=False) as f:
        c = {
            k: f[k] for k in (
                "ecg_id", "patient_id", "target",
                "codes", "keep", "arms", "methods",
                "fold", "scores", "params",
                "decisions", "cv_thresholds", "rates",
            )
        }

    for k in (
        "ecg_id", "patient_id", "target", "codes", "arms"
    ):
        np.testing.assert_array_equal(h[k], c[k])

    np.testing.assert_array_equal(
        c["arms"], ["original", "real", "permuted"]
    )
    np.testing.assert_array_equal(
        c["methods"], ["raw", "offset", "adaptive"]
    )
    np.testing.assert_allclose(
        c["rates"], [.1, .02], atol=0, rtol=0
    )
    np.testing.assert_array_equal(
        h["candidate5_scores"], c["scores"][:, 0]
    )

    ids = c["ecg_id"]
    patient = c["patient_id"]
    codes = c["codes"].astype(str)

    require(
        len(np.unique(ids)) == 2173
        and len(np.unique(patient)) == 1881
        and len(codes) == 71,
        "Cohort",
    )
    require(
        c["target"].shape == (2173, 71)
        and np.isin(c["target"], [0, 1]).all(),
        "Targets",
    )

    support = c["keep"]

    if (
        support.shape == (71,)
        and np.isin(support, [0, 1]).all()
    ):
        support = np.flatnonzero(support)

    require(len(support) == 35, "Support")

    j = np.array([
        np.flatnonzero(codes == k).item()
        for k in ENDPOINTS
    ])

    require(
        np.isin(j, support).all(),
        "Endpoint outside frozen support",
    )

    jkeep = np.array([
        np.flatnonzero(support == k).item()
        for k in j
    ])

    # Reproduce the original patient-disjoint partition.
    fold = c["fold"]
    unique, inv = np.unique(
        patient, return_inverse=True
    )
    m = np.empty(len(unique), dtype=int)

    m[np.random.default_rng(20261231).permutation(len(unique))] = (
        np.arange(len(unique)) % 5
    )

    np.testing.assert_array_equal(fold, m[inv])

    pr = c["scores"][1, 0]
    latent = logit(np.clip(pr, EPS, 1 - EPS))

    for f in range(5):
        te = fold == f
        ab = c["params"][1, 0, f]

        replay = expit(
            ab[:, 0] + ab[:, 1] * latent[te]
        )

        np.testing.assert_allclose(
            replay,
            c["scores"][1, 1, te],
            atol=1e-12,
            rtol=1e-12,
        )

        for t in range(2):
            dec = (
                replay[:, support]
                >= c["cv_thresholds"][1, 1, t, f]
            )

            np.testing.assert_array_equal(
                dec,
                c["decisions"][1, 1, t, te],
            )

    print(
        "PASS | H5 and U11-A prediction, "
        "calibration and threshold replay"
    )

    ptb = mappings(pm)
    ge = mappings(gm)
    ge_all = set().union(*ge.values())

    print("\n=== FROZEN NATIVE ENDPOINT CROSSWALK ===")

    for code, concept in ENDPOINTS.items():
        require(
            concept in ptb.get(code, set())
            and concept in ge_all,
            f"Official mapping mismatch: {code}",
        )

        aliases = [
            k for k, v in ge.items()
            if concept in v
        ]

        print(
            code, concept,
            "| mapped 12SL statements",
            ",".join(aliases),
        )

    with (out / "mapping_inventory.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "code", "mapped_ids",
            "shared_direct_ids", "primary",
        ])

        for code in codes:
            v = ptb.get(code, set())

            w.writerow([
                code,
                "|".join(map(str, sorted(v))),
                "|".join(map(str, sorted(v & ge_all))),
                code in ENDPOINTS,
            ])

    valid, certainty = ge_labels(labels, ids)
    require(valid.sum() > 0, "No usable 12SL rows")

    print(
        "\nCommon cohort",
        valid.sum(), "/", len(ids),
        "patients", len(np.unique(patient[valid])),
    )

    y = c["target"][valid][:, j].astype(bool)
    yp = c["target"][:, j].astype(bool)
    raw = pr[:, j]

    ge_def = certainty == 100
    ge_any = certainty > 0

    matched = np.zeros_like(ge_def)
    cuts = np.empty((5, len(j)))

    # Estimate the comparator's false-positive rate using
    # four patient groups; evaluate on the remaining group.
    for f in range(5):
        tr = (fold != f) & valid
        te = (fold == f) & valid

        require(
            set(patient[tr]).isdisjoint(patient[te]),
            "Patient overlap",
        )

        for k in range(len(j)):
            neg = tr & ~yp[:, k]
            allowed = int(ge_def[neg, k].sum())

            cuts[f, k] = cutoff(
                raw[neg, k], allowed
            )

            matched[te, k] = (
                raw[te, k] >= cuts[f, k]
            )

    ge_def = ge_def[valid]
    ge_any = ge_any[valid]
    matched = matched[valid]

    arms = {
        "12SL_definite": ge_def,
        "12SL_any_certainty": ge_any,
        "TCG_matched_FPR": matched,
        "TCG_s90": c["decisions"][1, 1, 0][valid][:, jkeep],
        "TCG_s98": c["decisions"][1, 1, 1][valid][:, jkeep],
    }

    require(
        np.all(y.sum(0) > 0)
        and np.all((~y).sum(0) > 0),
        "Empty evaluation endpoint",
    )

    with (out / "operating_points.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)

        w.writerow([
            "model", "code", "TP", "FN", "FP", "TN",
            "sensitivity", "specificity", "PPV",
        ])

        for name, d in arms.items():
            stats = statistics(y, d)

            for k, code in enumerate(ENDPOINTS):
                w.writerow([name, code, *stats[k]])

    a = statistics(y, ge_def)
    b = statistics(y, matched)

    with (out / "native_comparison.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)

        w.writerow([
            "code", "positive", "positive_patients",
            "missing_positive", "TCG_AUROC", "TCG_AP",
            "GE_sens", "GE_spec",
            "TCG_sens", "TCG_spec", "GE_uncertain",
        ])

        print("\n=== MATCHED NATIVE COMPARISON ===")

        for k, code in enumerate(ENDPOINTS):
            auc = roc_auc_score(
                y[:, k], raw[valid, k]
            )
            ap = average_precision_score(
                y[:, k], raw[valid, k]
            )

            row = [
                code,
                int(y[:, k].sum()),
                len(np.unique(patient[valid][y[:, k]])),
                int(yp[~valid, k].sum()),
                auc,
                ap,
                *a[k, 4:6],
                *b[k, 4:6],
                int((ge_any[:, k] & ~ge_def[:, k]).sum()),
            ]

            w.writerow(row)

            print(
                code, "positive", row[1],
                "AUC/AP", round(auc, 4), round(ap, 4),
                "GE sens/spec", *np.round(a[k, 4:6], 4),
                "TCG sens/spec", *np.round(b[k, 4:6], 4),
            )

    print("\n=== MACRO OPERATING POINTS ===")

    for name, d in arms.items():
        print(
            name, "sensitivity/specificity",
            *np.round(
                statistics(y, d)[:, 4:6].mean(0), 6
            ),
        )

    bootstrap(
        y, ge_def, matched, patient[valid], out
    )

    np.savez_compressed(
        out / "paired_predictions.npz",
        ecg_id=ids[valid],
        patient_id=patient[valid],
        codes=list(ENDPOINTS),
        target=y,
        raw_score=raw[valid],
        calibrated_score=c["scores"][1, 1][valid][:, j],
        certainty=certainty[valid],
        ge_definite=ge_def,
        ge_any=ge_any,
        tcg_matched=matched,
        fold=fold[valid],
        cuts=cuts,
    )

    require(
        hashes == {p: digest(p) for p in hashes},
        "Input modified",
    )

    (out / "manifest.json").write_text(
        json.dumps({
            "status": "development_comparator_screen",
            "inputs": hashes,
            "concept_ids": ENDPOINTS,
            "output_sha256": digest(
                out / "paired_predictions.npz"
            ),
            "reference": "PTB-XL native annotation",
            "comparator": "PTB-XL+ 12SL ontology-mapped statements",
            "bootstrap": "fixed out-of-fold decisions, patient clusters",
        }, indent=2) + "\n"
    )

    print("PASS | Frozen native labels, patient grouping and matched comparison")
    print("PASS | No model fitting or held-out fold evaluation")
    print("DONE |", out)


if __name__ == "__main__":
    tests()

    if len(sys.argv) > 1:
        main()
