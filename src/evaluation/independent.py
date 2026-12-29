"""Read-only V2 verification and controlled stress evaluation. See docs/EVALUATION_PROTOCOL.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.anomaly_v2.frozen_config import load_frozen, sha256_file
from src.optimization.splits import VALIDATION_MACHINES
from src.persistence.investigation_store import SAFETY

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/anomaly_v2"
SEED = 19017
DURATIONS = (1, 3, 10, 30)


def classify(scores, challenger=False):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not len(scores) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected finite, calibrated scores")
    hits = scores >= .99
    width = 5 if challenger else 3
    votes = np.convolve(hits.astype(int), np.ones(width, dtype=int))[:len(scores)]
    return (hits & (votes >= 3)) | (scores == 1)


def episodes(mask, other):
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return len(starts), sum(bool(other[i:j+1].any()) for i, j in zip(starts, ends))


def measure(labels, scores, predicted):
    if not len(labels) or len(labels) != len(scores) or len(labels) != len(predicted):
        raise ValueError("Unaligned measurements")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Expected binary labels and predictions")
    y, p = np.asarray(labels, bool), np.asarray(predicted, bool)
    n = int(y.sum())
    negatives = len(y) - n
    if not n or not negatives:
        raise ValueError("Both classes required for ROC AUC")
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    events, found = episodes(y, p)
    alerts, matched = episodes(p, y)
    return dict(observations=len(y), positives=n, tp=tp, fp=fp,
                precision=tp/max(1, tp+fp), recall=tp/n, f1=2*tp/(n+tp+fp),
                roc_auc=float((rankdata(scores)[y].sum()-n*(n+1)/2)/(n*negatives)),
                fpr=fp/negatives, events=events, detected=found, event_recall=found/events,
                alerts=alerts, false_alerts=alerts-matched)


def aggregate(rows):
    keys = ["precision", "recall", "f1", "roc_auc", "fpr", "event_recall"]
    macro = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    total = {k: sum(r[k] for r in rows) for k in
             ("observations", "positives", "tp", "fp", "events", "detected", "alerts", "false_alerts")}
    total["recall"] = total["tp"]/total["positives"]
    total["fpr"] = total["fp"]/(total["observations"]-total["positives"])
    total["event_recall"] = total["detected"]/total["events"]
    return {"macro": macro, "total": total, "machines": rows}


def audit(path, machines, *, validation=False):
    frame = pd.read_parquet(path)
    if set(frame.machine) != set(machines):
        raise ValueError("Unexpected machines")
    champion, candidate = [], []
    for machine in machines:
        group = frame[frame.machine == machine]
        raw = np.loadtxt(ROOT / "data/raw/smd/test_label" / f"{machine}.txt")
        if not np.array_equal(group.time_step, np.arange(30, len(raw))):
            raise ValueError(f"Step mismatch for {machine}")
        y = raw[30:]
        if not np.array_equal(y, group.actual_anomaly):
            raise ValueError(f"Label mismatch for {machine}")
        scores = group.ensemble_score.to_numpy()
        if not validation:
            components = group[["isolation_forest_score", "autoencoder_score", "lstm_score"]]
            if not np.allclose(components.to_numpy().mean(axis=1), scores, atol=1e-12, rtol=0):
                raise ValueError("Component mismatch")
        predicted = classify(scores)
        if not np.array_equal(predicted, group.prediction):
            raise ValueError(f"Prediction mismatch for {machine}")
        champion.append(dict(machine=machine, **measure(y, scores, predicted)))
        if validation:
            candidate.append(dict(machine=machine, **measure(y, scores, classify(scores, True))))
    result = {"source_sha256": sha256_file(path), "champion": aggregate(champion)}
    if validation:
        result["challenger"] = aggregate(candidate)
    return result


def challenge(machines):
    import torch
    from src.anomaly_v2.evaluate_heldout import batch_predict
    from src.anomaly_v2.runtime_detector import RuntimeEnsembleDetector
    from src.ingestion.smd_loader import SMDLoader

    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    results = {str(d): dict(trials=0, clean=0, detected=0, additional=0) for d in DURATIONS}
    for machine in machines:
        detector = RuntimeEnsembleDetector(machine)
        reference, _, _ = SMDLoader(machine).load()
        std = reference.std(ddof=0).to_numpy()
        varying = np.flatnonzero(std > 1e-6)
        for duration in DURATIONS:
            row = results[str(duration)]
            for _ in range(10):
                start = int(rng.integers(len(reference)-159))
                block = reference.iloc[start:start+160].copy()
                cols = rng.choice(varying, size=4, replace=False)
                def hit(window):
                    detector.reset()
                    _, flags, _ = batch_predict(detector, window)
                    index = 100 - detector.sequence_length
                    return bool(flags[index:index+duration].any())
                clean = hit(block)
                block.iloc[100:100+duration, cols] += 8 * std[cols]
                detected = hit(block)
                row["trials"] += 1
                row["clean"] += int(clean)
                row["detected"] += int(detected)
                row["additional"] += int(detected and not clean)
    return results


def main():
    config = load_frozen()
    machines = config["reserved_test_machines"]
    gate_path = REPORTS / "heldout/deployment_acceptance.json"
    gate = json.loads(gate_path.read_text())
    held = audit(REPORTS / "heldout/heldout_predictions.parquet", machines)
    for key, check in gate["checks"].items():
        if key == "p95_latency_ms":
            continue  # Timing cannot be reconstructed from the stored predictions.
        group, metric = key.split("_", 1)
        actual = held["champion"]["macro" if group == "macro" else "total"][metric]
        if abs(actual - check["actual"]) > 1e-10:
            raise ValueError(f"Gate mismatch for {key}")
    validation = audit(REPORTS / "ensemble/champion_validation_predictions.parquet",
                       VALIDATION_MACHINES, validation=True)
    result = dict(config_id=config["config_id"], seed=SEED, heldout=held, validation=validation,
                  original_gate_sha256=sha256_file(gate_path), stress=challenge(machines),
                  external_validation=False, candidate_promoted=False, **SAFETY)
    folder = ROOT / "reports/phase19"
    folder.mkdir(exist_ok=True)
    output = folder / "audit.json"
    temp = folder / "audit.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(output)
    print(output)
    print(held["champion"]["total"])
    print({k: validation[k]["macro"] for k in ("champion", "challenger")})
    print(result["stress"])


if __name__ == "__main__":
    main()
