# V2 evaluation and release decision

**Decision — retain experimental configuration 3365 with no promotion.**
Of the ten frozen deployment checks, only inference latency passed. No
threshold, weight, trained artifact or evaluation label changed. Early
prediction remains disabled after a separate failed benchmark.

## What was independently checked

The [protocol](EVALUATION_PROTOCOL.md) fixes the comparison and stress
conditions. A second implementation joined 133,373 stored scores to the
original labels by machine and time step after the 30-step warm-up. It checked
the equal-weight fusion, reconstructed the persistence rule using convolution,
calculated ROC AUC from tied ranks and counted contiguous episodes. All nine
non-latency gate metrics agreed with the original results within 1e-10.
The original P95 of 5.53 ms was not remeasured by the audit.

| Machine | Observations | Precision | Recall | Labelled events found | Unmatched alert episodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| machine-1-8 | 23,669 | 36.99% | 16.78% | 5 / 20 | 28 / 34 |
| machine-2-9 | 28,692 | 50.72% | 20.11% | 3 / 10 | 27 / 33 |
| machine-3-9 | 28,683 | 20.05% | 29.37% | 2 / 4 | 202 / 206 |
| machine-3-10 | 23,663 | 38.11% | 77.27% | 4 / 13 | 146 / 150 |
| machine-3-11 | 28,666 | 4.23% | 25.25% | 2 / 3 | 18 / 22 |

The detector flagged 1,429 of 4,066 positive observations and produced 3,362
false positive observations. It found 16 of 50 events. Of 445 contiguous alert
episodes, 421 had no overlap with a labelled event. These are raw alert episodes
before the incident manager's five-step recovery rule. On machine-3-10 the
high point recall coexists with nine missed events. Long events can dominate
point-level metrics.

## Alternative alert policy

The comparison used only the existing five validation machines. The challenger
requires a current threshold crossing and at least three crossings in the
trailing five observations. Both policies retain immediate severe alerts.

| Macro metric | Frozen rule | Challenger |
| --- | ---: | ---: |
| Precision | 90.74% | 85.39% |
| Recall | 42.99% | 44.06% |
| F1 | 52.26% | 52.24% |
| Event recall | 45.00% | 45.00% |
| False positive rate | 0.109% | 0.168% |

The extra detections did not improve event recall. The alternative also
increased false positives. It remains confined to evaluation code.

## Controlled intervention results

| Shift duration in observations | Interventions detected | Matched controls alerting |
| ---: | ---: | ---: |
| 1 | 0 / 50 | 0 / 50 |
| 3 | 9 / 50 | 0 / 50 |
| 10 | 8 / 50 | 0 / 50 |
| 30 | 8 / 50 | 0 / 50 |

Only 25 of 200 injected shifts were detected within the intervention. The
reference windows come from training histories. Controls are unmodified
windows without independently verified normal labels. The intervention can
exceed the original feature range. These results measure sensitivity to a
specific synthetic perturbation. They cannot estimate field recall.

## Reproduce

With the original SMD files, model artifacts, frozen gate and saved prediction
Parquets present, run `.venv/bin/python -m src.evaluation.independent`.
It writes only reports/phase19/audit.json. The [recorded results](phase19.json)
contain per-machine metrics and input hashes. All local SMD machines have been
used previously. A generalization claim requires independently labelled
telemetry from a new period or fleet with verified feature compatibility.
