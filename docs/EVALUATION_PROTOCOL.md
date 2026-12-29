# Phase 19 evaluation protocol

Freeze V2 configuration 3365. Never select a threshold from the five held-out
machines. Keep deployment, early prediction and automatic remediation disabled.

1. Audit saved held-out ensemble outputs against the original label files. Check
   row alignment, components, alert-policy parity and gate metrics with separate
   calculations. Count contiguous positive segments as incidents, including
   a detection anywhere inside a segment. Report the number of distinct alert
   episodes that do not overlap any segment. No point adjustment.
2. Compare a single offline challenger with the stored champion on the five
   validation machines only. The challenger requires the current step and at
   least two of the preceding four to exceed or equal 0.99. A score of 1 still
   alerts immediately. No grid search. Report macro F1, precision, recall,
   event recall and false-positive rate. Never promote from this comparison.
3. Challenge each deployed-format experimental bundle with paired windows
   from its historical training reference. Select 40 windows of 160 steps
   per machine with NumPy seed 19017. For each window choose four varying
   channels, add a positive eight-standard-deviation shift for 1, 3, 10 or 30
   observations starting at step 100, and score both clean and altered windows.
   Count detection within the intervention, clean-window background alerts
   and additional detections where the clean control had no alert. Disable
   state carryover between windows. No retraining or label-based tuning.

These are an independent calculation and a new controlled challenge. All 28
local SMD machines have already participated in development, validation or
testing. The challenge reuses historical samples and supplies synthetic labels.
Neither exercise establishes generalization to a new fleet. A future external
test needs separately collected, labelled telemetry with a compatible schema.
