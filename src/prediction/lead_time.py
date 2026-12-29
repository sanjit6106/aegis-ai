import numpy as np


def evaluate_lead_time(
    metadata,
    predictions,
    onsets,
    horizon=10
):

    steps = metadata["time_step"].to_numpy()

    alerts = steps[
        np.asarray(predictions) == 1
    ]

    lead_times = []
    eligible_events = 0

    for onset in onsets:

        eligible = steps[
            (steps >= onset - horizon)
            & (steps < onset)
        ]

        if len(eligible) == 0:
            continue

        eligible_events += 1

        warnings = alerts[
            (alerts >= onset - horizon)
            & (alerts < onset)
        ]

        if len(warnings) > 0:

            lead_times.append(
                int(onset - warnings.min())
            )

    detected = len(lead_times)

    return {
        "eligible_incidents": eligible_events,
        "predicted_incidents": detected,
        "missed_incidents": (
            eligible_events - detected
        ),
        "event_recall": (
            detected / max(eligible_events, 1)
        ),
        "mean_lead_time": (
            float(np.mean(lead_times))
            if lead_times else 0.0
        ),
        "median_lead_time": (
            float(np.median(lead_times))
            if lead_times else 0.0
        ),
        "maximum_lead_time": (
            max(lead_times)
            if lead_times else 0
        )
    }
