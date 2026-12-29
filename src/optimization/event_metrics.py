import numpy as np


def evaluate_events(
    metadata,
    predictions,
    onset_registry,
    horizon=10
):

    frame = metadata.copy()

    frame["prediction"] = predictions

    eligible_events = 0
    detected_events = 0

    lead_times = []

    alert_episodes = 0
    matched_episodes = 0

    for machine, group in frame.groupby("machine"):

        group = group.sort_values("time_step")

        steps = group["time_step"].to_numpy()

        alerts = group.loc[
            group["prediction"] == 1,
            "time_step"
        ].to_numpy()

        onsets = onset_registry.get(
            machine,
            []
        )

        eligible_onsets = []

        for onset in onsets:

            eligible = steps[
                (steps >= onset - horizon)
                & (steps < onset)
            ]

            if len(eligible) == 0:
                continue

            eligible_events += 1

            eligible_onsets.append(onset)

            early_alerts = alerts[
                (alerts >= onset - horizon)
                & (alerts < onset)
            ]

            if len(early_alerts):

                detected_events += 1

                lead_times.append(
                    int(onset - early_alerts.min())
                )

        if len(alerts):

            boundaries = np.where(
                np.diff(alerts) > 1
            )[0] + 1

            episodes = np.split(
                alerts,
                boundaries
            )

            for episode in episodes:

                alert_episodes += 1

                matched = any(

                    np.any(
                        (episode >= onset - horizon)
                        & (episode < onset)
                    )

                    for onset in eligible_onsets
                )

                matched_episodes += int(matched)

    return {

        "eligible_incidents": eligible_events,

        "predicted_incidents": detected_events,

        "missed_incidents": (
            eligible_events - detected_events
        ),

        "event_recall": (
            detected_events / eligible_events
            if eligible_events else 0.0
        ),

        "alert_episodes": alert_episodes,

        "matched_alert_episodes": matched_episodes,

        "false_alert_episodes": (
            alert_episodes - matched_episodes
        ),

        "episode_precision": (
            matched_episodes / alert_episodes
            if alert_episodes else 0.0
        ),

        "mean_lead_time": (
            float(np.mean(lead_times))
            if lead_times else None
        ),

        "median_lead_time": (
            float(np.median(lead_times))
            if lead_times else None
        ),

        "maximum_lead_time": (
            max(lead_times)
            if lead_times else None
        )
    }
