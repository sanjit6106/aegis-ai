from collections import deque

import numpy as np
import pandas as pd


class TelemetryBuffer:

    def __init__(
        self,
        columns,
        max_size=120
    ):

        self.columns = list(columns)
        self.max_size = max_size

        self.buffer = deque(
            maxlen=max_size
        )

        self.steps = deque(
            maxlen=max_size
        )

    def append(self, time_step, observation):

        values = np.asarray(
            observation,
            dtype=float
        )

        if values.shape != (len(self.columns),):
            raise ValueError(
                "Telemetry feature count mismatch"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite telemetry values"
            )

        if self.steps:

            if time_step != self.steps[-1] + 1:
                raise ValueError(
                    "Non-consecutive telemetry step"
                )

        self.buffer.append(values.copy())

        self.steps.append(int(time_step))

    def ready(self, minimum=30):

        return len(self.buffer) >= minimum

    def dataframe(self):

        return pd.DataFrame(
            list(self.buffer),
            columns=self.columns,
            index=list(self.steps)
        )

    def latest(self):

        if not self.buffer:
            raise ValueError("Empty telemetry buffer")

        return self.dataframe().iloc[[-1]]

    def __len__(self):

        return len(self.buffer)
