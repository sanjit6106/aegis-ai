import numpy as np
import torch

from torch.utils.data import Dataset


class ReconstructionDataset(Dataset):

    def __init__(self, data):

        data = np.asarray(
            data,
            dtype=np.float32
        )

        if data.ndim != 2 or len(data) == 0:

            raise ValueError("Invalid dataset")

        self.data = torch.from_numpy(
            np.ascontiguousarray(data)
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        observation = self.data[index]

        return observation, observation


class ForecastDataset(Dataset):

    def __init__(
        self,
        data,
        sequence_length=30
    ):

        data = np.asarray(
            data,
            dtype=np.float32
        )

        if sequence_length < 1:

            raise ValueError(
                "Invalid sequence length"
            )

        if data.ndim != 2:

            raise ValueError("Expected 2D data")

        if len(data) <= sequence_length:

            raise ValueError(
                "Insufficient sequence data"
            )

        self.data = torch.from_numpy(
            np.ascontiguousarray(data)
        )

        self.sequence_length = sequence_length

    def __len__(self):

        return (
            len(self.data)
            - self.sequence_length
        )

    def __getitem__(self, index):

        end = index + self.sequence_length

        sequence = self.data[index:end]

        target = self.data[end]

        return sequence, target
