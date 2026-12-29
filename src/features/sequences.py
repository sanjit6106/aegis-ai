import numpy as np
import torch

from torch.utils.data import Dataset


class SequenceDataset(Dataset):

    def __init__(self, data, sequence_length=30):

        self.data = torch.as_tensor(
            np.asarray(data),
            dtype=torch.float32
        )

        self.sequence_length = sequence_length

        if len(self.data) <= sequence_length:
            raise ValueError("Insufficient sequence data")

    def __len__(self):

        return len(self.data) - self.sequence_length

    def __getitem__(self, index):

        end = index + self.sequence_length

        sequence = self.data[index:end]

        target = self.data[end]

        return sequence, target
