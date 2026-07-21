import torch
from torch.utils.data import Dataset


class TimeDataset(Dataset):
    """Sliding-window dataset from the official GDN implementation."""

    def __init__(self, raw_data, edge_index, mode="train", config=None):
        self.raw_data = raw_data
        self.config = config
        self.edge_index = edge_index
        self.mode = mode

        data = torch.tensor(raw_data[:-1]).double()
        labels = torch.tensor(raw_data[-1]).double()
        self.x, self.y, self.labels = self.process(data, labels)

    def __len__(self):
        return len(self.x)

    def process(self, data, labels):
        x_arr, y_arr, labels_arr = [], [], []
        slide_win = self.config["slide_win"]
        slide_stride = self.config["slide_stride"]
        total_time_len = data.shape[1]
        indices = (
            range(slide_win, total_time_len, slide_stride)
            if self.mode == "train"
            else range(slide_win, total_time_len)
        )

        for index in indices:
            x_arr.append(data[:, index - slide_win : index])
            y_arr.append(data[:, index])
            labels_arr.append(labels[index])

        return (
            torch.stack(x_arr).contiguous(),
            torch.stack(y_arr).contiguous(),
            torch.stack(labels_arr).contiguous(),
        )

    def __getitem__(self, index):
        return (
            self.x[index].double(),
            self.y[index].double(),
            self.labels[index].double(),
            self.edge_index.long(),
        )
