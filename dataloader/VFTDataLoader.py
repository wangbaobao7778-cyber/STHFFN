import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class DualModalityDataset(Dataset):
    def __init__(self, oxy_data, dxy_data, labels):
        if isinstance(oxy_data, np.ndarray):
            self.oxy_data = torch.from_numpy(oxy_data).float()
        else:
            self.oxy_data = oxy_data.float()

        if isinstance(dxy_data, np.ndarray):
            self.dxy_data = torch.from_numpy(dxy_data).float()
        else:
            self.dxy_data = dxy_data.float()

        if isinstance(labels, np.ndarray):
            self.labels = torch.from_numpy(labels).long()
        else:
            self.labels = labels.long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.oxy_data[idx], self.dxy_data[idx], self.labels[idx]


def augment_data_odd_even(oxy, dxy, label):
    T = oxy.shape[1]
    if T % 2 != 0:
        oxy = oxy[:, :-1, ...]
        dxy = dxy[:, :-1, ...]

    oxy_even = oxy[:, 0::2, ...]
    dxy_even = dxy[:, 0::2, ...]

    oxy_odd = oxy[:, 1::2, ...]
    dxy_odd = dxy[:, 1::2, ...]

    oxy_aug = np.concatenate((oxy_even, oxy_odd), axis=0)
    dxy_aug = np.concatenate((dxy_even, dxy_odd), axis=0)

    label_aug = np.concatenate((label, label), axis=0)

    return oxy_aug, dxy_aug, label_aug


def load_raw_data(args):
    data_path = args.data_path

    f_adhd_oxy = os.path.join(data_path, 'ADHD_grid_oxy.npy')
    f_adhd_dxy = os.path.join(data_path, 'ADHD_grid_dxy.npy')
    f_hc_oxy = os.path.join(data_path, 'HC_grid_oxy.npy')
    f_hc_dxy = os.path.join(data_path, 'HC_grid_dxy.npy')

    adhd_oxy = np.load(f_adhd_oxy)
    adhd_dxy = np.load(f_adhd_dxy)
    adhd_labels = np.zeros(len(adhd_oxy))

    hc_oxy = np.load(f_hc_oxy)
    hc_dxy = np.load(f_hc_dxy)
    hc_labels = np.ones(len(hc_oxy))

    X_oxy = np.concatenate((adhd_oxy, hc_oxy), axis=0)
    X_dxy = np.concatenate((adhd_dxy, hc_dxy), axis=0)
    y = np.concatenate((adhd_labels, hc_labels), axis=0)

    X_oxy = np.delete(X_oxy, 0, axis=1)
    X_dxy = np.delete(X_dxy, 0, axis=1)

    print(f"Raw Data Loaded. Shape: {X_oxy.shape}, Labels: {y.shape}")

    return X_oxy, X_dxy, y