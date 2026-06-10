import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset
import zarr


class BaseWeatherZarrDataset(Dataset):
    start_date = np.datetime64("1959-01-01T00:00:00.000000000")
    time_step = np.timedelta64(6, "h")
    stats_file = "./dataset/weather/weather_stats.json"

    variables = ()
    level_selection = {
        "geopotential": 7,
        "temperature": 10,
    }

    split_dates = {
        "train": ("2006-01-01T00:00", "2015-12-31T23:59"),
        "val": ("2016-01-01T00:00", "2016-12-31T23:59"),
        "test": ("2017-01-01T00:00", "2018-12-31T23:59"),
    }

    def __init__(
        self,
        root_path,
        sequence_length,
        pred_len,
        flag="train",
        scale=True,
        **_,
    ):
        super().__init__()
        self.root_path = root_path
        self.sequence_length = sequence_length
        self.pred_len = pred_len
        self.flag = flag
        self.scale = scale

        self.store = None
        self._opened = False
        self.mean_dict = {}
        self.std_dict = {}

        self._init_metadata()
        if self.scale:
            if self.flag == "train":
                self._prepare_train_stats()
            else:
                self._load_stats()

    def _init_metadata(self):
        meta_store = zarr.open(self.root_path, mode="r")
        total_timesteps = meta_store[self.variables[0]].shape[0]
        time_array = self.start_date + np.arange(total_timesteps) * self.time_step

        split_name = self.flag if self.flag in self.split_dates else "test"
        start, end = self.split_dates[split_name]
        mask = (time_array >= np.datetime64(start)) & (time_array <= np.datetime64(end))
        self.indices = np.arange(total_timesteps)[mask]
        if len(self.indices) == 0:
            raise ValueError(f"No weather data found for split={self.flag}.")

        self.valid_indices = [
            i for i in range(len(self.indices))
            if i + self.sequence_length <= len(self.indices)
        ]

    def init_zarr(self):
        if not self._opened:
            self.store = zarr.open(self.root_path, mode="r")
            self._opened = True

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        if not self._opened:
            self.init_zarr()

        start_idx = self.valid_indices[idx]
        end_idx = start_idx + self.sequence_length
        real_start = self.indices[start_idx]
        real_end = self.indices[end_idx - 1] + 1

        frames = []
        for var in self.variables:
            arr = self.store[var]
            if var in self.level_selection:
                data = arr[real_start:real_end, self.level_selection[var], :, :]
            else:
                data = arr[real_start:real_end, :, :]

            tensor = torch.from_numpy(data)
            if self.scale:
                std = self.std_dict.get(var, 1.0) or 1e-6
                tensor = (tensor - self.mean_dict.get(var, 0.0)) / std
            frames.append(tensor.transpose(-2, -1))

        data = torch.stack(frames, dim=0)
        split = data.shape[1] - self.pred_len
        return data[:, :split, :, :], data[:, split:, :, :]

    def _prepare_train_stats(self):
        if os.path.exists(self.stats_file):
            self._load_stats()
            return
        self._compute_stats()
        self._save_stats()

    def _compute_stats(self):
        self.init_zarr()
        for var in self.variables:
            arr = self.store[var]
            if var in self.level_selection:
                data = arr[self.indices, self.level_selection[var], :, :]
            else:
                data = arr[self.indices, :, :]
            data = data.astype(np.float32)
            self.mean_dict[var] = float(data.mean())
            self.std_dict[var] = float(data.std())

    def _save_stats(self):
        os.makedirs(os.path.dirname(self.stats_file), exist_ok=True)
        with open(self.stats_file, "w", encoding="utf-8") as f:
            json.dump({"mean": self.mean_dict, "std": self.std_dict}, f, indent=2)

    def _load_stats(self):
        if not os.path.exists(self.stats_file):
            raise FileNotFoundError(f"Missing normalization stats: {self.stats_file}")
        with open(self.stats_file, "r", encoding="utf-8") as f:
            stats = json.load(f)
        self.mean_dict = stats.get("mean", {})
        self.std_dict = stats.get("std", {})

    def inverse_transform(self, data):
        if not self.scale:
            return data
        mean = np.array([self.mean_dict[v] for v in self.variables]).reshape(1, -1, 1, 1, 1)
        std = np.array([self.std_dict[v] or 1e-6 for v in self.variables]).reshape(1, -1, 1, 1, 1)
        return data * std + mean

    def inverse_transform_tensor(self, data):
        if not self.scale:
            return data
        mean = torch.tensor(
            [self.mean_dict[v] for v in self.variables],
            device=data.device,
            dtype=data.dtype,
        ).reshape(1, -1, 1, 1, 1)
        std = torch.tensor(
            [self.std_dict[v] or 1e-6 for v in self.variables],
            device=data.device,
            dtype=data.dtype,
        ).reshape(1, -1, 1, 1, 1)
        return data * std + mean


class WeatherDataset(BaseWeatherZarrDataset):
    variables = (
        "geopotential",
        "temperature",
        "2m_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
    )


class WeatherDatasetVar1(BaseWeatherZarrDataset):
    variables = ("temperature",)


class WeatherDatasetVar2(BaseWeatherZarrDataset):
    variables = ("2m_temperature",)
