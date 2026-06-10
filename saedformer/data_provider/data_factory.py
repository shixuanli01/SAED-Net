from saedformer.data_provider.data_loader import WeatherDataset, WeatherDatasetVar1, WeatherDatasetVar2
from torch.utils.data import DataLoader
import torch

data_dict = {
    'weather': WeatherDataset,
    'weathervar1': WeatherDatasetVar1,
    'weathervar2': WeatherDatasetVar2
}

def worker_init_fn(worker_id: int):
    """
    在 DataLoader 的每个 worker 进程启动时调用，为避免主进程与子进程共享 Zarr 句柄带来的冲突，
    在这里为每个 worker 独立打开 Zarr。
    """
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset  # 当前 worker 对应的数据集
    dataset.init_zarr()            # 在 worker 中独立地打开 Zarr store


def data_provider(args, flag, drop_last_test=False, train_all=False):
    Data = data_dict[args.data]

    if flag == 'test':
        shuffle_flag = False
        drop_last = drop_last_test
        batch_size = args.batch_size
    elif flag == 'val':
        shuffle_flag = False
        drop_last = True
        batch_size = args.batch_size
    else:
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size

    data_set = Data(
        root_path=args.root_path,
        flag=flag,
        sequence_length=args.input_timesteps+args.output_timesteps,
        pred_len=args.output_timesteps
    )
    print(f"#### DataLoader for {flag}: shuffle={shuffle_flag}, drop_last={drop_last}, batch_size={batch_size}")
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle_flag,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "drop_last": drop_last,
    }
    if args.num_workers > 0:
        loader_kwargs.update(
            worker_init_fn=worker_init_fn,
            persistent_workers=True,
            prefetch_factor=2,
        )
    data_loader = DataLoader(data_set, **loader_kwargs)
    return data_set, data_loader
