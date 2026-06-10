from saedformer.data_provider.data_factory import data_provider
from saedformer.utils.tools import vali, test, EarlyStopping_dist
from torch.utils.data import Subset
from tqdm import tqdm
from saedformer.models.saedformer import SAEDFormer


import numpy as np
import torch
import torch.nn as nn
from numpy.random import choice
import torch.distributed as dist
import os
import time

import warnings

import argparse
import random
import sys

from omegaconf import OmegaConf

from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data.distributed import DistributedSampler

# def setup(rank, world_size):
#     dist.init_process_group("nccl", rank=rank, world_size=world_size)


# world_size = torch.cuda.device_count()

# # Call this function at the beginning of your script
# setup(rank, world_size)

def get_init_config(config_path=None):
    config = OmegaConf.load(config_path)
    return config

warnings.filterwarnings('ignore')

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

def gaussian_nll_loss(preds, target):
    """
    mu:        [B, X, Y], 预测的均值
    log_sigma: [B, X, Y], 预测的 log标准差
    target:    [B, X, Y]  真实值
    return:    scalar
    """
    mu = preds[:,:,1,:,:]
    log_sigma = preds[:,:,0,:,:]
    
    sigma = torch.exp(log_sigma)
    target = target[:,:,0,:,:]

    if torch.isnan(target).any() or torch.isinf(target).any():
        raise Exception("Wong target")
    
    if torch.isnan(preds).any() or torch.isinf(preds).any():
        raise Exception("Wong preds")

    # NLL = 0.5 * log(2pi) + log(sigma) + ((y - mu)^2)/(2*sigma^2)
    const = 0.5 * torch.log(torch.tensor(2.0*3.1415926))
    nll = const + log_sigma + 0.5 * ((target - mu)**2) / (sigma**2)
    return torch.mean(nll)

def print_dataset_info(data, loader, name="Dataset", dataset="Data"):
    print(f"\n=== {name} Information ===")
    print(f"Number of samples: {len(data)}")
    print(f"Batch size: {loader.batch_size}")
    print(f"Number of batches: {len(loader)}")
    print(f"Datasets: {dataset}")
    
    
    for attr in ['features', 'targets', 'shape']:
        if hasattr(data, attr):
            print(f"{attr}: {getattr(data, attr)}")
    

    # for batch in loader:
    #     if isinstance(batch, (tuple, list)):
    #         print("\nFirst batch shapes:")
    #         for i, item in enumerate(batch):
    #             print(f"Item {i} shape: {item.shape if hasattr(item, 'shape') else 'N/A'}")
    #     else:
    #         print(f"\nFirst batch shape: {batch.shape if hasattr(batch, 'shape') else 'N/A'}")
    #     break

def prepare_data_loaders(args, config):
    """
    Prepare train, validation and test data loaders.
    
    Args:
        args: Arguments containing dataset configurations
        config: Configuration dictionary
    
    Returns:
        tuple: (train_data, train_loader, test_data, test_loader, val_data, val_loader)
    """
    
    train_datas = []
    val_datas = []
    min_sample_num = sys.maxsize
    
    # First pass to get validation data and minimum sample number
    for dataset_name in args.datasets.split(','):
        _update_args_from_config(args, config, dataset_name)
        
        train_data, train_loader = data_provider(args, 'train')

        # Few-shot sampling: Use only 10% of the training data
        few_shot_ratio = args.few_shot_ratio if hasattr(args, 'few_shot_ratio') else 1.0
        train_data = Subset(train_data, choice(len(train_data), int(len(train_data) * few_shot_ratio), replace=False))

        if dataset_name not in ['ETTh1', 'ETTh2', 'ILI', 'exchange', 'monash', "BitCoin", "Toy", "AULF"]:
            min_sample_num = min(min_sample_num, len(train_data))
            print("data=",dataset_name, " | num=",len(train_data))
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>min_sample_num=",min_sample_num)
    
    for dataset_name in args.eval_data.split(','):  
        _update_args_from_config(args, config, dataset_name)
        dist.barrier()
        val_data, val_loader = data_provider(args, 'val') 
        print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>验证集尺寸：",len(val_data))
        val_datas.append(val_data)

    # Second pass to prepare training data with proper sampling
    for dataset_name in args.datasets.split(','):
        _update_args_from_config(args, config, dataset_name)
        
        train_data, _ = data_provider(args, 'train')
        if dataset_name not in ['ETTh1', 'ETTh2', 'ILI', 'exchange', 'monash', "BitCoin", "Toy", "AULF"] and args.equal == 1:
            train_data = Subset(train_data, choice(len(train_data), min_sample_num))
            
        print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>训练集尺寸：",len(train_data))
        train_datas.append(train_data)
    
    # Combine datasets if multiple exist
    if len(train_datas) > 1:
        train_data = _combine_datasets(train_datas)
        val_data = _combine_datasets(val_datas)

    train_sampler = DistributedSampler(train_data, shuffle=True, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, 
                             num_workers=args.num_workers, sampler=train_sampler, pin_memory=True)
    
    val_sampler = DistributedSampler(val_data, shuffle=False, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size,
                             num_workers=args.num_workers, sampler=val_sampler, pin_memory=True)
    
    # Prepare test data
    _update_args_from_config(args, config, args.target_data)
    dist.barrier()
    test_data, test_loader = data_provider(args, 'test')

    print_dataset_info(train_data, train_loader, "Training Dataset", args.datasets)
    print_dataset_info(val_data, val_loader, "Validation Dataset", args.eval_data)
    print_dataset_info(test_data, test_loader, "Test Dataset", args.target_data)
    
    return train_data, train_loader, test_data, test_loader, val_data, val_loader, train_sampler, val_sampler

def _update_args_from_config(args, config, dataset_name):
    """Update args with dataset specific configurations"""
    dataset_config = config['datasets'][dataset_name]
    for key in ['data', 'root_path']:
        setattr(args, key, getattr(dataset_config, key))

def _combine_datasets(datasets):
    """Combine multiple datasets into one"""
    combined = datasets[0]
    for dataset in datasets[1:]:
        combined = torch.utils.data.ConcatDataset([combined, dataset])
    return combined




SEASONALITY_MAP = {
   "minutely": 1440,
   "10_minutes": 144,
   "half_hourly": 48,
   "hourly": 24,
   "daily": 7,
   "weekly": 1,
   "monthly": 12,
   "quarterly": 4,
   "yearly": 1
}



# torch.cuda.set_device(args.local_rank)
# device  = torch.device("cuda", args.local_rank)
# dist.init_process_group(backend='nccl')
# if dist.is_initialized():
#     rank = dist.get_rank()
# else:
#     rank = 0

def validate_datasets(train_data, val_data):
    assert len(train_data) >= dist.get_world_size(), "Training dataset too small."
    assert len(val_data) >= dist.get_world_size(), "Validation dataset too small."


def lat_tensor(j, num_lat):
    return 90 - j * 180 / (num_lat - 1)

def latitude_weighting_factor_tensor(j, num_lat, s):
    return num_lat * torch.cos(torch.pi / 180. * lat_tensor(j, num_lat)) / s

def weighted_rmse_tensorv1(pred, target):
    """
    计算纬度加权 RMSE, 适用于 pred/target 形状 = [B, 1, 32, 64].
    返回一个标量张量 (weighted rmse).
    """
    device = pred.device
    
    # 形状: B=batch, C=1, num_lat=32, num_long=64
    B, C, num_lat, num_long = pred.shape
    
    # 1. 计算 cos(...) 归一化因子 s
    lat_idx = torch.arange(num_lat, dtype=torch.float32, device=device)  # 0,1,...,31
    s = torch.sum(torch.cos(torch.pi / 180.0 * lat_tensor(lat_idx, num_lat)))
    
    # 2. 得到纬度加权因子: [num_lat]，并扩展为 [num_lat, 1]
    weight_1d = latitude_weighting_factor_tensor(lat_idx, num_lat, s)  # shape [32]
    weight_2d = weight_1d.unsqueeze(-1)  # shape [32, 1]
    
    # 3. (pred - target)^2 => [B, 1, num_lat, num_long]
    diff_sq = (pred - target) ** 2
    
    # 4. 广播加权：把 weight_2d 变成 [1, 1, num_lat, 1]，这样可与 diff_sq 相乘
    weight_4d = weight_2d.view(1, 1, num_lat, 1)  # [1,1,32,1]
    weighted_diff_sq = diff_sq * weight_4d       # [B,1,32,64]
    
    # 5. 对纬度、经度求和
    #    sum_lat_lon[i] = ∑_lat ∑_lon (weighted_diff_sq[i, :, lat, lon])
    sum_lat_lon = weighted_diff_sq.sum(dim=[2, 3])  # 形状 [B, 1]
    
    # 6. 再对 batch 维度做求和 (或平均)
    #    如果想把所有样本一起做一个总的 RMSE，可以先 sum，再除以 B
    sum_lat_lon_total = sum_lat_lon.sum(dim=0)  # 形状 [1], 所有 batch 求和
    sum_lat_lon_total = sum_lat_lon_total.squeeze(0)  # => 标量
    
    # 7. 归一化: 因为加权因子在纬度方向 sum= num_lat，我们通常还会对经度做平均，也可能对 batch 做平均。
    #    这里演示一种常见做法：除以 (B * num_lat * num_long)，得到“平均 MSE”
    weighted_mse = sum_lat_lon_total / (B * num_lat * num_long)
    
    # 8. 最后 sqrt 即得 RMSE
    w_rmse = torch.sqrt(weighted_mse)
    return w_rmse

def weighted_rmse_tensor(pred, target):
    device = pred.device  # 获取 pred 所在的设备

    # 将 target 移动到与 pred 相同的设备
    target = target.to(device)
    #pred = pred.squeeze(1)  # 去掉 channel=1 这维，变成 [32, 32, 64]
    #target = target.squeeze(1)
    #pred = pred.reshape(-1, pred.shape[-2], pred.shape[-1])
    #target = target.reshape(-1, target.shape[-2], target.shape[-1])

    # 计算纬度加权的 RMSE
    num_lat = pred.shape[1]  # 纬度数量
    num_long = target.shape[2]  # 经度数量
    
    # 计算加权因子的归一化系数
    s = torch.sum(torch.cos(torch.pi / 180 * lat_tensor(torch.arange(0, num_lat, dtype=torch.float32), num_lat)))
    
    # 计算纬度加权因子
    weight = latitude_weighting_factor_tensor(torch.arange(0, num_lat, dtype=torch.float32), num_lat, s)#.unsqueeze(-1)
    
    # 如果你的操作在其他地方也有类似的设备不匹配，确保其他张量也都移动到相同的设备
    weight = weight.to(device)
    #weight = weight.unsqueeze(0)#.unsqueeze(0)  # => [1, 1, 32, 1]
    '''
    print("------->pred.shape=",pred.shape)
    print("------->target.shape=",target.shape)
    print("------->weight.shape=",weight.shape)
    '''
    # 计算 RMSE
    rmse = 0
    for i in range(pred.shape[0]):
        # 用 torch 代替 np.dot 和 np.sqrt
        rmse += torch.sqrt(1 / num_lat * 1 / num_long * torch.sum(torch.matmul(weight, (pred[i] - target[i]) ** 2)))
    
    rmse = rmse / pred.shape[0]
    return rmse


def weighted_rmse_tensor_baseline(pred, target):
    """
    参考基线模型:
      error = pred - target
      weights_lat = cos(lat) / mean(cos(lat))
      rmse = sqrt( ((error)^2 * weights_lat).mean(dim=['lat','lon']) ).mean(dim='time')
    其中 'time' 对应这里的 'batch' 维度。
    
    pred, target 形状: [B, 1, 32, 64]
    返回: 标量 weighted_rmse (tensor)
    """
    device = pred.device
    
    # 1) 解析张量维度: [batch, channel, lat, lon]
    B, C, num_lat, num_lon = pred.shape
    
    # 2) 构造纬度坐标 (与之前Numpy的 lat 逻辑类似) 
    #   这里给个例子：从北极(90°)到南极(-90°) 均分 32 份
    lat_idx = torch.arange(num_lat, dtype=torch.float32, device=device)  # [0..31]
    # 例如: lat_deg(0) = 90°, lat_deg(31) = -90°
    lat_deg = 90.0 - lat_idx * 180.0 / (num_lat - 1)
    
    # 3) 计算 cos(lat)，再除以其“平均值” => 使其 mean=1
    cos_lat = torch.cos(torch.pi / 180.0 * lat_deg)               # shape [32]
    cos_lat = cos_lat / cos_lat.mean()                            # 使 average(cos_lat)=1
    
    # 4) 与 error^2 做逐元素相乘 (通过广播)
    #    error^2 = [B,1,32,64]
    #    cos_lat 只在 lat 维(第2维)生效，因此 reshape -> [1,1,num_lat,1]
    error_sq = (pred - target) ** 2                               # [B,1,32,64]
    weight_4d = cos_lat.view(1, 1, num_lat, 1)                    # [1,1,32,1]
    weighted_error_sq = error_sq * weight_4d                      # [B,1,32,64]
    
    # 5) 像基线代码那样：
    #    - 先对 lat, lon 做 mean => 得到 [B,1] 
    #    - 再对 batch 做 mean => 得到标量
    #    - 最后开根号 => RMSE
    #
    #   相当于: rmse = sqrt( mean_{batch}[ mean_{lat,lon}[ (error^2)*w_lat ] ] )
    
    # 对 lat,lon 取平均 => shape [B,1]
    mean_lat_lon = weighted_error_sq.mean(dim=[2, 3])  # 先均值化 lat、lon
    
    # 对 batch 再均值 => 标量
    mean_batch = mean_lat_lon.mean(dim=0)              # [1]，把 batch 维度合并
    
    # 拿出标量 => [1] -> 标量
    mse_value = mean_batch.squeeze(0)  # 这时是一个 0D tensor
    
    # 6) 开根号得到最终 RMSE
    w_rmse = torch.sqrt(mse_value)
    return w_rmse


def main(args, config):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    dist.init_process_group(backend='nccl')
    assert args.batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()

    world_size = dist.get_world_size()
    # 确保批次大小按 GPU 数量分配
    assert args.batch_size % world_size == 0, "批次大小必须能被 GPU 数量整除。"
    args.batch_size = args.batch_size // world_size

    device = rank % torch.cuda.device_count()
    print("rank: ", rank)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, world_size={dist.get_world_size()}.")
    mses = []
    maes = []
    args.itr = 1

    print(args)
    for ii in range(args.itr):

        setting = '{}_in{}_out{}_dm{}_nh{}_blocks{}_df{}_itr{}'.format(args.model_id, args.input_timesteps, args.output_timesteps,
                                                                        args.d_model, args.n_heads, args.num_blocks,
                                                                        args.d_ff, ii)
        path = os.path.join(args.checkpoints, setting)
        
        if not os.path.exists(path):
            if rank == 0:  # 仅主进程创建目录
                os.makedirs(path, exist_ok=True)

        # Load the data
        train_data, train_loader, test_data, test_loader, vali_data, vali_loader, train_sampler, val_sampler = prepare_data_loaders(args, config)
        validate_datasets(train_data, vali_data)
        print("Data loaded successfully!")
        time_now = time.time()
        train_steps = len(train_loader) #190470 -52696

        if args.model != "SAEDFormer":
            raise ValueError("This training entry supports only SAEDFormer.")
        model = SAEDFormer(args, device)

        if args.run_mode == "FinTune" or args.run_mode == "ZeroShot":
            if args.load_checkpoint_path and os.path.exists(args.load_checkpoint_path):
                print(f">>>>>>> Loading checkpoint from {args.load_checkpoint_path}")
                checkpoint = torch.load(args.load_checkpoint_path, map_location=device)
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
                if rank == 0 and missing_keys:
                    print(f"Missing keys in state_dict: {missing_keys}")
                if rank == 0 and unexpected_keys:
                    print(f"Unexpected keys in state_dict: {unexpected_keys}")
                dist.barrier()
            else:
                if rank == 0:
                    print(">>>>>>> args.load_checkpoint_path=",args.load_checkpoint_path)
                    raise Exception("No checkpoint provided or invalid path, using random initialization.")
                dist.barrier()
            
            # 如果是ZeroShot模式，直接调用测试逻辑
            if args.run_mode == "ZeroShot":
                print("Running in ZeroShot mode. Skipping training and directly testing the model.")
                model = DDP(model.to(device), device_ids=[device], find_unused_parameters=True)  # 包装为DDP
                mse, mae, total_loss, channel_loss, channel_acc = test(model, test_data, test_loader, args, device, ii)
                torch.cuda.empty_cache()
                print('ZeroShot test results - mse: {:.4f}, mae: {:.4f}'.format(mse, mae))
                return

        # 将模型分布式并行化
        model = DDP(model.to(device), device_ids=[device],find_unused_parameters=True)

        # Assuming you have 4 GPUs
        num_gpus = torch.cuda.device_count()
        # Calculate new effective batch size and learning rate
        #effective_batch_size = args.batch_size * num_gpus
        #effective_learning_rate = args.learning_rate * num_gpus
        effective_learning_rate = args.learning_rate * dist.get_world_size()

        #model_optim = torch.optim.Adam(params, lr=effective_learning_rate)
        # model_optim = torch.optim.Adam(params, lr=args.learning_rate)

        model_optim = torch.optim.AdamW(
            model.parameters(),
            lr=effective_learning_rate,
            weight_decay=args.weight_decay,
        )

        # Implement gradual warmup
        warmup_factor = 1.0 / 1000
        warmup_iters = 1000

        def adjust_learning_rate_batch(optimizer, epoch, iteration, num_iter):
            if epoch < 5:  # Warmup for first 5 epochs
                alpha = iteration / (num_iter * 5)
                lr_mult = warmup_factor * (1 - alpha) + alpha
            else:
                lr_mult = 1.0
            
            for param_group in optimizer.param_groups:
                param_group['lr'] = effective_learning_rate * lr_mult

        early_stopping = EarlyStopping_dist(patience=args.patience, verbose=True)
        if args.loss_func == 'mse':
            #criterion = nn.MSELoss()
            criterion = nn.L1Loss()
        elif args.loss_func == 'smape':
            class SMAPE(nn.Module):
                def __init__(self):
                    super(SMAPE, self).__init__()
                def forward(self, pred, true):
                    return torch.mean(200 * torch.abs(pred - true) / (torch.abs(pred) + torch.abs(true) + 1e-8))
            criterion = SMAPE()
        elif args.loss_func == 'tweedie':
            criterion = TweedieLoss(p=1.5)
            print(">>>>> Using TweedieLoss")
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=args.tmax, eta_min=1e-8)

        for epoch in range(args.train_epochs):
            train_sampler.set_epoch(epoch)
            val_sampler.set_epoch(epoch)

            iter_count = 0
            train_loss = []
            epoch_time = time.time()
            for i, (batch_x, batch_y) in tqdm(enumerate(train_loader),total = len(train_loader)):
                if False:
                    adjust_learning_rate_batch(model_optim, epoch, i, len(train_loader))
                
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(device)

                batch_y = batch_y.float().to(device)

                input_x = batch_x
                loss = torch.zeros((), device=device)
                for step in range(args.output_timesteps):
                    outputs, aux_loss = model(input_x)
                    target = batch_y[:, :, step:step + 1, :, :]

                    if outputs.shape != target.shape:
                        raise Exception("Shape not match outputs={}, target={}".format(outputs.shape, target.shape))

                    pred_for_loss = vali_data.inverse_transform_tensor(outputs)
                    target_for_loss = vali_data.inverse_transform_tensor(target)

                    for ch in range(target_for_loss.shape[1]):
                        ch_loss = weighted_rmse_tensor(
                            pred_for_loss[:, ch, -1, :, :],
                            target_for_loss[:, ch, -1, :, :],
                        )
                        loss = loss + ch_loss
                        train_loss.append(ch_loss.item())

                    loss = loss + aux_loss
                    input_x = torch.cat([input_x[:, :, 1:, :, :], outputs], dim=2)

                if (i + 1) % 1000 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()
                loss.backward()
                model_optim.step()

                #for name, param in model.module.post_model.named_parameters():
                #    print(f"Param={name}, grad={param.grad}")

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            train_loss = np.average(train_loss)
            vali_loss, vali_channel_loss, vali_channel_acc = vali(model, vali_data, vali_loader, criterion, args, device, ii)
            
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(epoch + 1, train_steps, train_loss, vali_loss))
            vali_channel_loss = np.array2string(np.round(np.array(vali_channel_loss), 7), precision=7, suppress_small=True)
            vali_channel_acc = np.array2string(np.round(np.array(vali_channel_acc), 7), precision=7, suppress_small=True)
            print("Vali Channel Loss: \n" + vali_channel_loss)
            print("Vali Channel Acc: \n" + vali_channel_acc)

            if args.cos:
                scheduler.step()
                print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
            #else:
            #    adjust_learning_rate(model_optim, epoch + 1, args)
            
            if dist.get_rank() == 0:
                early_stopping(vali_loss, model, path, rank=0)
                stop_training = early_stopping.early_stop
            else:
                stop_training = False

            # 2) 用 broadcast 把 stop_training 广播给所有进程
            stop_training_tensor = torch.tensor(stop_training, dtype=torch.bool, device=device)
            dist.broadcast(stop_training_tensor, src=0)
            stop_training = bool(stop_training_tensor.item())

            # 3) barrier 同步一下（可加可不加，但加上更稳妥）
            dist.barrier()

            # 4) 所有 rank 都判断是否要停
            if stop_training:
                print(f"[Rank {dist.get_rank()}] Early stopping triggered. Exiting...")
                break

            #with open("epoch_"+str(epoch)+"all_outputs.pkl", "wb") as f:
            #    pickle.dump(all_outputs_list, f)
            #    print(">>>>>>>>>>>>>Embedding Saved with LEN=",len(all_outputs_list))


            '''
            print(f"[Rank {rank}] Before early")
            early_stopping(vali_loss, model, path, rank)
            print(">>>>>>>>>>>>>>>>>>>>>>Goes to there11111")
            print(f"[Rank {rank}] end early")
            dist.barrier()  # 所有进程同步
            if early_stopping.early_stop:
                print(f"[Rank {dist.get_rank()}] Early stopping triggered. Exiting...")
                #dist.barrier()  # 所有进程同步
                #dist.destroy_process_group()
                break
            print(">>>>>>>>>>>>>>>>>>>>>>Goes to there22222")
            '''
        dist.barrier()  # Ensure all processes reach this point
        print("----->Goes to there")
        best_model_path = path + '/' + 'checkpoint.pth'
        if dist.get_rank() == 0:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                raise ValueError(f"Invalid model file: {path}")
        dist.barrier()  # Ensure all ranks wait for the model loading
        #print("----->[Rank {dist.get_rank()}]Out to barrier")
        model.module.load_state_dict(torch.load(best_model_path, map_location=f'cuda:{dist.get_rank()}'), strict=False)
        print("------------------------------------")
        print("best_model_path: ", best_model_path)
        print("------------------------------------")
        mse, mae, total_loss, channel_loss, channel_acc = test(model, test_data, test_loader, args, device, ii)
        channel_loss = np.array2string(np.round(np.array(channel_loss), 7), precision=7, suppress_small=True)
        channel_acc = np.array2string(np.round(np.array(channel_acc), 7), precision=7, suppress_small=True)
        torch.cuda.empty_cache()
        print("------------------TEST RESULT---------------------")
        print('test on the ' + str(args.target_data) + ' dataset:')
        print('total_wrmse: ' + str(np.round(total_loss, 7)))
        print('channel_wrmse: ' + channel_loss)
        print('channel_acc: ' + channel_acc)
        
        #mses.append(mse)
        #maes.append(mae)

    #print("mse_mean = {:.4f}, mse_std = {:.4f}".format(np.mean(mses), np.std(mses)))
    #print("mae_mean = {:.4f}, mae_std = {:.4f}".format(np.mean(maes), np.std(maes)))

    # Clean up
    if dist.is_initialized():  # 确保已初始化
        print("------------->initialized, and to be destroied")
        dist.destroy_process_group()
    else:
        print("Finished!")
    
def remove_target(train_data: str, target_data: str) -> str:
    """
    从 train_data 中移除 target_data 并处理逗号分隔符。

    :param train_data: 包含多个数据集名称的字符串，用逗号分隔
    :param target_data: 需要移除的数据集名称
    :return: 移除 target_data 后的 train_data 字符串
    """
    # 将 train_data 按逗号分割为列表
    train_data_list = train_data.split(",")

    # 移除 target_data
    train_data_list = [data for data in train_data_list if data != target_data]

    # 将列表重新拼接为逗号分隔的字符串
    updated_train_data = ",".join(train_data_list)

    return updated_train_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SAED-Former weather forecasting')

    parser.add_argument('--model_id', type=str, default='weather_SAEDFormer')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    parser.add_argument('--run_mode', type=str, default='PreTrain') # 'FinTune' 'ZeroShot'
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)

    parser.add_argument('--num_blocks', '--gpt_layers', '--gpt_layer', dest='num_blocks', type=int, default=6)
    parser.add_argument('--d_model', type=int, default=768)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--d_ff', type=int, default=768)
    parser.add_argument('--dropout', type=float, default=0.3)

    parser.add_argument('--loss_func', type=str, default='mse')
    parser.add_argument('--model', type=str, default='SAEDFormer')
    parser.add_argument('--tmax', type=int, default=10)

    parser.add_argument('--itr', type=int, default=3)
    parser.add_argument('--cos', type=int, default=0)
    parser.add_argument('--equal', type=int, default=1, help='1: equal sampling, 0: dont do the equal sampling')

    parser.add_argument('--config_path', type=str, default='./configs/weather.yml')
    parser.add_argument('--datasets', type=str, default='weather')
    parser.add_argument('--target_data', type=str, default='weather')
    parser.add_argument('--eval_data', type=str, default='weather')

    parser.add_argument('--load_checkpoint_path', type=str, default="", help='Path to a pretrained checkpoint')

    parser.add_argument('--few_shot_ratio', type=float, default=1.0)

    parser.add_argument('--height', type=int, default=32)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--input_timesteps', type=int, default=3)
    parser.add_argument('--output_timesteps', type=int, default=1)
    parser.add_argument('--num_scale_bands', type=int, default=8)
    parser.add_argument('--scale_dim', type=int, default=32)
    parser.add_argument('--weight_decay', type=float, default=1e-4)

    args = parser.parse_args()
    args.gpt_layers = args.num_blocks
    config = get_init_config(args.config_path)
    main(args, config)
