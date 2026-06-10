# SAED-Former Weather Forecasting

This repository contains a cleaned implementation of **SAED-Former**
(*Scale-Aware Entangled Dynamics Transformer*) for autoregressive weather-field
forecasting. The codebase was reduced from an older TEMPO/GPT-style experiment
tree into one active pipeline: Zarr weather data -> SAED-Former -> distributed
training -> validation/test metrics.

## Method Summary

SAED-Former predicts future weather maps in the frequency domain. For each input
sequence, the model:

1. Applies FFT to each weather variable and historical time step.
2. Treats each wavenumber location as a spectral token.
3. Adds learnable scale-band embeddings based on wavenumber magnitude.
4. Maintains two hidden states per token:
   - an **energy state** initialized from amplitude history;
   - a **propagation state** initialized from phase history.
5. Updates both states through SAED-Former blocks:
   - phase-centric attention computes the interaction field from propagation
     states only;
   - the same interaction field transports both energy and propagation content;
   - an ADA gate performs scale-conditioned local evolution.
6. Reconstructs the predicted spectrum and transforms it back to the spatial
   weather map with inverse FFT.

The implementation lives in:

```text
saedformer/models/saedformer.py
```

## Repository Layout

```text
configs/weather.yml                  Dataset configuration
scripts/train_saedformer.sh           Main training launcher
train_saedformer.py                   DDP training, validation, testing
saedformer/models/saedformer.py       SAED-Former model
saedformer/data_provider/             Weather Zarr dataset loaders
saedformer/utils/tools.py             Metrics, rollout, early stopping
requirements.txt                      Minimal Python dependencies
```

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

The current requirements are intentionally minimal:

```text
numpy
omegaconf
torch
tqdm
zarr
```

For GPU training, install a PyTorch build that matches your CUDA/runtime
environment before running the script.

## Data

By default, the config expects a Zarr dataset at:

```text
./dataset/weather/
```

### Download ERA5

The raw ERA5 data should be downloaded from the official Copernicus Climate Data
Store (CDS):

- ERA5 pressure-level variables:
  <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels>
- ERA5 single-level variables:
  <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels>
- CDS API setup:
  <https://cds.climate.copernicus.eu/how-to-api>

This project needs variables from both ERA5 products:

```text
Pressure levels:
  geopotential      level index used by this loader: 7
  temperature       level index used by this loader: 10

Single levels:
  2m_temperature
  10m_u_component_of_wind
  10m_v_component_of_wind
```

The level indices above are the indices currently used inside
`saedformer/data_provider/data_loader.py`. They correspond to fixed positions
inside your local pressure-level Zarr arrays, so verify them after conversion if
your stored pressure-level order differs.

CDS downloads are typically retrieved as GRIB or NetCDF files. This repository
does not currently include a preprocessing script; after downloading, convert
the selected ERA5 variables into one Zarr store at `./dataset/weather/` with the
array names listed below.

CDS API setup summary:

```bash
pip install cdsapi
```

Then create `~/.cdsapirc` with your CDS personal access token:

```text
url: https://cds.climate.copernicus.eu/api
key: <PERSONAL-ACCESS-TOKEN>
```

You must also log in to CDS and accept the terms of use for each ERA5 dataset
before API downloads will work.

Required arrays:

```text
geopotential
temperature
2m_temperature
10m_u_component_of_wind
10m_v_component_of_wind
```

Expected shapes:

- pressure-level variables such as `geopotential` and `temperature`:
  `[time, level, lat, lon]`
- surface variables:
  `[time, lat, lon]`

The loader uses:

```text
start date: 1959-01-01T00:00
time step:  6 hours
grid size:  32 x 64
```

Default splits:

```text
train: 2006-01-01 to 2015-12-31
val:   2016-01-01 to 2016-12-31
test:  2017-01-01 to 2018-12-31
```

Normalization statistics are stored at:

```text
./dataset/weather/weather_stats.json
```

If this file does not exist, it is computed from the training split.

## Quick Start

Run the default distributed experiment:

```bash
sh ./scripts/train_saedformer.sh
```

The launcher calls:

```bash
torchrun --nproc_per_node=2 train_saedformer.py
```

Default script settings:

```text
input_timesteps:  3
output_timesteps: 5
batch_size:       4
num_blocks:       6
d_model:          768
n_heads:          4
d_ff:             768
num_scale_bands:  8
scale_dim:        32
learning_rate:    0.001
train_epochs:     30
```

Checkpoints are written under:

```text
./checkpoints/saed_weather/
```

Logs are written under:

```text
./logs/SAEDFormer/
```

## Direct Training Command

You can also run the training entry directly:

```bash
torchrun --nproc_per_node=2 train_saedformer.py \
  --config_path ./configs/weather.yml \
  --datasets weather \
  --eval_data weather \
  --target_data weather \
  --input_timesteps 3 \
  --output_timesteps 5 \
  --batch_size 4 \
  --learning_rate 0.001 \
  --train_epochs 30 \
  --num_blocks 6 \
  --d_model 768 \
  --n_heads 4 \
  --d_ff 768 \
  --num_scale_bands 8 \
  --scale_dim 32 \
  --checkpoints ./checkpoints/saed_weather/
```

## Important Arguments

- `--input_timesteps`: number of historical weather states used as input.
- `--output_timesteps`: number of future steps rolled out autoregressively.
- `--num_blocks`: number of SAED-Former blocks.
- `--num_scale_bands`: number of frequency scale bins.
- `--scale_dim`: dimension of the learnable scale embedding.
- `--few_shot_ratio`: fraction of training samples used.
- `--equal`: equalizes sample counts when multiple datasets are listed.
- `--load_checkpoint_path`: checkpoint path for finetune or zeroshot modes.

For compatibility with older commands, `--gpt_layers` and `--gpt_layer` are
accepted as aliases for `--num_blocks`.

## Metrics

Training uses latitude-weighted RMSE after inverse normalization. Validation and
test report:

- total weighted RMSE;
- channel-wise weighted RMSE;
- channel-wise weighted ACC.

The rollout is autoregressive: after each predicted step, the prediction is
appended to the input window before predicting the next step.

## Common Issues

**`ModuleNotFoundError: torch`**  
Install PyTorch for your machine/CUDA version.

**`FileNotFoundError: ./dataset/weather/weather_stats.json` during val/test**  
Run training first, or provide a stats file computed from the training split.

**Zarr variable not found**  
Check that the dataset contains all required array names listed above.

**Out of memory**  
SAED-Former attends over frequency tokens. For `32 x 64` fields that is 2048
tokens per variable. Reduce `--batch_size`, `--d_model`, `--num_blocks`, or
`--n_heads`.

## Current Scope

This cleaned repository intentionally keeps only the active SAED-Former weather
pipeline. Old TEMPO, GPT4TS variants, CSV/ETT experiments, demo scripts, and
unused model families were removed to make the code easier to audit and extend.
