# SEED: Continual Generalized Category Discovery for Open-World Wireless Signal Recognition

Core training and evaluation code of the SEED framework (paper submission to IEEE TCCN).

## Environment
- Python 3.10+, PyTorch 2.x (CUDA), numpy, h5py, scikit-learn, PyYAML, tqdm, matplotlib

## Data preparation
Datasets: RML2016.10a, RML2016.10b, RML22, RML2018.01a, and the HF protocol dataset.
Set dataset root paths either in `config/root_config.py` or via environment variables:
`RML2016A_PATH`, `RML2016B_PATH`, `RML2018A_PATH`, `RML2022_PATH`, `PROTOCOL_DATASET_PATH`.

## Training (SEED full configuration, stage-by-stage incremental runs)
Example (RML2016.10a, full-SNR pool, seed 42):

    python run_multiple.py --dataset 2016.10a --config config/2016a_full_snr.yaml \
        --min_quota 15 --budget_ratio 0.90 --difficulty_strategy mixed \
        --kcenter_fill_ratio 0.9 --weight_configs 0.5_0.3_0.2 --seeds 42 \
        --memory_selection peak_plus_kcenter \
        --old_class_only_distill --use_ema_teacher --use_cross_stage_distill \
        --results_root results_fullsnr/2016a_cross_stage_lwf_xstage_only

Other datasets: `--dataset 2016.10b / RML22 / 2018.01a / protocol` with the matching
config in `config/` (`*_full_snr.yaml` for the full-SNR pool, `*.yaml` for SNR>=0).

## Code layout
- `main.py`            stage-wise training/evaluation driver (self-labeling, replay, distillation)
- `train.py`           per-stage training loop (losses, EMA teacher, cross-stage distillation)
- `run_multiple.py`    multi-seed / multi-stage launcher
- `models/AWN_net.py`  AWN backbone + DINO head
- `models/density.py`  density estimation, density-peak finding, NMS
- `models/loss.py`     loss functions (incl. supervised contrastive)
- `models/lifting.py`  lifting-scheme wavelet transform used by AWN
- `data/signal_dataset.py`  dataset loaders and augmentation views
- `utils.py`           open-set thresholding, clustering-accuracy evaluation, helpers
- `config/`            dataset and path configurations
