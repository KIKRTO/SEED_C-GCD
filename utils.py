from copy import deepcopy
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import os.path
import logging
import random

'''
Updated: 2023-12-14
Supporting features:
- Multicrop augmentation
- Queue for SK-algorithm
- Adaptive threshold
- Labeled queue (not used yet)
- EMA model
    - Special Notes: EMA module not only add a ema model for reference, 
    - it also introduce a weight decay of 5e-4 on its student model
'''


class WeightEMA(object):
    '''
    Copyright: @TRSSL
    '''

    def __init__(self, model, ema_model, alpha=0.999):
        self.model = model
        self.ema_model = ema_model
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        self.alpha = alpha
        self.wd = 2e-5

        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)

        # print('WeightEMA: EMA model is created')
        # print('WeightEMA: EMA alpha is %f' % alpha)
        # print('WeightEMA: EMA weight decay is %f' % self.wd)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            if ema_param.dtype == torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param * one_minus_alpha)
                # customized weight decay
                param.mul_(
                    1 - self.wd)  # there is already a weight decay in sgd, here it is a direct weight decay of the parameters.


class AverageMeter(object):

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class AdaptiveThreshold(object):
    def __init__(self, args):
        alpha = args.adathres_alpha          # 默认 0.99
        num_classes = args.num_classes
        init_thres = args.adathres_init
        if init_thres == -1:
            init_thres = 1.0 / num_classes
        self.alpha = alpha
        self.num_classes = num_classes
        self.local = np.ones(num_classes) * init_thres
        self.global_ = init_thres

    def update(self, pred):
        """pred: B x num_classes, softmax 概率, 行和为 1"""
        pred = pred.detach()
        conf, label = torch.max(pred, dim=1)

        # 更新全局阈值：所有样本最大置信度的 EMA
        self.global_ = self.alpha * self.global_ + (1 - self.alpha) * conf.mean().item()

        # 更新局部阈值：每类被预测样本的平均置信度
        new_local = np.zeros(self.num_classes)
        for c in range(self.num_classes):
            mask_c = (label == c)
            if mask_c.sum() > 0:
                new_local[c] = conf[mask_c].mean().item()
            else:
                new_local[c] = self.local[c]  # 保持原值
        self.local = self.alpha * self.local + (1 - self.alpha) * new_local

    def get(self):
        tau_local = self.local / np.maximum(np.max(self.local), 1e-8)  # 防除零
        return tau_local * self.global_


class OpenFreeThreshold(object):
    def __init__(self, args):
        self.args = args
        args_close = deepcopy(args)
        args_open = deepcopy(args)

        args_close.num_classes = args.seen_classes
        args_open.num_classes = args.increment_classes

        self.close = AdaptiveThreshold(args_close)
        self.open = AdaptiveThreshold(args_open)

        # 通用参数
        self.warmup_epochs = args.adathres_warmup_epochs
        self.adathres_warm_threshold = args.adathres_warm_threshold
        self.min_threshold = args.adathres_min_threshold

        # novel 专属参数（可在 YAML 中配置）
        self.novel_warmup_epochs = getattr(args, 'adathres_novel_warmup_epochs', 15)
        self.novel_warm_threshold = getattr(args, 'adathres_novel_warm_threshold', 0.2)
        self.novel_min_threshold = getattr(args, 'adathres_novel_min_threshold', 0.05)

        # 新类组阈值放松系数（低 SNR 可塑性增强实验；1.0 = 不变）
        self.novel_relax = float(getattr(args, 'adathres_novel_relax', 1.0))

        # 预计算 seen 的衰减计划（保留原逻辑）
        self.seen_schedule = np.concatenate((
            np.linspace(self.adathres_warm_threshold, self.min_threshold, self.warmup_epochs),
            np.ones(max(0, args.increment_epochs - self.warmup_epochs)) * self.min_threshold
        ))

        # 预计算 novel 的衰减计划（独立且更宽松）；relax>1 时整体降低（更宽松）
        r = self.novel_relax
        self.novel_schedule = np.concatenate((
            np.linspace(self.novel_warm_threshold / r,
                        self.novel_min_threshold / r,
                        self.novel_warmup_epochs),
            np.ones(max(0, args.increment_epochs - self.novel_warmup_epochs))
            * self.novel_min_threshold / r
        ))

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def update(self, pred):
        # 保持原样，不变
        pred = pred.detach()
        _, labels = torch.max(pred, dim=1)
        close_mask = labels < self.close.num_classes
        open_mask  = labels >= self.close.num_classes
        if close_mask.any():
            self.close.update(pred[close_mask][:, :self.close.num_classes])
        if open_mask.any():
            self.open.update(pred[open_mask][:, self.close.num_classes:])

    def get(self, epoch):
        close_th = self.close.get()
        open_th = self.open.get()

        # novel 下限随 epoch 变化：早期使用 schedule，后期适当收紧；relax>1 整体降低
        r = self.novel_relax
        if epoch <= 10:
            novel_min = self.novel_schedule[epoch]
        else:
            novel_min = 0.05 / r + 0.05 / r * (epoch - 10) / max(1, (self.args.increment_epochs - 10))
            novel_min = min(0.1 / r, novel_min)
        open_th = np.maximum(open_th, novel_min)
        open_th = open_th / r

        # seen 下限使用固定 schedule
        close_th = np.maximum(close_th, self.seen_schedule[epoch])

        return np.concatenate([close_th, open_th], axis=0)


print_once = True


class LogitQueue_logspace(object):
    def __init__(self, args):
        self.SIZE = args.queue_len
        self.qlen = 0
        self.num_classes = args.num_classes
        self.device = args.device
        # 初始化为 2D 空 tensor (0 x K)，而不是 1D
        self.queue = torch.zeros(0, self.num_classes).to(self.device)
        self.args = args

    def update(self, new_logits):
        # 确保 new_logits 是 2D: B x K
        if new_logits.dim() == 1:
            new_logits = new_logits.unsqueeze(0)
        elif new_logits.dim() > 2:
            # 如果传入多维，展平为 2D
            new_logits = new_logits.view(-1, new_logits.shape[-1])

        if self.qlen < self.SIZE:
            self.queue = torch.cat([self.queue, new_logits], dim=0)
            self.qlen += new_logits.shape[0]
        else:
            new_len = new_logits.shape[0]
            self.queue = torch.cat([self.queue[new_len:], new_logits], dim=0)

        # 确保不超过最大长度
        if self.queue.shape[0] > self.SIZE:
            self.queue = self.queue[-self.SIZE:]
            self.qlen = self.SIZE
        else:
            self.qlen = self.queue.shape[0]

    @torch.no_grad()
    def get_SK_and_Update(self, new_logits, prior=None):
        self.update(new_logits)
        code_for_queue = sinkhorn_logspace(self.queue, self.args, prior=prior)
        return code_for_queue[-new_logits.shape[0]:].detach()


@torch.no_grad()
def sinkhorn_logspace(logit_in, args, prior=None):
    """
    完全在 log-space 运算，数值最稳定Args:
    prior: 可选，形状 (K,) 的张量，表示期望的类别边际分布，sum=1。
    """
    iters = args.sk_iters
    epsilon = args.sk_epsilon

    logit = logit_in.detach().clone()

    # 确保是 2D: B x K (batch x classes)
    if logit.dim() != 2:
        raise ValueError(f"Expected 2D input (B x K), got shape {logit.shape}")

    B, K = logit.shape

    # 数值稳定：减去每行最大值，然后缩放
    logit = logit - logit.max(dim=1, keepdim=True)[0]
    logit = logit / epsilon

    # 限制范围防止极端值
    logit = torch.clamp(logit, min=-50, max=50)

    # 转置为 K x B (classes x samples)，Sinkhorn 在行和列约束下操作
    log_Q = logit.t()  # K x B

    # 目标边缘分布
    if prior is not None:
        assert prior.shape == (K,), f"prior shape {prior.shape} != ({K},)"
        assert torch.allclose(prior.sum(), torch.tensor(1.0, device=prior.device)), "prior must sum to 1"
        log_r = torch.log(prior).unsqueeze(1)  # K x 1，确保可广播
    else:
        log_r = torch.log(torch.tensor(1.0 / K, device=log_Q.device))  # 标量，可广播

    log_c = torch.log(torch.tensor(1.0 / B, device=log_Q.device))  # 标量

    for it in range(iters):
        # 行归一化（在 K 维，dim=0）
        log_sum = torch.logsumexp(log_Q, dim=0, keepdim=True)  # 1 x B
        log_Q = log_Q + (log_r - log_sum)  # K x B

        # 列归一化（在 B 维，dim=1）
        log_sum = torch.logsumexp(log_Q, dim=1, keepdim=True)  # K x 1
        log_Q = log_Q + (log_c - log_sum)  # K x B

    # 转回 B x K，并归一化每行（每个样本的概率和为 1）
    Q = torch.exp(log_Q).t()  # B x K
    Q = Q / (torch.sum(Q, dim=1, keepdim=True) + 1e-8)

    return Q


def accuracy(output, target):
    num_correct = np.sum(output == target)
    res = num_correct / len(target)

    return res


def cluster_acc(y_pred, y_true, logger, mode='all'):
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    assert y_pred.size == y_true.size

    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(w.max() - w)

    if mode == 'all':
        logger.info("Confusion matrix (matched):")
        logger.info(w[row_ind, col_ind])

    acc = w[row_ind, col_ind].sum() / y_pred.size
    # 返回映射对：预测簇 -> 真实类别
    mapping = dict(zip(row_ind, col_ind))
    return mapping, acc, w


def count_assignment(pred, num_classes=10):
    prediction = np.zeros(num_classes)
    for i in range(num_classes):
        prediction[i] = torch.sum(pred == i)
    prediction = prediction / prediction.sum()
    # print to 2 decimals
    print(np.round(prediction.tolist(), 2))
    return prediction


def create_logger(filename, file_handle=True):
    # create logger
    logger = logging.getLogger(filename)
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    # create console handler with a higher log level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    stream_formatter = logging.Formatter('%(message)s')
    ch.setFormatter(stream_formatter)
    logger.addHandler(ch)

    if file_handle:
        # create file handler which logs even debug messages
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        fh = logging.FileHandler(filename, mode='a')
        fh.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter('[%(asctime)s] %(message)s')
        fh.setFormatter(file_formatter)
        logger.addHandler(fh)

    return logger


def log_exp_settings(logger, cfg):
    """
    log the current experiment settings.
    """
    logger.info('=' * 20)
    log_dict = cfg.__dict__.copy()
    for k, v in log_dict.items():
        logger.info(f'{k} : {v}')
    logger.info('=' * 20)


def setup_seed(seed):
    # Set the seed for generating random numbers to ensure reproducibility
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    '''
    强制 CuDNN（PyTorch 的底层 GPU 加速库）使用确定性算法，避免因算法优化导致结果不一致。
    '''
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False