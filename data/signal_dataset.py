"""
信号数据集模块
=============
用于加载、增强和批处理无线信号数据。
支持I/Q信号格式 [N, 2, T]，其中N=批次大小，2=I/Q通道数，T=时间步长。

使用示例:
    # 创建数据增强transform
    train_transform = Compose([
        AddGaussianNoise(std=0.01),                    # 添加高斯噪声
        AddFrequencyOffset(fs=1e6, freq_offset_ratio=0.01),  # 添加频偏
        AddPhaseOffset(phase_offset_ratio=0.5),        # 添加相偏
        RandomTimeShift(max_shift=50),                # 时间随机平移
    ])

    # 创建数据集
    dataset = SignalDataset(
        signals=signals,
        labels=labels,
        snrs=snrs,
        transform=train_transform
    )

    # 创建DataLoader
    dataloader = SignalDataLoader(
        dataset,
        batch_size=256,
        shuffle=True
    )
"""
from typing import Optional, Callable, List, Tuple, Dict, Any, Union
import h5py
import pickle
import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable, List, Tuple, Dict, Any
import random
from collections import defaultdict


# =============================================================================
# 信号数据增强Transforms
# =============================================================================

class BaseTransform:
    """信号增强的基类。"""

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        """
        对信号应用增强变换。

        Args:
            signal: 输入信号张量，形状为 [2, T] 或 [N, 2, T]

        Returns:
            变换后的信号张量
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class Compose:
    """将多个增强操作组合在一起。

    示例:
        transform = Compose([
            AddGaussianNoise(std=0.01),
            AddFrequencyOffset(fs=1e6),
            RandomTimeShift(max_shift=50),
        ])
    """

    def __init__(self, transforms: List[BaseTransform]):
        self.transforms = transforms

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            signal = t(signal)
        return signal

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "([\n"
        for t in self.transforms:
            format_string += f"    {t},\n"
        format_string += "])"
        return format_string


# =============================================================================
# 频偏和相偏增强
# =============================================================================

class AddFrequencyOffset(BaseTransform):
    """向信号添加频率偏移（模拟载波频率偏移）。

    Args:
        fs: 采样率，单位Hz。默认: 1e6
        freq_offset_ratio: 频率偏移相对于fs的比例。默认: 0.01
    """

    def __init__(self, fs: float = 1e6, freq_offset_ratio: float = 0.01):
        self.fs = fs
        self.freq_offset_ratio = freq_offset_ratio

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:

        _, length = signal.shape
        t = torch.arange(length, dtype=torch.float32, device=signal.device) / self.fs  # [length]
        freq_offset = self.freq_offset_ratio * self.fs * torch.rand(1, device=signal.device)

        phase = 2 * np.pi * freq_offset * t  # [length]

        I = signal[0, :]
        Q = signal[1, :]
        complex_signal = I + 1j * Q
        shifted = complex_signal * torch.exp(1j * phase)
        result = torch.stack([shifted.real, shifted.imag], dim=0)

        return result

    def __repr__(self) -> str:
        return f"AddFrequencyOffset(fs={self.fs}, freq_offset_ratio={self.freq_offset_ratio})"


class AddPhaseOffset(BaseTransform):
    """向信号添加随机相位偏移。

    Args:
        phase_offset_ratio: 相位偏移相对于2*pi的比例。默认: 0.5
    """

    def __init__(self, phase_offset_ratio: float = 0.5):
        self.phase_offset_ratio = phase_offset_ratio
        self.phase_offset_max = 2.0 * np.pi

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:

        phase_offset = self.phase_offset_ratio * self.phase_offset_max * torch.rand(1, device=signal.device)

        I = signal[0, :]
        Q = signal[1, :]
        complex_signal = I + 1j * Q
        shifted = complex_signal * torch.exp(1j * phase_offset)
        result = torch.stack([shifted.real, shifted.imag], dim=0)

        return result

    def __repr__(self) -> str:
        return f"AddPhaseOffset(phase_offset_ratio={self.phase_offset_ratio})"


# =============================================================================
# 多视图增强（用于对比学习）
# =============================================================================

class MultiViewTransform:
    """为对比学习生成同一信号 的多个视图。

    Args:
        base_transform: 要应用的基础增强操作
        n_views: 要生成的视图数量。默认: 2
    """

    def __init__(self, base_transform: Compose, n_views: int = 2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, signal: torch.Tensor) -> List[torch.Tensor]:
        return [self.base_transform(signal) for _ in range(self.n_views)]

    def __repr__(self) -> str:
        return f"MultiViewTransform(base_transform={self.base_transform}, n_views={self.n_views})"


class StrongWeakTransform:
    """为强弱增强应用不同的增强操作。

    Args:
        weak_transform: 弱增强操作
        strong_transform: 强增强操作
    """

    def __init__(self, weak_transform: Compose, strong_transform: Compose, n_views: int = 3):
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform
        self.n_views = n_views

    def __call__(self, signal: torch.Tensor) -> List[torch.Tensor]:
        # weak = self.weak_transform(signal)
        # strong = self.strong_transform(signal)
        # return weak, strong

        all_transform = [self.weak_transform(signal) for _ in range(self.n_views - 1)]
        all_transform.append(self.strong_transform(signal))

        return all_transform

    def __repr__(self) -> str:
        return f"StrongWeakTransform(weak={self.weak_transform}, strong={self.strong_transform})"


# =============================================================================
# Dataset类
# =============================================================================

class SignalDataset(Dataset):
    """无线信号数据的PyTorch Dataset。

    Args:
        signals: 信号数据张量，形状 [N, 2, T]
        labels: 标签张量，形状 [N]
        snrs: SNR值张量，形状 [N]
        transform: 可选的要应用于信号的增强操作
    """

    def __init__(
        self,
        signals: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        snrs: Optional[torch.Tensor] = None,
        transform: Optional[Compose] = None
    ):
        if signals is None:
            raise ValueError("必须提供signals参数")

        self.signals = signals
        self.labels = labels
        self.snrs = snrs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        signal = self.signals[idx]

        if self.transform:
            signal = self.transform(signal)

        if self.labels is not None and self.snrs is not None:
            return signal, self.labels[idx], self.snrs[idx]
        elif self.labels is not None:
            return signal, self.labels[idx]
        elif self.snrs is not None:
            return signal, self.snrs[idx]
        else:
            return signal

    def __repr__(self) -> str:
        return f"SignalDataset(n_samples={len(self)}, transform={self.transform})"


class H5SignalDataset(SignalDataset):
    """直接从HDF5文件加载信号的数据集。

    Args:
        h5_file: HDF5文件路径
        transform: 可选的要应用的增强操作
        snr_range: SNR值范围 [min_snr, max_snr]，如 [-10, 10] 表示选择SNR在-10到10之间的样本
    """


    def __init__(
        self,
        h5_file: str,
        transform: Optional[BaseTransform] = None,
        snr_range: Optional[Tuple[int, int]] = None
    ):

        self.h5_file = h5_file
        self.transform = transform
        self.snr_range = snr_range

        # 从HDF5加载数据
        signals, labels, snrs = self._load_h5()

        super().__init__(signals=signals, labels=labels, snrs=snrs, transform=transform)

    def _load_h5(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """从HDF5文件加载数据。"""
        with h5py.File(self.h5_file, 'r') as f:
            signals = f['/signals'][:]
            labels_signal_type = f['/signal_type'][:]
            labels_SNR = f['/SNR'][:]

        signals = torch.tensor(signals, dtype=torch.float32)
        # 转换成[N, 2, T]格式的数据
        if signals.dim() == 2 and signals.shape[1] == 2048:
            I = signals[:, 0::2]
            Q = signals[:, 1::2]
            signals = torch.stack([I, Q], dim=1)

        labels = []
        classes = {b'ACARS': 0, b'Link11-SLEW': 1, b'MS110A': 2, b'MS110B': 3,
                   b'MS110C': 4, b'MS141A': 5, b'N4285': 6, b'N4538': 7}
        for label in labels_signal_type:
            labels.append(classes[label[0]])

        labels = torch.tensor(labels, dtype=torch.long)
        snrs = torch.tensor(labels_SNR, dtype=torch.int).reshape(-1)

        if self.snr_range is not None:
            min_snr, max_snr = self.snr_range
            mask = (snrs >= min_snr) & (snrs <= max_snr)
            signals = signals[mask]
            labels = labels[mask]
            snrs = snrs[mask]

        return signals, labels, snrs


class RMLExtractDataset(Dataset):
    """RML（Radio Machine Learning）数据集的数据集类。

    支持的数据集: 2016.10a, 2016.10b, RML22, 2018.01a

    Args:
        root: 包含数据集文件的根目录
        dataset: 数据集名称 ('2016.10a', '2016.10b', 'RML22', '2018.01a')
        transform: 可选的要应用的增强操作
        num_classes: 要包含的调制类别数量
        snr_range: SNR值范围 [min_snr, max_snr]，如 [-10, 10] 表示选择SNR在-10到10之间的样本
    """

    DATASET_FILES = {
        '2016.10a': 'RML2016.10a_dict.pkl',
        '2016.10b': 'RML2016.10b.dat',
        'RML22': 'RML22.01A',  # 你的 RML22 文件夹里的实际文件名
        '2018.01a': 'GOLD_XYZ_OSC.0001_1024.hdf5'
    }

    DATASET_CLASSES = {
        '2016.10a': {b'QAM16': 0, b'QAM64': 1, b'8PSK': 2, b'WBFM': 3, b'BPSK': 4,
                     b'CPFSK': 5, b'AM-DSB': 6, b'GFSK': 7, b'PAM4': 8, b'QPSK': 9, b'AM-SSB': 10},
        '2016.10b': {b'QAM16': 0, b'QAM64': 1, b'8PSK': 2, b'WBFM': 3, b'BPSK': 4,
                     b'CPFSK': 5, b'AM-DSB': 6, b'GFSK': 7, b'PAM4': 8, b'QPSK': 9},
        'RML22': {'QAM16': 0, 'QAM64': 1, '8PSK': 2, 'WBFM': 3, 'BPSK': 4,
                  'CPFSK': 5, 'AM-DSB': 6, 'GFSK': 7, 'PAM4': 8, 'QPSK': 9, 'AM-SSB': 10},
        '2018.01a': {b'00K': 0, b'4ASK': 1, b'8ASK': 2, b'BPSK': 3, b'QPSK': 4,
                     b'8PSK': 5, b'16PSK': 6, b'32PSK': 7, b'16APSK': 8, b'32APSK': 9,
                     b'64APSK': 10, b'128APSK': 11, b'16QAM': 12, b'32QAM': 13, b'64QAM': 14,
                     b'128QAM': 15, b'256QAM': 16, b'AM-SSB-WC': 17, b'AM-SSB-SC': 18,
                     b'AM-DSB-WC': 19, b'AM-DSB-SC': 20, b'FM': 21, b'GMSK': 22, b'OQPSK': 23}
    }

    def __init__(
        self,
        root: str,
        dataset: str,
        transform: Optional[Any] = None,
        num_classes: Optional[int] = None,
        snr_range: Optional[Tuple[int, int]] = None
    ):
        self.root = root
        self.dataset = dataset
        self.transform = transform
        self.num_classes = num_classes
        self.snr_range = snr_range

        if dataset not in self.DATASET_FILES:
            raise ValueError(f"不支持的数据集: {dataset}。支持的数据集: {list(self.DATASET_FILES.keys())}")

        self.file_path = os.path.join(root, self.DATASET_FILES[dataset])
        self.classes = self.DATASET_CLASSES[dataset]

        signals, labels, snrs, self.snrs_list, self.mods = self._load_dataset()
        '''
        # 按类别数量过滤
        if num_classes is not None:
            mask = labels < num_classes
            signals = signals[mask]
            labels = labels[mask]
            snrs = snrs[mask]
        
        # 按SNR范围过滤
        if snr_range is not None:
            min_snr, max_snr = snr_range
            mask = (snrs >= min_snr) & (snrs <= max_snr)
            signals = signals[mask]
            labels = labels[mask]
            snrs = snrs[mask]
        '''
        self.signals = signals
        self.labels = labels
        self.snrs = snrs


    def _load_dataset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List, List]:
        """从RML数据集加载数据。"""
        if self.dataset in ['2016.10a', '2016.10b', 'RML22']:
            return self._load_pkl_dataset()
        elif self.dataset == '2018.01a':
            return self._load_hdf5_dataset()

    def _load_pkl_dataset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List, List]:
        """加载pickle格式的数据集。"""
        with open(self.file_path, 'rb') as f:
            dataset = pickle.load(f, encoding='bytes')

        snrs, mods = map(
            lambda j: sorted(list(set(map(lambda x: x[j], dataset.keys())))),
            [1, 0]
        )

        mods = list(self.classes.keys())  # 选择的调制类型集合

        signals = []
        labels = []
        snr_list = []

        for mod in mods:
            for snr in snrs:
                if self.snr_range[0] <= snr <= self.snr_range[1]:
                    signals.append(dataset[(mod, snr)])
                    for _ in range(dataset[(mod, snr)].shape[0]):
                        labels.append(mod)
                        snr_list.append(snr)

        signals = np.vstack(signals)
        signals = torch.from_numpy(signals.astype(np.float32))

        labels = [self.classes[i] for i in labels]
        labels = np.array(labels, dtype=np.int64)
        labels = torch.from_numpy(labels)

        snr_list = np.array(snr_list, dtype=np.int64)
        snr_list = torch.from_numpy(snr_list)

        snrs = list(np.unique(snr_list))

        return signals, labels, snr_list, snrs, mods

    def _load_hdf5_dataset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List, List]:
        """加载HDF5格式的数据集（2018.01a）。"""
        classes_screen = {b'00K': 0, b'4ASK': 1, b'8ASK': 2, b'BPSK': 3, b'QPSK': 4,
                     b'8PSK': 5, b'16PSK': 6, b'32PSK': 7, b'16APSK': 8,
                     b'64APSK': 10, b'128APSK': 11, b'16QAM': 12, b'32QAM': 13, b'64QAM': 14,
                     b'128QAM': 15, b'256QAM': 16, b'AM-SSB-WC': 17, b'AM-SSB-SC': 18,
                     b'AM-DSB-WC': 19, b'AM-DSB-SC': 20, b'FM': 21, b'GMSK': 22, b'OQPSK': 23}
        # classes_screen = {b'256QAM': 0, b'128APSK': 1, b'128QAM': 2, b'AM-SSB-WC': 3, b'AM-SSB-SC': 4,
        #                   b'64APSK': 5, b'64QAM': 6, b'FM': 7, b'BPSK': 8, b'QPSK': 9, b'OQPSK': 10, b'8PSK': 11,
        #                   b'00K': 12, b'32QAM': 13, b'4ASK': 14, b'16APSK': 15, b'32APSK': 16, b'AM-DSB-WC': 17,
        #                   b'16PSK': 18, b'AM-DSB-SC': 19, b'32PSK': 20, b'GMSK': 21, b'8ASK': 22, b'16QAM': 23}

        with h5py.File(self.file_path, 'r') as f:
            choice_label = list(classes_screen.values())
            if self.num_classes is not None:
                choice_label = choice_label[:self.num_classes]

            signals = []
            labels = []
            snrs = []

            # 2018.01a has 26 SNR levels: -20, -18, ..., 28, 30
            # Each class has 4096 samples per SNR level
            n_snr_levels = 26
            snr_list = np.arange(-20, 31, 2)

            for idx, k in enumerate(choice_label):
                for snr_idx, snr in enumerate(snr_list):
                    if self.snr_range[0] <= snr <= self.snr_range[1]:

                        start_id = 4096 * (n_snr_levels * k + snr_idx)
                        end_id = start_id + 4096
                        signals.append(f['X'][start_id:end_id])
                        labels.append([idx] * 4096)
                        snrs.append(f['Z'][start_id:end_id])

            # 预分配单块缓冲逐段拷贝（等价于 np.concatenate(...).astype(float32)，
            # 但避免 concatenate+astype 两次整份拷贝：2018a 全 SNR 下原写法
            # 峰值 ~56GB（list 18.7 + concat 18.7 + astype 18.7），64GB 机器会
            # ArrayMemoryError；预分配后峰值 ~19GB）
            n_total = sum(s.shape[0] for s in signals)
            buf = np.empty((n_total,) + signals[0].shape[1:], dtype=np.float32)
            off = 0
            for s in signals:
                buf[off:off + s.shape[0]] = s
                off += s.shape[0]
            signals = torch.from_numpy(buf)  # [N, 1024, 2] float32
            signals = signals.permute(0, 2, 1)  # [N, 2, 1024]

            labels = np.concatenate(labels, axis=0)
            labels = torch.from_numpy(labels.astype(np.int64))

            snrs = np.concatenate(snrs)
            snrs = snrs.reshape(-1)
            snrs = torch.from_numpy(snrs)
            snrs_unique = list(np.unique(snrs))

            mods = list(classes_screen.keys())

            if self.num_classes is not None:
                mods = mods[:self.num_classes]

        return signals, labels, snrs, snrs_unique, mods

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        signal = self.signals[idx]

        if self.transform:
            signal = self.transform(signal)

        if self.labels is not None and self.snrs is not None:
            return signal, self.labels[idx], self.snrs[idx]
        elif self.labels is not None:
            return signal, self.labels[idx]
        else:
            return signal

    def __repr__(self) -> str:
        return f"RMLExtractDataset(dataset={self.dataset}, n_samples={len(self)}, num_classes={self.num_classes})"


# =============================================================================
# DataLoader封装
# =============================================================================

class SignalDataLoader:
    """信号数据集的DataLoader封装类，提供辅助方法。

    示例:
        dataloader = SignalDataLoader(
            dataset,
            batch_size=256,
            shuffle=True,
            num_workers=4
        )

        for signal, label, snr in dataloader:
            # 训练循环
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 256,
        shuffle: bool = False,
        num_workers: int = 0,
        drop_last: bool = True,
        pin_memory: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.drop_last = drop_last
        self.pin_memory = pin_memory

        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last,
            pin_memory=pin_memory
        )

    def __iter__(self):
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)

    @property
    def device(self):
        """获取合适的设备（如果可用则返回cuda）。"""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 辅助函数
# =============================================================================


def create_train_val_test_split(
    Signals: torch.Tensor,
    Labels: torch.Tensor,
    SNRs: torch.Tensor,
    snrs: List[str],
    mods: List[str],
    logger,
    val_size: float = 0.2,
    test_size: float = 0.2,
) -> Tuple[Tuple, Tuple, Tuple, np.ndarray]:
    """将数据集划分为训练集、验证集和测试集。

    Args:
        signals: 信号张量 [N, 2, T]
        labels: 标签张量 [N]
        snrs: SNR张量 [N]
        val_size: 验证集比例。默认: 0.2
        test_size: 测试集比例。默认: 0.2
        random_seed: 随机种子。默认: 42

    Returns:
        包含以下内容的元组:
            ((训练信号, 训练标签, 训练SNR),
             (验证信号, 验证标签, 验证SNR),
             (测试信号, 测试标签, 测试SNR),
             测试索引)
    """
    global test_idx
    n_examples = Signals.shape[0]
    n_train = int(n_examples * (1 - val_size - test_size))

    train_idx = []
    test_idx = []
    val_idx = []

    Slices_list = np.linspace(0, n_examples, num=len(mods) * len(snrs) + 1)

    for k in range(0, Slices_list.shape[0] - 1):
        train_idx_subset = np.random.choice(
            range(int(Slices_list[k]), int(Slices_list[k + 1])), size=int(n_train / (len(mods) * len(snrs))),
            replace=False)
        Test_Val_idx_subset = list(set(range(int(Slices_list[k]), int(Slices_list[k + 1]))) - set(train_idx_subset))
        test_idx_subset = np.random.choice(Test_Val_idx_subset,
                                           # size=int(
                                           #     (n_examples - n_train) * test_size / (
                                           #             (len(mods) * len(snrs)) * (test_size + val_size))),
                                           size=int((n_examples - n_train) / (len(mods) * len(snrs))
                                                    * (test_size / (test_size + val_size))),
                                           replace=False)
        val_idx_subset = list(set(Test_Val_idx_subset) - set(test_idx_subset))

        train_idx = np.hstack([train_idx, train_idx_subset])
        val_idx = np.hstack([val_idx, val_idx_subset])
        test_idx = np.hstack([test_idx, test_idx_subset])

    train_idx = train_idx.astype('int64')
    val_idx = val_idx.astype('int64')
    test_idx = test_idx.astype('int64')

    Signals_train = Signals[train_idx]
    Labels_train = Labels[train_idx]
    SNRs_train = SNRs[train_idx]

    Signals_val = Signals[val_idx]
    Labels_val = Labels[val_idx]
    SNRs_val = SNRs[val_idx]

    Signals_test = Signals[test_idx]
    Labels_test = Labels[test_idx]
    SNRs_test = SNRs[test_idx]

    # logger.info(f"Signal_train.shape: {list(Signals_train.shape)}")
    # logger.info(f"Signal_val.shape: {list(Signals_val.shape)}")
    # logger.info(f"Signal_test.shape: {list(Signals_test.shape)}")
    # logger.info('*' * 20)

    print(f"Signal_train.shape: {list(Signals_train.shape)}")
    print(f"Signal_val.shape: {list(Signals_val.shape)}")
    print(f"Signal_test.shape: {list(Signals_test.shape)}")

    return (Signals_train, Labels_train, SNRs_train), \
           (Signals_val, Labels_val, SNRs_val), \
           (Signals_test, Labels_test, SNRs_test), \
            test_idx

# =============================================================================
# 新增：延迟任务数据集（所有任务共享底层数据，不复制）
# =============================================================================

class LazyTaskDataset(Dataset):
    """
    多任务数据集包装器。
    所有任务共享同一份底层 SignalDataset，通过索引子集访问，零数据复制。

    支持 select_label 和 filter_by_snr_range 等操作（返回新的 LazyTaskDataset）。
    """

    def __init__(self, base_dataset: SignalDataset, indices: Optional[List[int]] = None):
        """
        Args:
            base_dataset: 底层 SignalDataset（包含所有任务的完整数据）
            indices: 该任务可见的样本索引列表。若为 None，则使用全部数据。
        """
        self.base_dataset = base_dataset
        self.indices = indices if indices is not None else list(range(len(base_dataset)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        real_idx = self.indices[idx]
        return self.base_dataset[real_idx]

    def select_label(self, label_num: int) -> 'LazyTaskDataset':
        """筛选标签值小于 label_num 的样本，返回新的 LazyTaskDataset（不复制数据）"""
        # 遍历底层数据集，收集符合条件的索引
        new_indices = []
        labels = self.base_dataset.labels  # 直接访问底层标签
        for idx in self.indices:
            if labels[idx] < label_num:
                new_indices.append(idx)
        return LazyTaskDataset(self.base_dataset, new_indices)

    def filter_by_snr_range(self, snr_range: Tuple[int, int]) -> 'LazyTaskDataset':
        """按 SNR 范围过滤，返回新的 LazyTaskDataset（不复制数据）"""
        new_indices = []
        snrs = self.base_dataset.snrs
        min_snr, max_snr = snr_range
        for idx in self.indices:
            if min_snr <= snrs[idx] <= max_snr:
                new_indices.append(idx)
        return LazyTaskDataset(self.base_dataset, new_indices)

    def set_transform(self, transform: Optional[Compose]) -> 'LazyTaskDataset':
        """设置该任务的 transform（修改底层引用，不影响其他任务）"""
        # 注意：这里创建一个新的 SignalDataset 包装器，共享数据但不同 transform
        # 实际上，更好的做法是在 DataLoader 时动态应用 transform
        # 为简化，这里返回一个带 transform 的新视图
        new_base = SignalDataset(
            signals=self.base_dataset.signals,
            labels=self.base_dataset.labels,
            snrs=self.base_dataset.snrs,
            transform=transform
        )
        return LazyTaskDataset(new_base, self.indices.copy())

    def to_tuple(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """仅在需要时（如调试）导出为元组。注意：这会触发内存分配！"""
        signals = torch.stack([self.base_dataset.signals[idx] for idx in self.indices])
        labels = torch.stack([self.base_dataset.labels[idx] for idx in self.indices])
        snrs = torch.stack([self.base_dataset.snrs[idx] for idx in self.indices])
        return signals, labels, snrs

    @property
    def signals(self):
        """兼容属性访问（返回底层张量，不切片）"""
        return self.base_dataset.signals

    @property
    def labels(self):
        """兼容属性访问"""
        # 返回该任务可见的标签子集（按需切片）
        return self.base_dataset.labels[self.indices]

    @property
    def snrs(self):
        """兼容属性访问"""
        return self.base_dataset.snrs[self.indices]

    def __repr__(self) -> str:
        return f"LazyTaskDataset(n_samples={len(self)}, base_dataset={self.base_dataset})"


# =============================================================================
# 修改：create_multi_task_split 返回 LazyTaskDataset 列表
# =============================================================================

def create_multi_task_split(
        train_set: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        n_tasks: int
) -> List[LazyTaskDataset]:
    """将训练数据划分为多个任务，所有任务共享底层数据。

    Args:
        train_set: 包含 (信号, 标签, SNR) 的元组
        n_tasks: 要划分成的任务数量

    Returns:
        LazyTaskDataset 列表，每个任务共享同一份底层 SignalDataset
    """

    signals, labels, snrs = train_set

    # 创建统一的底层 SignalDataset（所有任务共享）
    base_dataset = SignalDataset(signals=signals, labels=labels, snrs=snrs)

    # 转换为 numpy 以便分组（labels 和 snrs 在 CPU 上）
    labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else labels
    snrs_np = snrs.numpy() if isinstance(snrs, torch.Tensor) else snrs

    # 按 (label, snr) 分组收集索引
    label_snr_groups = defaultdict(list)
    for idx in range(len(signals)):
        label = int(labels_np[idx])
        snr = int(snrs_np[idx])
        label_snr_groups[(label, snr)].append(idx)

    # 初始化每个任务的索引列表
    task_indices = [[] for _ in range(n_tasks)]

    # 对每个 (label, snr) 组合，均匀分配到 n_tasks
    for (label, snr), indices in label_snr_groups.items():
        random.shuffle(indices)
        n_samples = len(indices)
        base_count = n_samples // n_tasks
        remainder = n_samples % n_tasks

        start = 0
        for task_id in range(n_tasks):
            count = base_count + (1 if task_id < remainder else 0)
            end = start + count
            task_indices[task_id].extend(indices[start:end])
            start = end

    # 构建 LazyTaskDataset（共享底层数据，只保存索引）
    task_datasets = []
    for task_id in range(n_tasks):
        task_datasets.append(LazyTaskDataset(base_dataset, task_indices[task_id]))

    return task_datasets

# 保留独立函数，但内部调用 LazyTaskDataset 的方法
def select_label(
        dataset: Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], LazyTaskDataset],
        label_num: int
) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], LazyTaskDataset]:
    """选择标签值小于 label_num 的样本。

    支持两种输入：
        - 元组 (signals, labels, snrs)：返回过滤后的元组
        - LazyTaskDataset：返回新的 LazyTaskDataset（不复制数据）
    """
    if isinstance(dataset, LazyTaskDataset):
        return dataset.select_label(label_num)

    # 兼容旧版元组输入
    signal, label, snr = dataset
    mask = label < label_num
    return signal[mask], label[mask], snr[mask]

# =============================================================================
# 使用示例
# =============================================================================

if __name__ == '__main__':
    import time

    file_name = 'G:/datasets/protocol/TestData1_awgn_STPos0_WLen2048'

    dataset = H5SignalDataset(h5_file=file_name, snr_range=(-10, 10))
    signals, labels, snrs = dataset.signals, dataset.labels, dataset.snrs
    print(torch.unique(labels))
    print(torch.unique(snrs))

    train_data, val_data, test_data, test_idx = create_train_val_test_split(
        Signals=signals,
        Labels=labels,
        SNRs=snrs,
        snrs=torch.unique(snrs),
        mods=torch.unique(labels),
        logger=None,
        )

    signals, labels, snrs = train_data

    for label in torch.unique(labels):
        for s in torch.unique(snrs):
            print(f"label: {label} | snr:{s} | num: {torch.sum((labels==label) & (snrs==s))}")
    '''

    file_name = 'G:/datasets/RML'
    dataset = RMLExtractDataset(
        root=file_name,
        dataset='RML22',
        num_classes=10,
        snr_range=(0, 20),
    )

    train_data, val_data, test_data, test_idx = create_train_val_test_split(
        Signals=dataset.signals,
        Labels=dataset.labels,
        SNRs=dataset.snrs,
        snrs=dataset.snrs_list,
        mods=dataset.mods,
        logger=None,
        val_size=0.2,
        test_size=0.2,
    )

    print(f"dataset.mods:{dataset.mods}")
    print(f"dataset.snrs_list:{dataset.snrs_list}")

    # --------- split different tasks --------------
    RML_train_task = create_multi_task_split(train_data, n_tasks=1)
    train_task = select_label(RML_train_task[0], label_num=10)
    # train_task = SignalDataset(*train_task)
    # train_loader = SignalDataLoader(train_task, batch_size=args.batch_size,
    #                                 shuffle=True, num_workers=args.num_workers)

    signals, labels, snrs = train_task

    for label in torch.unique(labels):
        for s in torch.unique(snrs):
            print(f"label: {label} | snr:{s} | num: {torch.sum((labels == label) & (snrs == s))}")
    '''


