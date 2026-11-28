# -*- coding: utf-8 -*-
"""read_protocol_h5.py — 读取协议数据集 h5 文件（信号 + 标签）。依赖：h5py、numpy。"""
import h5py
import numpy as np

# 8 类协议 → 标签
CLASSES = {b'ACARS': 0, b'Link11-SLEW': 1, b'MS110A': 2, b'MS110B': 3,
           b'MS110C': 4, b'MS141A': 5, b'N4285': 6, b'N4538': 7}


def load_protocol_h5(h5_file):
    """返回 signals [N,2,1024] float32（I/Q 两路）、labels [N] int64（0~7）、snrs [N] int32（-10~10 dB）。"""
    with h5py.File(h5_file, 'r') as f:
        raw = f['/signals'][:]              # [N, 2048]，I/Q 交错存储（偶数=I，奇数=Q）
        signal_type = f['/signal_type'][:]  # 类别字节串，每行第 0 个元素有效
        snrs = f['/SNR'][:].reshape(-1).astype(np.int32)

    signals = np.stack([raw[:, 0::2], raw[:, 1::2]], axis=1).astype(np.float32)
    labels = np.array([CLASSES[row[0]] for row in signal_type], dtype=np.int64)
    return signals, labels, snrs


if __name__ == '__main__':
    signals, labels, snrs = load_protocol_h5('TestData4_awgn_STPos0_WLen2048.h5')
    print('signals:', signals.shape, ' labels:', labels.shape, ' snrs:', snrs.shape)
    for name, cid in sorted(CLASSES.items(), key=lambda x: x[1]):
        print('  %d = %-12s %d 条' % (cid, name.decode(), (labels == cid).sum()))
