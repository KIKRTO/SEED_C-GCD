import os
import re
import sys
import matplotlib.pyplot as plt


def parse_log(file_path):
    """解析日志文件，提取 Stage 1~3 的 Per-SNR Accuracy 数据"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"错误：文件 '{file_path}' 不存在，请检查路径。")
        return {}

    stages_data = {}
    current_stage = None
    i = 0
    total_lines = len(lines)

    while i < total_lines:
        line = lines[i].strip()
        stage_match = re.search(r'stage\s*:\s*(\d+)', line, re.IGNORECASE)
        if stage_match:
            stage_num = int(stage_match.group(1))
            if 1 <= stage_num <= 3:  # 只关注 Stage 1~3
                current_stage = stage_num
                stages_data.setdefault(current_stage, {'snr': [], 'old': [], 'seen': [], 'new': [], 'overall': []})

        if 'Per-SNR Accuracy' in line and current_stage is not None:
            snr_pattern = re.compile(
                r'SNR\s+(\d+)\s*dB\s*:\s*old\s+([\d.]+)%\s*\|\s*seen\s+([\d.]+)%\s*\|\s*new\s+([\d.]+)%\s*\|\s*overall\s+([\d.]+)%'
            )
            j = i + 1
            snr_vals, old_vals, seen_vals, new_vals, overall_vals = [], [], [], [], []
            while j < total_lines:
                data_line = lines[j].strip()
                m = snr_pattern.search(data_line)
                if m:
                    snr_vals.append(int(m.group(1)))
                    old_vals.append(float(m.group(2)))
                    seen_vals.append(float(m.group(3)))
                    new_vals.append(float(m.group(4)))
                    overall_vals.append(float(m.group(5)))
                    j += 1
                else:
                    break
            if snr_vals:
                stages_data[current_stage]['snr'] = snr_vals
                stages_data[current_stage]['old'] = old_vals
                stages_data[current_stage]['seen'] = seen_vals
                stages_data[current_stage]['new'] = new_vals
                stages_data[current_stage]['overall'] = overall_vals
                i = j - 1
        i += 1

    return {k: v for k, v in stages_data.items() if k in [1, 2, 3] and v['snr']}


def plot_stages(stages_data, save_name=None):
    sorted_stages = sorted([s for s in stages_data.keys() if s in [1, 2, 3]])
    if not sorted_stages:
        print("未找到 Stage 1~3 的 Per-SNR 数据，请检查日志文件。")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    # 使用高对比度调色板（避免紫色）
    colors = {
        'old': '#1f77b4',  # 蓝色
        'seen': '#ff7f0e',  # 橙色
        'new': '#2ca02c',  # 绿色
        'overall': '#d62728'  # 红色
    }
    markers = {'old': 'o', 'seen': 's', 'new': '^', 'overall': 'D'}

    for idx, stage in enumerate(sorted_stages):
        ax = axes[idx]
        data = stages_data[stage]
        snr = data['snr']
        for key in ['old', 'seen', 'new', 'overall']:
            ax.plot(snr, data[key], label=key.capitalize(),
                    color=colors[key], marker=markers[key], linewidth=2, markersize=5)
        ax.set_title(f'Stage {stage}', fontsize=13)
        ax.set_xlabel('SNR (dB)', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_xticks(snr)
        ax.set_xlim(min(snr) - 1, max(snr) + 1)
        ax.set_ylim(0, 105)
        ax.legend(loc='lower left', fontsize=10, framealpha=0.9)

    if save_name is not None:
        save_path = './picture/' + save_name + '.png'
    else:
        save_path = 'stage1_3_high_contrast.png'

    # 自动创建保存目录，避免目录不存在时报错
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    # plt.show()


if __name__ == "__main__":
    # 请修改为您的 log.txt 绝对路径
    FILE_PATH = r'G:\process\Proposed-ours-final\results\0dB\2016.10b\log.txt'  # Windows
    # FILE_PATH = '/home/username/project/log.txt'    # Linux/Mac

    if len(sys.argv) > 1:
        FILE_PATH = sys.argv[1]

    print(f"正在读取文件: {FILE_PATH}")
    data = parse_log(FILE_PATH)
    if data:
        print(f"成功解析 Stage 1~3 的数据")
        plot_stages(data)
    else:
        print("解析失败，请检查日志文件是否包含 Stage 1~3 的 Per-SNR Accuracy 数据。")