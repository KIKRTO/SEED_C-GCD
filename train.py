import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import math
import numpy as np
from tqdm import tqdm
from models.density import (calculate_density_batch, find_density_peaks, nms_density_peaks)
from utils import *
from models.loss import DistillLoss, SupConLoss, convert_label_to_similarity, CircleLoss
from models.AWN_net import *
from data.signal_dataset import SignalDataset
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class density_choose:
    def __init__(self, logger, args):
        super(density_choose, self).__init__()

        self.args = args
        self.logger = logger
        self.device = args.device
        # Memory buffer (Set R)
        self.memory_signals = None
        self.memory_labels = None
        self.exemplars_per_class = args.exemplars_per_class

        self.K = args.K
        self.K_d = args.K_d

    def update_memory_buffer(
            self,
            model,
            train_loader,
            num_classes=None,
            save_selected_indices_path=None,
            holdout_model=None,
    ):
        """更新记忆缓冲区R用于回放（支持难例补充）

        Args:
            save_selected_indices_path: 如果提供，会保存每类选中的样本在原始 train_loader 中的全局索引。
            holdout_model: CSReL（peak_plus_csrel）所需的 holdout 模型；提供时计算
                每样本 reducible loss = CE(x;当前模型) - CE(x;holdout)。
        """
        model.eval()
        use_csrel = getattr(self.args, 'memory_selection', '') == 'peak_plus_csrel' \
            and holdout_model is not None

        # Collect features, labels, confidences, logits and SNR
        all_signals = []
        all_features = []
        all_labels = []
        all_confidences = []
        all_logits = []
        all_snr = []
        all_global_indices = []
        all_reducible = []
        memory_signals = []
        memory_labels = []

        with torch.no_grad():  # 关键：阻止梯度计算和计算图构建
            train_loader = tqdm(train_loader, desc="extracting features")
            global_offset = 0
            for idx, batch in enumerate(train_loader):
                signal, label, snr = batch
                # Use first view only
                signal = signal[0].to(self.device)
                label = label.to(self.device)
                snr = snr.to(self.device)

                feature, logits = model(signal)
                probs = F.softmax(logits, dim=-1)
                max_probs, predicted = torch.max(probs, dim=-1)

                batch_size = signal.size(0)
                global_indices = torch.arange(global_offset, global_offset + batch_size)
                global_offset += batch_size

                all_signals.append(signal.cpu())
                all_features.append(feature.cpu())
                all_confidences.append(max_probs.cpu())
                all_logits.append(logits.cpu())
                all_snr.append(snr.cpu())
                all_global_indices.append(global_indices)

                if self.args.stage_id == 0:
                    all_labels.extend(label)
                else:
                    label = predicted.cpu()
                    all_labels.extend(label)

                if use_csrel:
                    # CSReL reducible loss：同一（伪）标签下当前模型与 holdout 的 CE 差。
                    # holdout 只在当前数据上短训纯 CE，拟合更充分；
                    # ReL 大 = 当前模型对该样本"仍可约减的损失"大 = 最值得回放
                    ce_labels = label.to(self.device)
                    ce_model = F.cross_entropy(logits.float(), ce_labels, reduction='none')
                    _, holdout_logits = holdout_model(signal)
                    ce_holdout = F.cross_entropy(holdout_logits.float(), ce_labels, reduction='none')
                    all_reducible.append((ce_model - ce_holdout).cpu())

        all_signals = torch.cat(all_signals, dim=0)
        all_features = torch.cat(all_features, dim=0)
        all_labels = torch.tensor(all_labels)
        all_confidences = torch.cat(all_confidences, dim=0)
        all_logits = torch.cat(all_logits, dim=0)
        all_snr = torch.cat(all_snr, dim=0)
        all_global_indices = torch.cat(all_global_indices, dim=0)
        if use_csrel:
            all_reducible = torch.cat(all_reducible, dim=0)
            self.logger.info(
                f"CSReL reducible loss: mean={all_reducible.mean():.4f}, "
                f"std={all_reducible.std():.4f}, min={all_reducible.min():.4f}, "
                f"max={all_reducible.max():.4f}"
            )
        else:
            all_reducible = None

        # 伪标签净化门控：stage>0 时 all_labels 为伪标签，每类丢弃类内
        # 置信度（max-prob）最低的分位候选（--pseudo_conf_gate = 丢弃分位，
        # 如 0.3 = 每类丢最低的 30%）——针对伪标签噪声污染回放的问题
        #（2018a 遗忘矩阵：早期增量难类全程 13--34% 的元凶）。
        # 必须用类内分位数而非绝对阈值：DINO 平坦 softmax 下平均
        # max-prob 仅约 0.18（见 12.20 节校准分析），绝对阈值会清空记忆库。
        # 0（默认）时关闭，行为与之前完全一致。
        conf_gate = getattr(self.args, 'pseudo_conf_gate', 0.0)
        if self.args.stage_id > 0 and conf_gate > 0:
            keep = torch.ones(len(all_confidences), dtype=torch.bool)
            for k in range(num_classes):
                cmask = all_labels == k
                n_k = int(cmask.sum())
                if n_k == 0:
                    continue
                thr_k = torch.quantile(all_confidences[cmask].float(), conf_gate)
                keep[cmask] = all_confidences[cmask] >= thr_k
            n_drop = int((~keep).sum())
            self.logger.info(
                f"Pseudo-label gate (per-class bottom quantile {conf_gate:.2f}): "
                f"dropped {n_drop}/{len(keep)} candidates "
                f"({100.0 * n_drop / max(len(keep), 1):.1f}%)"
            )
            all_signals = all_signals[keep]
            all_features = all_features[keep]
            all_labels = all_labels[keep]
            all_confidences = all_confidences[keep]
            all_logits = all_logits[keep]
            all_snr = all_snr[keep]
            all_global_indices = all_global_indices[keep]
            if all_reducible is not None:
                all_reducible = all_reducible[keep]

        # 全局动态 budget 参数
        min_quota = getattr(self.args, 'min_quota', 20)
        difficulty_strategy = getattr(self.args, 'difficulty_strategy', 'confidence')
        budget_ratio = getattr(self.args, 'budget_ratio', 1.0)
        total_budget = int(self.exemplars_per_class * num_classes * budget_ratio)

        # 防止 min_quota 设置过高导致总 budget 不足
        effective_min_quota = min(min_quota, total_budget // num_classes) if num_classes > 0 else 0
        min_quota = effective_min_quota

        self.logger.info(
            f"Dynamic budget config: total_budget={total_budget}, "
            f"budget_ratio={budget_ratio:.2f}, min_quota={min_quota}, "
            f"difficulty_strategy={difficulty_strategy}"
        )

        if difficulty_strategy == 'mixed':
            w_conf = getattr(self.args, 'w_conf', 0.5)
            w_confusion = getattr(self.args, 'w_confusion', 0.3)
            w_scarcity = getattr(self.args, 'w_scarcity', 0.2)
            self.logger.info(
                f"Mixed difficulty weights: w_conf={w_conf:.2f}, "
                f"w_confusion={w_confusion:.2f}, w_scarcity={w_scarcity:.2f}"
            )

        # 第一阶段：收集每类的 density peak 数量和难度分数
        class_info = {}
        selected_indices_to_save = {}
        for k in range(num_classes):
            class_mask = all_labels == k
            class_signals = all_signals[class_mask]
            class_features = all_features[class_mask]
            class_confidences = all_confidences[class_mask]
            class_global_indices = all_global_indices[class_mask]

            if len(class_signals) == 0:
                continue

            # 预测熵：用于 peak_plus_lossfill 的高损失（难例）补充。
            # 注意 stage>0 时 all_labels 为伪标签，CE loss 退化为
            # -log p(伪标签) == -置信度，区分不出"混淆"；预测熵是此设定下
            # 真正有效的不确定性/难例判据
            class_probs_sel = F.softmax(all_logits[class_mask].to(self.device).float(), dim=-1)
            class_entropies = -(class_probs_sel * torch.log(class_probs_sel + 1e-8)).sum(dim=1).cpu()

            # top1-top2 margin：用于 peak_plus_boundary 的类内边界样本补充
            #（margin 小 = 预测在两类间摇摆 = 靠近决策边界）
            sorted_probs_sel, _ = torch.sort(class_probs_sel, dim=1, descending=True)
            if sorted_probs_sel.shape[1] >= 2:
                class_margins = (sorted_probs_sel[:, 0] - sorted_probs_sel[:, 1]).cpu()
            else:
                class_margins = torch.ones(len(class_probs_sel))

            # Calculate densities
            densities, knn_indices = calculate_density_batch(
                class_features.to(self.device),
                self.K,
                self.K_d,
                batch_size=64,
            )
            densities = densities.cpu()
            knn_indices = knn_indices.cpu()

            # Find density peaks
            density_peaks = find_density_peaks(knn_indices, densities, self.K)

            # Apply NMS
            density_peaks = nms_density_peaks(density_peaks, knn_indices, densities,
                                              iou_threshold=self.args.iou_threshold)

            # 计算难度分数
            if difficulty_strategy == 'confidence':
                # 平均置信度越低越难
                difficulty = 1.0 - class_confidences.mean().item()
            elif difficulty_strategy == 'distance':
                # 类内平均距离越大越难
                centroid = class_features.mean(dim=0)
                difficulty = torch.norm(class_features - centroid, dim=1).mean().item()
            elif difficulty_strategy == 'variance':
                # 类内特征方差越大越难
                difficulty = class_features.var(dim=0).mean().item()
            elif difficulty_strategy == 'mixed':
                # 组合三项：低置信度、类间混淆、peak 稀少度
                mean_conf = class_confidences.mean().item()
                class_logits = all_logits[class_mask]
                class_probs = F.softmax(class_logits.to(self.device), dim=-1)
                sorted_probs, _ = torch.sort(class_probs, dim=1, descending=True)
                fix_confusion = getattr(self.args, 'fix_mixed_confusion', False)
                if sorted_probs.shape[1] >= 2:
                    # top1-top2 margin：margin 大 = 类易分；混淆度应为 1 - margin
                    margin = (sorted_probs[:, 0] - sorted_probs[:, 1]).mean().item()
                    confusion = (1.0 - margin) if fix_confusion else margin
                else:
                    confusion = 0.0
                peak_scarcity = 1.0 / (len(density_peaks) + 1)
                w_conf = getattr(self.args, 'w_conf', 0.5)
                w_confusion = getattr(self.args, 'w_confusion', 0.3)
                w_scarcity = getattr(self.args, 'w_scarcity', 0.2)
                difficulty = (w_conf * (1.0 - mean_conf) +
                              w_confusion * confusion +
                              w_scarcity * peak_scarcity)
                if fix_confusion:
                    self.logger.info(
                        "Mixed difficulty: confusion sign FIX enabled "
                        "(confusion = 1 - margin)"
                    )
            else:
                difficulty = 1.0 - class_confidences.mean().item()

            class_info[k] = {
                'signals': class_signals,
                'features': class_features,
                'labels': all_labels[class_mask],
                'confidences': class_confidences,
                'entropies': class_entropies,
                'margins': class_margins,
                'reducible': all_reducible[class_mask] if all_reducible is not None else None,
                'densities': densities,
                'knn_indices': knn_indices,
                'density_peaks': density_peaks,
                'difficulty': max(difficulty, 1e-6),
                'num_samples': len(class_signals),
                'snr': all_snr[class_mask],
                'global_indices': class_global_indices,
            }

        if len(class_info) == 0:
            return

        # 第二阶段：按难度分配 quota
        difficulties = torch.tensor([info['difficulty'] for info in class_info.values()], dtype=torch.float)
        weights = difficulties / difficulties.sum()

        quotas = {}
        remaining_budget = total_budget

        # 先保证每类下限
        for k in class_info:
            quotas[k] = min_quota
            remaining_budget -= min_quota

        # 剩余 budget 按难度权重分配
        keys = list(class_info.keys())
        if remaining_budget > 0:
            for k in keys:
                extra = int(remaining_budget * weights[keys.index(k)].item())
                quotas[k] += extra

        # 确保不超过可用样本数
        for k in class_info:
            quotas[k] = min(quotas[k], class_info[k]['num_samples'])

        # 若因上限截断还有剩余 budget，按难度优先级继续补给有空间的类
        total_used = sum(quotas.values())
        while total_used < total_budget:
            remaining = total_budget - total_used
            candidates = [k for k in class_info if quotas[k] < class_info[k]['num_samples']]
            if not candidates:
                break
            candidates.sort(key=lambda k: class_info[k]['difficulty'], reverse=True)
            added = False
            for k in candidates:
                if remaining <= 0:
                    break
                add = min(remaining, class_info[k]['num_samples'] - quotas[k])
                if add > 0:
                    quotas[k] += add
                    remaining -= add
                    added = True
            if not added:
                break
            total_used = sum(quotas.values())

        self.logger.info(
            f"Quota allocation: total_budget={total_budget}, actual_used={sum(quotas.values())}, "
            f"weights_range=[{weights.min():.3f}, {weights.max():.3f}]"
        )

        # 可选：对 peak_plus_kcenter_balanced / adaptive 应用类别平衡约束
        memory_selection = getattr(self.args, 'memory_selection', 'peak_plus_hard')
        adaptive_balance_factor = None
        adaptive_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)

        if memory_selection in ('peak_plus_kcenter_balanced', 'peak_plus_kcenter_adaptive'):
            if memory_selection == 'peak_plus_kcenter_adaptive':
                # 根据类别难度分布自适应决定 balance_factor 和 fill_ratio
                difficulties = torch.tensor([info['difficulty'] for info in class_info.values()])
                diff_max_min = (difficulties.max() / difficulties.min()).item()
                diff_cv = (difficulties.std() / difficulties.mean()).item()
                num_classes = len(class_info)
                avg_quota = total_budget / num_classes

                # 默认 fill_ratio：难度不均时稍微保守
                adaptive_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 0.9)

                # balance_factor 与难度不平衡程度负相关：
                # 越不均衡 → 越需要严格平衡（factor 越小）
                # 基础值 3.0 近似于无约束；adaptive_min_factor 为下限
                base_factor = 3.0
                penalty = (diff_max_min - 1.0)
                if getattr(self.args, 'adaptive_use_cv', False):
                    cv_scale = getattr(self.args, 'adaptive_cv_scale', 5.0)
                    penalty += diff_cv * cv_scale
                min_factor = getattr(self.args, 'adaptive_min_factor', 1.0)
                adaptive_balance_factor = max(min_factor, min(base_factor, base_factor - penalty))

                self.logger.info(
                    f"Adaptive k-center: diff_max_min={diff_max_min:.3f}, diff_cv={diff_cv:.3f}, "
                    f"num_classes={num_classes}, avg_quota={avg_quota:.1f}, "
                    f"balance_factor={adaptive_balance_factor:.2f}, fill_ratio={adaptive_fill_ratio:.2f}, "
                    f"use_cv={getattr(self.args, 'adaptive_use_cv', False)}"
                )
                balance_factor = adaptive_balance_factor
            else:
                balance_factor = getattr(self.args, 'kcenter_balance_factor', 2.0)

            num_classes = len(class_info)
            base_quota = total_budget / num_classes
            max_quota = max(min_quota, int(base_quota * balance_factor))

            freed = 0
            for k in class_info:
                if quotas[k] > max_quota:
                    freed += quotas[k] - max_quota
                    quotas[k] = max_quota

            # 把释放的 budget 按 difficulty 优先补给未达上限的类
            while freed > 0:
                candidates = [k for k in class_info if quotas[k] < min(class_info[k]['num_samples'], max_quota)]
                if not candidates:
                    break
                candidates.sort(key=lambda k: class_info[k]['difficulty'], reverse=True)
                added = False
                for k in candidates:
                    if freed <= 0:
                        break
                    add = min(freed, min(class_info[k]['num_samples'], max_quota) - quotas[k])
                    if add > 0:
                        quotas[k] += add
                        freed -= add
                        added = True
                if not added:
                    break

            self.logger.info(
                f"Balanced quota adjustment: balance_factor={balance_factor}, max_quota={max_quota}, "
                f"actual_used={sum(quotas.values())}"
            )

        # 第三阶段：按 quota 选择样本
        for k, info in class_info.items():
            quota = quotas[k]
            sorted_peaks = sorted(info['density_peaks'],
                                  key=lambda x: info['densities'][x].item(), reverse=True)

            num_peak = min(quota, len(sorted_peaks))
            selected_peaks = sorted_peaks[:num_peak]
            selected_set = set(selected_peaks)

            if memory_selection == 'peak_only':
                # 消融 1：只使用 density peaks，不做难例补充
                supplement_indices = []
                num_supplement = 0
            elif memory_selection == 'igcd_peak_knn':
                # IGCD 原始机制（Zhao & Mac Aodha, ICCV 2023）：每类仅取最高密度单峰，
                # 余量以该峰的 kNN 邻域填满（受 K_d 邻域规模限制，允许欠填——
                # 这正是该机制在特征分散的信号场景覆盖不足的原因）。
                one_peak = sorted_peaks[:1]
                selected_peaks = one_peak
                selected_set = set(one_peak)
                quota_left = max(quota - len(one_peak), 0)
                if quota_left > 0:
                    _knn = [int(j) for j in info['knn_indices'][one_peak[0]].tolist()
                            if int(j) != int(one_peak[0])]
                    supplement_indices = _knn[:quota_left]
                else:
                    supplement_indices = []
                num_supplement = len(supplement_indices)
            elif memory_selection == 'peak_plus_random':
                # peak + 随机补充：用随机样本来填满 quota
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if num_supplement > 0:
                    perm = torch.randperm(len(remaining_indices))
                    supplement_indices = [remaining_indices[i] for i in perm[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_confident_diverse':
                # peak + 高置信度且多样化补充：选置信度高、且离已选 peaks 远的样本
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if num_supplement > 0:
                    remaining_confidences = info['confidences'][remaining_indices]
                    remaining_features = info['features'][remaining_indices]
                    selected_features = info['features'][selected_peaks]

                    # 计算每个剩余样本到已选 peaks 的最小距离
                    dists = torch.cdist(remaining_features, selected_features)
                    min_dists, _ = dists.min(dim=1)

                    # 归一化后求和：高置信度 + 远离 peaks
                    conf_range = remaining_confidences.max() - remaining_confidences.min()
                    dist_range = min_dists.max() - min_dists.min()
                    conf_norm = (remaining_confidences - remaining_confidences.min()) / (conf_range + 1e-8)
                    dist_norm = (min_dists - min_dists.min()) / (dist_range + 1e-8)
                    scores = conf_norm + dist_norm

                    sorted_scores = torch.argsort(scores, descending=True)
                    supplement_indices = [remaining_indices[i] for i in sorted_scores[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_confident_diverse_weighted':
                # peak + 加权版 confident_diverse：通过 w_supp_conf / w_supp_div 调节
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if num_supplement > 0:
                    w_supp_conf = getattr(self.args, 'w_supp_conf', 1.0)
                    w_supp_div = getattr(self.args, 'w_supp_div', 1.0)

                    remaining_confidences = info['confidences'][remaining_indices]
                    remaining_features = info['features'][remaining_indices]
                    selected_features = info['features'][selected_peaks]

                    dists = torch.cdist(remaining_features, selected_features)
                    min_dists, _ = dists.min(dim=1)

                    conf_range = remaining_confidences.max() - remaining_confidences.min()
                    dist_range = min_dists.max() - min_dists.min()
                    conf_norm = (remaining_confidences - remaining_confidences.min()) / (conf_range + 1e-8)
                    dist_norm = (min_dists - min_dists.min()) / (dist_range + 1e-8)
                    scores = w_supp_conf * conf_norm + w_supp_div * dist_norm

                    sorted_scores = torch.argsort(scores, descending=True)
                    supplement_indices = [remaining_indices[i] for i in sorted_scores[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection in ('peak_plus_kcenter', 'peak_plus_kcenter_balanced', 'peak_plus_kcenter_adaptive'):
                # peak + k-center（herding）补充：迭代选离已选集合最远的点
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if memory_selection == 'peak_plus_kcenter_adaptive':
                    kcenter_fill_ratio = adaptive_fill_ratio
                else:
                    kcenter_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)
                num_supplement = int(num_supplement * kcenter_fill_ratio)
                if num_supplement > 0:
                    remaining_features = info['features'][remaining_indices]
                    selected_features = info['features'][selected_peaks]

                    supplement_indices = []
                    current_selected = list(selected_peaks)
                    current_features = selected_features

                    if current_features.shape[0] == 0:
                        # 无峰值锚点（如伪标签净化门控丢弃后类内样本极少）：
                        # 退化为按置信度降序直接取，避免 cdist 空矩阵崩溃
                        order = torch.argsort(
                            info['confidences'][remaining_indices], descending=True)
                        take = [remaining_indices[i] for i in order[:num_supplement].tolist()]
                        supplement_indices.extend(take)
                        num_supplement = 0

                    for _ in range(num_supplement):
                        if len(remaining_indices) == 0:
                            break
                        # 剩余样本到已选集合的最小距离
                        dists = torch.cdist(remaining_features, current_features)
                        min_dists, _ = dists.min(dim=1)
                        farthest_local_idx = int(torch.argmax(min_dists).item())
                        global_idx = remaining_indices[farthest_local_idx]
                        supplement_indices.append(global_idx)

                        # 更新已选集合
                        current_selected.append(global_idx)
                        current_features = torch.cat([
                            current_features,
                            remaining_features[farthest_local_idx].unsqueeze(0)
                        ], dim=0)

                        # 从剩余中移除
                        remaining_features = torch.cat([
                            remaining_features[:farthest_local_idx],
                            remaining_features[farthest_local_idx + 1:]
                        ], dim=0)
                        remaining_indices.pop(farthest_local_idx)
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_lossfill':
                # peak + 高损失（熵）补充：fill 阶段选预测熵最高的样本。
                # 与 peak_plus_kcenter 共享 quota / kcenter_fill_ratio 语义，
                # 仅把"几何覆盖最远"替换为"模型最不确信"，用于隔离
                # 多样性（k-center）与难度（loss/entropy）两种 fill 判据
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                kcenter_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)
                num_supplement = int(num_supplement * kcenter_fill_ratio)
                if num_supplement > 0:
                    remaining_entropies = info['entropies'][remaining_indices]
                    sorted_hard = torch.argsort(remaining_entropies, descending=True)
                    supplement_indices = [remaining_indices[i] for i in sorted_hard[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_csrel':
                # peak + CSReL reducible-loss 补充（ICLR 2025）：fill 选 ReL 最高的样本。
                # ReL = CE(x;当前模型) - CE(x;holdout)，holdout 为同数据上短训纯 CE 的
                # 克隆模型（见 train_holdout_model）。与 peak_plus_kcenter 共享 quota /
                # kcenter_fill_ratio 语义，仅把 fill 排序键换成可约减损失——CSReL 的
                # holdout + ReL 机制保持不变，嵌入本框架做受控对照
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                kcenter_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)
                num_supplement = int(num_supplement * kcenter_fill_ratio)
                if num_supplement > 0 and info['reducible'] is not None:
                    remaining_rel = info['reducible'][remaining_indices]
                    sorted_rel = torch.argsort(remaining_rel, descending=True)
                    supplement_indices = [remaining_indices[i] for i in sorted_rel[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_boundary':
                # peak + 类内边界样本补充（CBesIL 思路的样本级对照）：选 top1-top2
                # margin 最小的样本，即预测最摇摆、最靠近决策边界的难例。
                # 与 E4（类间配额层面的混淆导向）互补：E4 已证"混淆类多配额"更差，
                # 本分支检验"类内选边界样本"是否同样更差，与 CBesIL（IEEE TGRS
                # 选类边界 exemplar）形成"边界 vs 典型性"的完整对照闭环
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                kcenter_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)
                num_supplement = int(num_supplement * kcenter_fill_ratio)
                if num_supplement > 0:
                    remaining_margins = info['margins'][remaining_indices]
                    sorted_bd = torch.argsort(remaining_margins, descending=False)
                    supplement_indices = [remaining_indices[i] for i in sorted_bd[:num_supplement].tolist()]
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_herding':
                # peak + herding：迭代选距离当前类别均值最近的样本
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                kcenter_fill_ratio = getattr(self.args, 'kcenter_fill_ratio', 1.0)
                num_supplement = int(num_supplement * kcenter_fill_ratio)
                if num_supplement > 0:
                    remaining_features = info['features'][remaining_indices]
                    # 当前已选样本的均值
                    if len(selected_peaks) > 0:
                        current_mean = info['features'][selected_peaks].mean(dim=0)
                    else:
                        current_mean = remaining_features.mean(dim=0)

                    supplement_indices = []
                    temp_remaining_features = remaining_features.clone()
                    temp_remaining_indices = list(remaining_indices)

                    for _ in range(num_supplement):
                        if len(temp_remaining_indices) == 0:
                            break
                        # 选距离当前均值最近的样本
                        dists = torch.norm(temp_remaining_features - current_mean, dim=1)
                        closest_local_idx = int(torch.argmin(dists).item())
                        global_idx = temp_remaining_indices[closest_local_idx]
                        supplement_indices.append(global_idx)

                        # 更新当前已选集合的均值
                        selected_so_far = torch.cat([
                            info['features'][selected_peaks],
                            info['features'][supplement_indices]
                        ], dim=0)
                        current_mean = selected_so_far.mean(dim=0)

                        # 从剩余中移除
                        temp_remaining_features = torch.cat([
                            temp_remaining_features[:closest_local_idx],
                            temp_remaining_features[closest_local_idx + 1:]
                        ], dim=0)
                        temp_remaining_indices.pop(closest_local_idx)
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_confident_snr':
                # peak + 高置信度 + 多样化 + SNR 过滤：去掉低 SNR 样本后选 supplement
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if num_supplement > 0:
                    snr_percentile = getattr(self.args, 'supp_snr_percentile', 20)
                    snr_threshold = torch.quantile(info['snr'].float(), snr_percentile / 100.0)

                    # 过滤低 SNR
                    filtered_remaining = [i for i in remaining_indices if info['snr'][i].item() >= snr_threshold]
                    num_supplement = min(num_supplement, len(filtered_remaining))

                    if num_supplement > 0:
                        remaining_confidences = info['confidences'][filtered_remaining]
                        remaining_features = info['features'][filtered_remaining]
                        selected_features = info['features'][selected_peaks]

                        dists = torch.cdist(remaining_features, selected_features)
                        min_dists, _ = dists.min(dim=1)

                        conf_range = remaining_confidences.max() - remaining_confidences.min()
                        dist_range = min_dists.max() - min_dists.min()
                        conf_norm = (remaining_confidences - remaining_confidences.min()) / (conf_range + 1e-8)
                        dist_norm = (min_dists - min_dists.min()) / (dist_range + 1e-8)
                        scores = conf_norm + dist_norm

                        sorted_scores = torch.argsort(scores, descending=True)
                        supplement_indices = [filtered_remaining[i] for i in sorted_scores[:num_supplement].tolist()]
                    else:
                        supplement_indices = []
                else:
                    supplement_indices = []
            elif memory_selection == 'peak_plus_confident_random':
                # peak + 置信度阈值 + 随机：只保留高置信度样本，再随机选
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))
                if num_supplement > 0:
                    conf_threshold = getattr(self.args, 'supp_conf_threshold', 0.5)
                    remaining_confidences = info['confidences'][remaining_indices]

                    # 保留置信度高于阈值的样本
                    high_conf_mask = remaining_confidences >= conf_threshold
                    high_conf_indices = [remaining_indices[i] for i in torch.where(high_conf_mask)[0].tolist()]
                    num_supplement = min(num_supplement, len(high_conf_indices))

                    if num_supplement > 0:
                        perm = torch.randperm(len(high_conf_indices))
                        supplement_indices = [high_conf_indices[i] for i in perm[:num_supplement].tolist()]
                    else:
                        supplement_indices = []
                else:
                    supplement_indices = []
            else:
                # 默认：peak + 难例补充
                remaining_indices = [i for i in range(info['num_samples']) if i not in selected_set]
                num_supplement = min(quota - num_peak, len(remaining_indices))

                if num_supplement > 0:
                    # 优先补充难例：置信度越低越难
                    remaining_confidences = info['confidences'][remaining_indices]
                    hard_scores = 1.0 - remaining_confidences
                    sorted_hard = torch.argsort(hard_scores, descending=True)
                    supplement_indices = [remaining_indices[i] for i in sorted_hard[:num_supplement].tolist()]
                else:
                    supplement_indices = []

            final_indices = selected_peaks + supplement_indices

            self.logger.info(
                f"Class:{k}, difficulty:{info['difficulty']:.4f}, quota:{quota}, "
                f"selected peaks:{len(selected_peaks)}, hard supplements:{len(supplement_indices)}, "
                f"total:{len(final_indices)}, memory_selection:{memory_selection}"
            )

            # 记录全局索引（如果启用）
            if save_selected_indices_path is not None:
                selected_global = info['global_indices'][final_indices].tolist()
                selected_indices_to_save[k] = {
                    'quota': quota,
                    'num_peaks': len(selected_peaks),
                    'num_supplement': len(supplement_indices),
                    'selected_global_indices': sorted(selected_global),
                }

            memory_signals.append(info['signals'][final_indices])
            memory_labels.append(info['labels'][final_indices])

        self.memory_signals = torch.cat(memory_signals, dim=0)
        self.memory_labels = torch.cat(memory_labels, dim=0)

        if save_selected_indices_path is not None:
            import pickle
            os.makedirs(os.path.dirname(save_selected_indices_path), exist_ok=True)
            with open(save_selected_indices_path, 'wb') as f:
                pickle.dump(selected_indices_to_save, f)
            self.logger.info(f"Saved selected indices to {save_selected_indices_path}")


def train_holdout_model(model, train_loader, args, logger):
    """CSReL（ICLR 2025）holdout 模型：克隆当前模型，在当前（伪）标签数据上
    短训纯 CE。与 update_memory_buffer(peak_plus_csrel) 配合计算 reducible loss。

    复现 CSReL-CL（论文 Alg.3）的设定：holdout 在当前任务数据 + 已有记忆上训练，
    本框架中即当前 stage 的 train_loader（旧类真实标签 + 新类伪标签，
    与 update_memory_buffer 的标签处理一致）。

    开销：每 stage 额外 csrel_holdout_epochs（默认 20）个纯 CE epoch。
    """
    import copy
    device = args.device
    model.eval()

    # 第一遍：用当前模型生成（伪）标签，并缓存信号
    all_signals = []
    all_pseudo = []
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="holdout pseudo pass"):
            signal, label, snr = batch
            signal = signal[0].to(device)
            label = label.to(device)
            _, logits = model(signal)
            if args.stage_id == 0:
                pseudo = label
            else:
                pseudo = logits.argmax(dim=1)
            all_signals.append(signal.cpu())
            all_pseudo.append(pseudo.cpu())
    all_signals = torch.cat(all_signals, dim=0)
    all_pseudo = torch.cat(all_pseudo, dim=0)

    # 第二遍：克隆模型短训纯 CE
    holdout = copy.deepcopy(model)
    holdout.to(device)
    optimizer = optim.AdamW(holdout.parameters(), lr=args.increment_lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    epochs = getattr(args, 'csrel_holdout_epochs', 20)
    N = len(all_signals)
    bs = 256
    for ep in range(epochs):
        holdout.train()
        perm = torch.randperm(N)
        total, nb = 0.0, 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            x = all_signals[idx].to(device)
            y = all_pseudo[idx].to(device)
            loss = criterion(holdout(x)[1], y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            nb += 1
        logger.info(f'CSReL holdout epoch {ep}: CE {total / max(nb, 1):.3f}')

    holdout.eval()
    for param in holdout.parameters():
        param.requires_grad = False
    logger.info(f'CSReL holdout model trained ({epochs} epochs, {N} samples)')
    return holdout


def calibrate_afd_weights(model, old_teacher, loader, args, logger):
    """AFD-IL（IEEE TCCN 2025）风格校准：per-channel 重要性 = 特征通道偏移
    |f_s,d - f_t,d| 与损失增量 Δloss 的 Pearson 相关（在 afd_calib_batches 个
    calibration batch 上统计）。

    Δloss_i = CE(student_logits_i, y_i) - CE(old_teacher_logits_i, y_i)。
    teacher 只有旧类输出头，因此仅在真实标签落在旧类（< seen_classes）的样本上
    计算（stage>0 时新类样本的标签本就不可用；旧类标签即回放监督所用的标签，
    协议合法）。注意：stage 刚开始时新类数据在扩展头上的 argmax 几乎全落新类，
    用伪标签选旧类样本会选不到，故此处用真实标签。
    """
    seen = getattr(args, 'seen_classes', 0)
    num_batches = getattr(args, 'afd_calib_batches', 50)
    model.eval()
    old_teacher.eval()
    shifts = []
    dlosses = []
    ys = []
    n_used = 0
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if b_idx >= num_batches:
                break
            signal, label, snr = batch
            signal = signal[0].to(args.device)
            label = label.to(args.device)
            # 注意取 backbone 特征（model[0]/old_teacher[0]，AWN 输出），
            # 与训练时 feat_distill 的 student_feat/teacher_feat 维度一致；
            # 直接调用 Sequential 会返回 DINOHead 的投影特征（维度不同）
            f_s = model[0](signal)
            f_t = old_teacher[0](signal)
            _, logits_s = model[1](f_s)
            _, logits_t = old_teacher[1](f_t)
            y = label
            ys.append(y.cpu())
            if seen > 0:
                mask = y < seen
            else:
                mask = torch.ones_like(y, dtype=torch.bool)
            if mask.sum() == 0:
                continue
            y_old = y[mask]
            ce_s = F.cross_entropy(logits_s[mask].float(), y_old, reduction='none')
            ce_t = F.cross_entropy(logits_t[mask].float(), y_old, reduction='none')
            shifts.append((f_s[mask] - f_t[mask]).abs().cpu())
            dlosses.append((ce_s - ce_t).cpu())
            n_used += int(mask.sum().item())
    model.train()

    if not shifts:
        y_all = torch.cat(ys) if ys else torch.tensor([-1])
        hist = torch.bincount(y_all.clamp(min=0), minlength=max(1, seen + 1))
        logger.info(f'AFD calibration: no old-class samples (seen={seen}), '
                    f'pred_hist={hist.tolist()}, fallback to uniform weights')
        return None

    S = torch.cat(shifts, dim=0)          # [N, D]
    DL = torch.cat(dlosses, dim=0)        # [N]
    y_all = torch.cat(ys)
    hist = torch.bincount(y_all.clamp(min=0), minlength=max(1, seen + 1))
    logger.info(f'AFD calibration diag: seen={seen}, n_used={n_used}/{len(y_all)}, '
                f'pred_hist={hist.tolist()}')
    S = S - S.mean(dim=0, keepdim=True)
    DLc = DL - DL.mean()
    cov = (S * DLc.unsqueeze(1)).mean(dim=0)
    w = cov / (S.std(dim=0) * DLc.std() + 1e-8)
    w = torch.clamp(w, min=0.0)           # 负相关通道视为对旧知识保持不重要
    if w.sum() <= 0:
        logger.info('AFD calibration: all correlations non-positive, fallback to uniform weights')
        return None
    w = w / w.mean()                      # 归一化到均值 1，量级与逐通道 MSE 一致
    logger.info(
        f'AFD calibration: {n_used} samples, channel weight '
        f'min={w.min():.3f} mean={w.mean():.3f} max={w.max():.3f}'
    )
    return w


def get_kmeans_centroid_for_new_head(online_session_train_loader, args):
    model_pre = torch.nn.Sequential(
        AWN(num_levels=args.num_levels),
        DINOHead(in_dim=args.feature_dim, out_dim=args.seen_classes,
                 nlayers=args.n_layers, hidden_dim=args.hidden_dim)
    )
    model_pre.to(args.device)
    checkpoint = torch.load(args.pre_model_path, map_location=args.device, weights_only=False)
    # 直接加载完整模型
    model_pre.load_state_dict(checkpoint)

    model_pre.eval()
    all_feats = []

    # args.logger.info('Perform KMeans for new classification head initialization!')
    # args.logger.info('Collating features...')
    # First extract all features
    with torch.no_grad():
        for batch_idx, (signals, _, _) in enumerate(tqdm(online_session_train_loader)):
            signals = signals[0].to(args.device)
            # Pass features through base model and then additional learnable transform (linear layer)
            feats, _ = model_pre(signals)   # project-features
            all_feats.append(feats.cpu().numpy())

    # -----------------------
    # K-MEANS
    # -----------------------
    print('Fitting K-Means...')
    all_feats = np.concatenate(all_feats)
    if getattr(args, 'kmeans_quality_select', False):
        # ② 聚类质量准则：多次重启按轮廓系数选最优（对标 OG 的 best-K/质量估计思想，
        # 协议类别数固定故只选最优重启不选 K）
        n_init = max(1, getattr(args, 'kmeans_n_init', 10))
        q_sample = min(len(all_feats), max(256, getattr(args, 'kmeans_quality_sample', 4096)))
        best_km, best_score, scores = None, -np.inf, []
        for rs in range(n_init):
            km_i = KMeans(n_clusters=args.num_classes, n_init=1, random_state=rs).fit(all_feats)
            rng = np.random.RandomState(rs)
            sub = rng.choice(len(all_feats), size=q_sample, replace=False)
            sc = silhouette_score(all_feats[sub], km_i.labels_[sub])
            scores.append(sc)
            if sc > best_score:
                best_km, best_score = km_i, sc
        kmeans = best_km
        msg = (f'[E2] KMeans quality select: n_init={n_init}, '
               f'scores min/mean/max = {min(scores):.3f}/{np.mean(scores):.3f}/{max(scores):.3f}')
        print(msg)
        if hasattr(args, 'logger') and args.logger is not None:
            args.logger.info(msg)
    else:
        kmeans = KMeans(n_clusters=args.num_classes, random_state=0).fit(all_feats)
    #preds = kmeans.labels_
    centroids_np = kmeans.cluster_centers_   # (num_classes, feature_dim)
    print('Done!')

    centroids = torch.from_numpy(centroids_np).to(args.device)
    centroids = torch.nn.functional.normalize(centroids, dim=-1)   # (num_classes, feature_dim)
    #centroids = centroids.float()
    with torch.no_grad():
        logits = model_pre[1].last_layer(centroids)  # 只调用分类头
        max_logits, _ = torch.max(logits, dim=-1)   # torch.Size([60])
        _, proto_idx = torch.topk(max_logits, k=args.increment_classes, largest=False)   # torch.Size([10])
        new_head = centroids[proto_idx]   # torch.Size([10, 768])

    return new_head



def create_balanced_loader(signals, labels, unlabel_batches,
                           labeled_batch_size, args, transform=None):
    """
    为极少标签数据创建类别平衡的数据加载器

    Args:
        signals: 标签数据
        labels: 标签
        unlabel_batches: 目标迭代次数
        labeled_batch_size: 批次大小
    """
    # 提取所有标签
    dataset = SignalDataset(signals=signals, labels=labels, transform=transform)
    num_classes = len(set(labels))

    # 计算类别权重（逆频率）
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = 1.0 / class_counts

    # 为每个样本分配权重
    sample_weights = [class_weights[label] for label in labels]

    # 过采样使每轮有足够的标签样本, 标签采样数 = 批次大小 × 目标迭代次数
    target_labeled_samples = labeled_batch_size * unlabel_batches
    # print("target_labeled_samples:", target_labeled_samples)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=target_labeled_samples,
        replacement=True
    )

    loader = DataLoader(
        dataset,
        batch_size=labeled_batch_size,
        sampler=sampler,  # 使用自定义采样器，禁用 shuffle
        shuffle=False,  # 必须与 sampler 互斥
        num_workers=args.num_workers,
        drop_last=True
    )

    return loader


def update_old_class_prototypes(model, memory_signals, memory_labels, args, prototypes=None, momentum=0.9):
    """从记忆缓冲区中提取旧类样本特征并更新原型。

    Args:
        model: 当前模型
        memory_signals: 记忆样本 (N, ...)
        memory_labels: 记忆标签 (N,)
        args: 包含 seen_classes、device
        prototypes: 已有的原型 (seen_classes, D)，None 时重新初始化
        momentum: EMA 更新动量

    Returns:
        prototypes: (seen_classes, D) 的 L2 归一化原型张量
    """
    if args.seen_classes <= 0:
        return None

    model.eval()
    device = args.device
    seen_classes = args.seen_classes

    # 分批提取特征，避免显存溢出
    batch_size = 256
    all_feats = []
    with torch.no_grad():
        for i in range(0, len(memory_signals), batch_size):
            batch = memory_signals[i:i + batch_size].to(device)
            feats = model[0](batch)
            all_feats.append(feats.cpu())
    all_feats = torch.cat(all_feats, dim=0)

    new_prototypes = torch.zeros(seen_classes, all_feats.shape[1])
    counts = torch.zeros(seen_classes)
    for c in range(seen_classes):
        mask = memory_labels == c
        if mask.sum() > 0:
            new_prototypes[c] = all_feats[mask].mean(dim=0)
            counts[c] = mask.sum().item()

    new_prototypes = F.normalize(new_prototypes, dim=1)

    if prototypes is None:
        return new_prototypes
    else:
        # 对缺失的旧类（count=0）保持已有原型
        updated = momentum * prototypes + (1 - momentum) * new_prototypes
        updated = F.normalize(updated, dim=1)
        return updated


def prototype_isolation_loss(features, labels, prototypes, args):
    """旧类原型 + 新类隔离损失。

    - 旧类样本（label < seen_classes）：拉近到对应原型
    - 新类样本（label >= seen_classes）：推远所有旧类原型
    """
    if prototypes is None or args.seen_classes <= 0:
        return torch.tensor(0.0, device=features.device)

    features = F.normalize(features, dim=1)
    prototypes = F.normalize(prototypes.to(features.device), dim=1)

    old_mask = labels < args.seen_classes
    new_mask = ~old_mask

    loss = torch.tensor(0.0, device=features.device)
    n_terms = 0

    # 旧类：1 - cosine_similarity（拉近）
    if old_mask.any():
        old_feats = features[old_mask]
        old_labels = labels[old_mask]
        proto_target = prototypes[old_labels]
        sim = F.cosine_similarity(old_feats, proto_target, dim=1)
        loss = loss + (1 - sim).mean()
        n_terms += 1

    # 新类：与最相似旧类原型的相似度（推远）
    if new_mask.any():
        new_feats = features[new_mask]
        sims = torch.mm(new_feats, prototypes.t())  # (N_new, seen_classes)
        loss = loss + sims.max(dim=1)[0].mean()
        n_terms += 1

    if n_terms > 0:
        loss = loss / n_terms
    return loss


# Training loop
def init_train(model, train_loader, valid_loader, logger, args):

    theta1 = args.theta1
    theta2 = args.theta2

    # -------------set optimizer----------------
    optimizer = optim.AdamW(params=model.parameters(), weight_decay=args.init_weight_decay,
                            lr=args.init_lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.init_epochs)

    # Main training and testing process
    num_epochs = args.init_epochs
    best_acc = 0.0  # Track the best test accuracy

    criterion = nn.CrossEntropyLoss()
    circle_loss_fn = CircleLoss(m=0.25, gamma=8).to(args.device)

    for epoch in range(num_epochs):
        model.train()
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        train_loader = tqdm(train_loader, desc="Training")

        ce_loss_record = AverageMeter(name='ce_loss')
        circle_loss_record = AverageMeter(name='circle_loss')
        supcon_loss_record = AverageMeter(name='supcon_loss')

        for _, (signal, label, _) in enumerate(train_loader):
            signals = torch.cat(signal, dim=0).to(args.device)
            labels = torch.cat([label, label], dim=0).to(args.device)

            feature, logits = model(signals)  # feature 已经是 L2 归一化的
            bsz = label.shape[0]

            # 1. CE loss（用缩放后的 logits）
            ce_loss = criterion(logits / 0.1, labels)

            # 2. Circle Loss（替代 CosFace）
            # 取单个视图的特征（可选两个视图平均，但推荐只用第一个视图以降低计算量）
            feat_for_circle = feature[:bsz]  # 第一视图的特征
            lbl_for_circle = label[:bsz]  # 对应标签
            sp, sn = convert_label_to_similarity(feat_for_circle, lbl_for_circle)
            if sp.numel() > 0 and sn.numel() > 0:
                circle_loss = circle_loss_fn(sp, sn)
            else:
                circle_loss = torch.tensor(0.0, device=feature.device)

            # SupCon loss：保留双视图
            f1, f2 = torch.split(feature, [bsz, bsz], dim=0)
            features_sup = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
            supcon_loss = SupConLoss()(features_sup, label)

            # 总损失，可按需调整权重
            loss = ce_loss + theta1 * circle_loss + theta2 * supcon_loss

            ce_loss_record.update(ce_loss.item(), labels.shape[0])
            circle_loss_record.update(circle_loss.item(), labels.shape[0])
            supcon_loss_record.update(supcon_loss.item(), labels.shape[0])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loader.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]['lr'])

        scheduler.step()

        logger.info("Train_loss: ce_loss:{:.4f} | circle_loss:{:.4f} | supcon_loss:{:.4f}".format(
            ce_loss_record.avg, circle_loss_record.avg, supcon_loss_record.avg))

        test_acc, all_preds, all_labels = init_valid(model, valid_loader, logger, args)
        logger.info(f"Valid  - Accuracy: {test_acc:.2f}%")

        # ----------Save model only if test accuracy improves-------------
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), args.model_path)
            logger.info(f"New best model saved at epoch {best_epoch}")


def get_replay_ratio(epoch, args):
    """根据调度策略计算当前 epoch 的有效 replay_ratio；未启用时返回 None。"""
    r = getattr(args, 'replay_ratio', None)
    if r is None:
        return None

    r_min = getattr(args, 'replay_ratio_min', r)
    warmup = getattr(args, 'replay_warmup_epochs', 0)
    schedule = getattr(args, 'replay_schedule', 'constant')

    if schedule == 'constant' or warmup <= 0 or epoch >= warmup:
        return r

    progress = epoch / warmup
    if schedule == 'linear_decay':
        r_eff = r - (r - r_min) * progress
    elif schedule == 'cosine_decay':
        r_eff = r_min + (r - r_min) * 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        r_eff = r

    return max(r_min, min(r, r_eff))


def _bn_eval_modules(module):
    """将子树内所有 BN 设为 eval 模式（冻结 running stats，不再更新仿射参数）。"""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


def apply_frontend_freeze(model, args, logger=None):
    """③ 阶段性前端冻结：冻结 AWN conv1/conv2/conv3（+可选前 N 个 wavelet level）。
    仅作用于 backbone (model[0])，DINO 头始终可训练。返回冻结参数量。"""
    n_frozen = 0
    awm = model[0]
    if getattr(args, 'freeze_frontend', False):
        for mod in (awm.conv1, awm.conv2, awm.conv3):
            for p in mod.parameters():
                p.requires_grad_(False)
                n_frozen += p.numel()
            _bn_eval_modules(mod)
    nlv = getattr(args, 'freeze_levels', 0)
    if nlv > 0:
        for lv in awm.levels[:nlv]:
            for p in lv.parameters():
                p.requires_grad_(False)
                n_frozen += p.numel()
            _bn_eval_modules(lv)
    if logger is not None and n_frozen > 0:
        logger.info(f'[E3] frontend freeze: {n_frozen/1e6:.2f}M params frozen '
                    f'(freeze_levels={nlv})')
    return n_frozen


def apply_frozen_bn_eval(model, args):
    """每个 epoch 在 model.train() 之后调用：把已冻结子树的 BN 重新置 eval，
    防止 train() 把它们切回训练模式而污染 running stats。"""
    awm = model[0]
    if getattr(args, 'freeze_frontend', False):
        for mod in (awm.conv1, awm.conv2, awm.conv3):
            _bn_eval_modules(mod)
    nlv = getattr(args, 'freeze_levels', 0)
    if nlv > 0:
        for lv in awm.levels[:nlv]:
            _bn_eval_modules(lv)


@torch.no_grad()
def _get_supcon():
    global _SUPCON_CRIT
    if _SUPCON_CRIT is None:
        from models.loss import SupConLoss
        _SUPCON_CRIT = SupConLoss(temperature=0.07)
    return _SUPCON_CRIT


_SUPCON_CRIT = None


def _collect_recycle_candidates(feat_net, train_unlabeled_loader, args, threshold):
    """① 收集低置信新类候选：弱视图余弦概率 ≤ 自适应阈值且预测为新类的无标记样本。
    返回 (features [N,D] cpu, weak-view signals [N,2,T] cpu, preds [N] cpu)。"""
    feat_net.eval()
    sel_feats, sel_sigs, sel_preds = [], [], []
    for batch in train_unlabeled_loader:
        signals = batch[0] if isinstance(batch, (list, tuple)) else batch
        weak = signals[0].to(args.device)
        feats, logits = feat_net(weak)
        prob = F.softmax(logits / args.cosine_temp, dim=1)
        conf, pred = torch.max(prob, dim=1)
        th = torch.as_tensor(threshold, device=conf.device, dtype=conf.dtype)[pred]
        mask = (conf <= th) & (pred >= args.seen_classes) & (pred < args.num_classes)
        if mask.any():
            sel_feats.append(feats[mask].detach().cpu())
            sel_sigs.append(weak[mask].detach().cpu())
            sel_preds.append(pred[mask].detach().cpu())
    if not sel_feats:
        return None, None, None
    return torch.cat(sel_feats), torch.cat(sel_sigs), torch.cat(sel_preds)


def _assign_clusters_to_new_head(cluster_centers, model, args):
    """① 簇心 → 新类头列的贪心二分对齐：按余弦相似度全局降序贪心配对，
    每列只用一次（无 scipy 依赖，K ≤ increment_classes 规模极小）。"""
    with torch.no_grad():
        W = model[1].last_layer.weight_v[args.seen_classes:args.num_classes].detach()
        Wn = F.normalize(W.float(), dim=-1)
        Cn = F.normalize(cluster_centers.to(W.device).float(), dim=-1)
        sim = Cn @ Wn.T   # (K, k_new)
    K, kn = sim.shape
    pairs = sorted(((sim[i, j].item(), i, j) for i in range(K) for j in range(kn)),
                   reverse=True)
    assign = [-1] * K
    used_i, used_j = set(), set()
    for s, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        assign[i] = j
        used_i.add(i)
        used_j.add(j)
    rem_j = [j for j in range(kn) if j not in used_j]
    for i in range(K):
        if assign[i] < 0 and rem_j:
            assign[i] = rem_j.pop(0)
    return assign


@torch.no_grad()
def build_recycle_bank(model, ema_model, train_unlabeled_loader, args, threshold, epoch):
    """① 低置信样本聚类回收：候选收集 → 特征 KMeans(K=新类数) → 贪心对齐新类头列
    → 构造 recycled-CE 的 DataLoader。样本不足时返回 (None, None)。"""
    feat_net = ema_model if (ema_model is not None and getattr(args, 'ema_inf', False)) else model
    feats, sigs, preds = _collect_recycle_candidates(feat_net, train_unlabeled_loader, args, threshold)
    if feats is None:
        return None, None
    k_new = args.num_classes - args.seen_classes
    if feats.shape[0] < max(getattr(args, 'recycle_min_samples', 200), k_new * 2):
        return None, None
    cap = getattr(args, 'recycle_cluster_max', 50000)
    if feats.shape[0] > cap:
        idx = torch.randperm(feats.shape[0])[:cap]
        feats, sigs, preds = feats[idx], sigs[idx], preds[idx]
    km = KMeans(n_clusters=k_new, random_state=0).fit(feats.numpy())
    assign = _assign_clusters_to_new_head(
        torch.from_numpy(km.cluster_centers_), model, args)
    labels = torch.from_numpy(km.labels_).long()
    mapped = torch.tensor(assign, dtype=torch.long)[labels] + args.seen_classes
    if getattr(args, 'recycle_consensus', False):
        # E1v2：只保留"模型预测 == 簇指派"的样本，剔除被误聚类的噪声
        keep_m = preds == mapped
        sigs = sigs[keep_m]
        mapped = mapped[keep_m]
        if mapped.shape[0] < max(getattr(args, 'recycle_min_samples', 200), k_new * 2):
            return None, None
    ds = torch.utils.data.TensorDataset(sigs, mapped)
    loader = DataLoader(ds, batch_size=min(512, len(ds)), shuffle=True, drop_last=False)
    info = {'n_recycle': int(len(ds)), 'k_new': int(k_new), 'epoch': int(epoch)}
    return loader, info


def _row_aligned_snr(lsnr, usnr, labeled_len, unl_len, n_views_out, device):
    """F1/F2 辅助：为拼接后的 (n_views_out * (labeled+unl)) 行构造逐行 SNR。
    行布局 = [view0: labeled+unl | view1: labeled+unl | ...]（与批内 cat 顺序一致）。"""
    block = labeled_len + unl_len
    total = n_views_out * block
    ar = torch.arange(total, device=device)
    idx_in_block = ar % block
    is_unl = idx_in_block >= labeled_len
    u_idx = (idx_in_block - labeled_len).clamp(min=0)
    l_idx = idx_in_block.clamp(max=labeled_len - 1)  # where 双分支全求值，需防越界
    return torch.where(is_unl, usnr[u_idx], lsnr[l_idx])


def incremental_train(model, train_unlabeled_loader,
                      valid_loader, logger, args,
                      density=None, old_teacher=None, transform=None):

    # ③ 阶段性前端冻结（仅增量阶段生效；stage-0 init_train 不受影响）
    if getattr(args, 'freeze_frontend', False) or getattr(args, 'freeze_levels', 0) > 0:
        apply_frontend_freeze(model, args, logger)
        main_params = [p for p in model[0].parameters() if p.requires_grad]
        dino_params = [p for p in model[1].parameters() if p.requires_grad]
    else:
        main_params = model[0].parameters()
        dino_params = model[1].parameters()

    optimizer = optim.AdamW([
        {
            'params': main_params,
            'lr': args.increment_lr,
            'weight_decay': args.increment_weight_decay,
            'name': 'main'
        },
        {
            'params': dino_params,
            'lr': args.increment_lr * 2.0,
            'weight_decay': args.increment_weight_decay * 2.0,
            'name': 'DINO'
        }
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.increment_epochs)

    if args.ema_inf:
        # 先创建新的模型实例（确保结构相同）
        ema_model = torch.nn.Sequential(
            AWN(num_levels=args.num_levels),
            DINOHead(in_dim=args.feature_dim, out_dim=args.num_classes,
                     nlayers=args.n_layers, hidden_dim=args.hidden_dim)
        )

        # 复制权重
        ema_model.load_state_dict(model.state_dict())
        ema_model.to(args.device)

        # 分离参数（使其不计算梯度）
        for param in ema_model.parameters():
            param.detach_()

        ema_optimizer = WeightEMA(model, ema_model, args.ema_alpha)
    else:
        ema_optimizer = None

    # ---------------set queue--------------
    if args.queue_len > 0:
        queue = LogitQueue_logspace(args)  # 数值稳定，防止出现NAN
        queue2 = LogitQueue_logspace(args)

    # ----------set adathres ways------------
    if args.adathres == 'FreeMatch':
        adathres = AdaptiveThreshold(args)
    elif args.adathres == 'OpenFree':
        adathres = OpenFreeThreshold(args)
    else:
        raise ValueError('Adaptive threshold is not listed')

    # ----------F1 SNR 分层阈值：每个 SNR 档独立维护一套自适应阈值----------
    # 动机（2026-10-02 混淆矩阵分析）：RML22 fullsnr 的溃败集中于负 SNR 特征坍缩区，
    # 全局每类阈值在低 SNR 样本上过紧（置信度天然偏低→被排除在 CE 之外），
    # 高 SNR 过松。按 SNR 分档后每档用自己的置信度分布定阈值。
    snr_thresh_edges = None
    adathres_bins = None
    if getattr(args, 'snr_stratified_thresh', False):
        edges = [float(x) for x in str(getattr(args, 'snr_thresh_edges', '-6,6')).split(',')
                 if x.strip()]
        snr_thresh_edges = sorted(edges)
        adathres_bins = []
        for _ in range(len(snr_thresh_edges) + 1):
            if args.adathres == 'FreeMatch':
                adathres_bins.append(AdaptiveThreshold(args))
            else:
                adathres_bins.append(OpenFreeThreshold(args))
        logger.info(f'[F1] SNR-stratified thresholds: edges={snr_thresh_edges}, '
                    f'{len(adathres_bins)} bins')

    # F2 低 SNR 置信损失降权
    lowsnr_conf_weight = float(getattr(args, 'lowsnr_conf_weight', 1.0))
    lowsnr_weight_edge = float(getattr(args, 'lowsnr_weight_edge', 0.0))
    use_lowsnr_weight = lowsnr_conf_weight != 1.0
    if use_lowsnr_weight:
        logger.info(f'[F2] low-SNR confidence weight: w={lowsnr_conf_weight} '
                    f'for SNR<{lowsnr_weight_edge}')

    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=args.warmup_teacher_temp_epochs,
        nepochs=args.increment_epochs,
        n_student_views=args.n_views + 1,
        n_teacher_views=args.n_views,
        warmup_teacher_temp=args.warmup_teacher_temp,
        teacher_temp=args.teacher_temp,
    )

    best_overall_acc = 0
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    # 初始化均匀先验（固定不变，只创建一次）
    uniform_prior = torch.ones(args.num_classes, device=args.device) / args.num_classes

    # 初始化先验的 EMA 变量（将在 batch 循环中被更新）
    prior_ema = None

    def get_distill_weight(epoch, args):
        """动态自蒸馏权重调度"""
        base = args.distill_weight
        total = max(args.increment_epochs - 1, 1)
        if args.distill_schedule == 'linear_decay':
            return base * (1.0 - epoch / total)
        elif args.distill_schedule == 'cosine_decay':
            return base * 0.5 * (1.0 + math.cos(math.pi * epoch / total))
        else:
            return base

    # replay loader：初始按默认 replay_ratio 构造，后续每 epoch 根据 schedule 重建
    train_labeled_loader = None
    labeled_batch_size_eff = args.labeled_batch_size

    # 旧类原型（用于 prototype isolation）
    prototypes = None

    # AFD-IL 风格自适应特征蒸馏：每个 epoch 开始重新校准 per-channel 权重
    #（stage 起始时学生与 teacher 同源，偏移为 0，权重无意义；训练中随漂移
    # 权重才变得 informative——故按 epoch 自适应而非一次性校准）
    args.afd_channel_weights = None
    afd_recalib_every = getattr(args, 'afd_recalib_every', 1)

    # ① 低置信样本聚类回收状态（每 recycle_every 个 epoch 重建一次 bank）
    use_recycle = (getattr(args, 'use_recycle_cluster', False)
                   and getattr(args, 'seen_classes', 0) > 0
                   and args.num_classes > args.seen_classes)
    recycle_loader = None
    recycle_w_eff = 0.0

    for epoch in range(args.increment_epochs):
        model.train()
        # ③ train() 会把冻结子树的 BN 切回训练模式，每 epoch 重新锁定
        if getattr(args, 'freeze_frontend', False) or getattr(args, 'freeze_levels', 0) > 0:
            apply_frozen_bn_eval(model, args)

        # ---------- ① recycle bank 重建（低置信新类候选聚类回收） ----------
        if use_recycle and epoch >= 5 and epoch % max(1, args.recycle_every) == 0:
            bank_loader, bank_info = build_recycle_bank(
                model, ema_model if args.ema_inf else None,
                train_unlabeled_loader, args,
                threshold=adathres.get(epoch), epoch=epoch)
            if bank_loader is not None:
                recycle_loader = bank_loader
                ramp = min(1.0, (epoch - 5 + 1) / max(1, getattr(args, 'recycle_ramp_epochs', 5)))
                recycle_w_eff = args.recycle_weight * ramp
                logger.info(f"[E1] recycle bank @epoch {epoch}: n={bank_info['n_recycle']}, "
                            f"k_new={bank_info['k_new']}, w_eff={recycle_w_eff:.3f}")
            else:
                recycle_loader = None
                recycle_w_eff = 0.0

        # AFD per-epoch 权重再校准
        if getattr(args, 'use_afd_distill', False) and old_teacher is not None \
                and epoch % afd_recalib_every == 0:
            args.afd_channel_weights = calibrate_afd_weights(
                model, old_teacher, train_unlabeled_loader, args, logger)
            teacher_hint = 'uniform' if args.afd_channel_weights is None else 'adaptive'
            logger.info(f'AFD epoch {epoch}: weights={teacher_hint}')

        # ---------- replay ratio scheduling ----------
        r_eff = get_replay_ratio(epoch, args)
        if r_eff is None:
            # 未启用 replay ratio：使用 YAML/命令行中的 labeled_batch_size，只在第一次构造 loader
            new_labeled_batch_size = args.labeled_batch_size
        else:
            new_labeled_batch_size = max(1, round(args.batch_size * r_eff / (1.0 - r_eff)))

        if new_labeled_batch_size != labeled_batch_size_eff or train_labeled_loader is None:
            labeled_batch_size_eff = new_labeled_batch_size
            if density is not None and transform is not None:
                train_labeled_loader = create_balanced_loader(
                    signals=density.memory_signals,
                    labels=density.memory_labels,
                    unlabel_batches=len(train_unlabeled_loader),
                    labeled_batch_size=labeled_batch_size_eff,
                    args=args,
                    transform=transform
                )
                if r_eff is None:
                    logger.info(
                        f"Epoch {epoch}: replay disabled, labeled_batch_size={labeled_batch_size_eff}"
                    )
                else:
                    logger.info(
                        f"Epoch {epoch}: replay_ratio_eff={r_eff:.3f}, "
                        f"labeled_batch_size_eff={labeled_batch_size_eff}"
                    )
            else:
                raise ValueError("density and transform must be provided when using replay scheduling")

        # ---------- update old-class prototypes ----------
        if args.use_prototype_isolation and density is not None and args.seen_classes > 0:
            prototypes = update_old_class_prototypes(
                model, density.memory_signals, density.memory_labels, args,
                prototypes=prototypes, momentum=args.prototype_update_momentum
            )

        train_unlabeled_loader = tqdm(train_unlabeled_loader, desc="Training")
        total_loss = AverageMeter(name='total_loss')
        conf_loss = AverageMeter(name='conf_loss')
        sup_loss = AverageMeter(name='sup_loss')
        clu_loss = AverageMeter(name='clu_loss')
        distill_loss = AverageMeter(name='distill_loss')
        lwf_loss_meter = AverageMeter(name='lwf_loss')
        feat_distill_loss_meter = AverageMeter(name='feat_distill_loss')
        proto_loss_meter = AverageMeter(name='proto_loss')
        recycle_loss_meter = AverageMeter(name='recycle_loss')

        for idx, (batch_labeled, batch_unlabeled) in enumerate(zip(train_labeled_loader, train_unlabeled_loader)):
            # 防御性解构：replay 的 memory 数据集无 snr（2 元组），主训练流有（3 元组）。
            # 无 SNR 的 labeled replay 样本以 +inf 哨兵处理：进最高 SNR 档、不做降权
            # （其监督信号来自 supervisd_loss，语义与 F 组无关）。
            siganls, target = batch_labeled[0], batch_labeled[1]
            lsnr_b = batch_labeled[2] if len(batch_labeled) > 2 else None
            unsiganls = batch_unlabeled[0]
            usnr_b = batch_unlabeled[2] if len(batch_unlabeled) > 2 else None

            x1, x2, x3 = siganls[0], siganls[1], siganls[2]
            ux1, ux2, ux3 = unsiganls[0], unsiganls[1], unsiganls[2]

            x1 = torch.cat([x1, ux1], dim=0)
            x2 = torch.cat([x2, ux2], dim=0)
            x3 = torch.cat([x3, ux3], dim=0)
            labeled_len = len(target)

            signals = torch.cat([x1, x2, x3], dim=0)
            signals, target = signals.to(args.device), target.to(args.device)
            # F1/F2：逐行 SNR（视图块内 labeled 在前、unlabeled 在后）
            if usnr_b is None:
                usnr = torch.zeros(ux1.shape[0], device=args.device)
            else:
                usnr = usnr_b.to(args.device).view(-1).float()
            if lsnr_b is None:
                lsnr = torch.full((labeled_len,), float('inf'), device=args.device)
            else:
                lsnr = lsnr_b.to(args.device).view(-1).float()
            if (adathres_bins is not None) or use_lowsnr_weight:
                # 注意：阈值/掩码/置信损失全部运行在单视图块（B 行）空间——
                # prob_cos/conf_fm_b/mask_fm 均为 B 行（signals 的第一个 chunk），
                # 故 snr_row 也必须是 B 行（一次块布局），不是 3B 行。
                snr_row = _row_aligned_snr(lsnr, usnr, labeled_len, ux1.shape[0],
                                           1, args.device)
            else:
                snr_row = None

            weak_batch = args.n_views * (args.batch_size + labeled_batch_size_eff)

            _, student_out = model(signals)

            # G1 新类行温度锐化（<1 除以更小的数 => 置信度放大，仅作用于新类行；
            # 旧类行与旧类限定蒸馏列不受影响）
            if getattr(args, 'novel_temp', 1.0) != 1.0 and getattr(args, 'seen_classes', 0) > 0:
                student_out = student_out.clone()
                student_out[:, args.seen_classes:] = student_out[:, args.seen_classes:] / args.novel_temp

            # 选择自蒸馏 teacher：复合 teacher / 跨 stage old_teacher / EMA / 当前模型 detach
            if args.use_composite_teacher and old_teacher is not None and getattr(args, 'seen_classes', 0) > 0 and getattr(args, 'ema_inf', False):
                # 复合 teacher：旧类维度用上一 stage frozen old_teacher 的 logits，
                # 新类维度用 EMA 模型的 logits，二者均为 cosine logits，拼接后全维度蒸馏。
                # old_teacher / ema_model 均为 Sequential(AWN, DINOHead)，返回 (x_project, logits)
                with torch.no_grad():
                    _, composite_old_logits = old_teacher(signals[:weak_batch])
                    _, composite_ema_logits = ema_model(signals[:weak_batch])
                    teacher_out = torch.cat(
                        [composite_old_logits, composite_ema_logits[:, args.seen_classes:]], dim=1)
            elif getattr(args, 'use_multi_teacher', False) and args.use_ema_teacher and old_teacher is not None \
                    and getattr(args, 'seen_classes', 0) > 0 and getattr(args, 'ema_inf', False):
                # 多教师蒸馏（MTD-lite，CVPR 2024 MTD 的轻量版）：DINO 自蒸馏教师在
                # 旧类维度上取 frozen old_teacher 与 EMA teacher 的 logit 平均，
                # 新类维度用 EMA。动机：缓解单一 EMA 教师贡献的数据集依赖
                #（E2：-0.71/+1.85/+1.65）。与 --use_cross_stage_distill 二选一，
                # 本分支优先于跨stage单教师分支；LwF 与特征蒸馏仍各用 old_teacher，
                # 不受影响
                with torch.no_grad():
                    _, mt_old_logits = old_teacher(signals[:weak_batch])
                    _, mt_ema_logits = ema_model(signals[:weak_batch])
                    n_old = mt_old_logits.shape[1]
                    teacher_out = mt_ema_logits.clone()
                    teacher_out[:, :n_old] = 0.5 * (mt_old_logits + mt_ema_logits[:, :n_old])
            elif args.use_cross_stage_distill and old_teacher is not None:
                with torch.no_grad():
                    # old_teacher 是 Sequential(AWN, DINOHead)，DINOHead 返回 (x_project, logits)
                    _, teacher_out = old_teacher(signals[:weak_batch])
            elif args.use_ema_teacher and args.ema_inf:
                with torch.no_grad():
                    _, teacher_out = ema_model(signals[:weak_batch])
            else:
                teacher_out = student_out[:weak_batch].detach()

            output, output2, output3 = student_out.chunk(args.n_views + 1, dim=0)

            # --------------prediction of labeled data and unlabeled data---------------
            prob_cos = F.softmax(output / args.cosine_temp, dim=1)  # 用于阈值更新与 mask 生成
            prob_cos2 = F.softmax(output2 / args.cosine_temp, dim=1)  # 用于生成伪标签 targets_u

            # ---------- 先验计算（在 batch 循环开始时，基于当前预测） ----------
            with torch.no_grad():
                _, pred_labels = torch.max(prob_cos2, dim=1)  # prob_cos2 已在前方计算
                counts = torch.bincount(pred_labels, minlength=args.num_classes).float()
                batch_prior = counts / (counts.sum() + 1e-8)

            if epoch < 3:
                blended_prior = uniform_prior
            else:
                # 原有的 EMA + 混合逻辑
                if prior_ema is None:
                    prior_ema = batch_prior
                else:
                    prior_ema = args.sk_prior_momentum * prior_ema + (1 - args.sk_prior_momentum) * batch_prior
                blended_prior = args.sk_prior_blend * uniform_prior + (1 - args.sk_prior_blend) * prior_ema
                blended_prior = blended_prior / blended_prior.sum()

            # ---------- 构造软/硬标签并生成 SK 伪标签 ----------
            with torch.no_grad():
                # 1. 取出弱增强视图的余弦 logits（用于 SK）
                logit_weak_sk = output2.detach().clone()  # 来自第二个弱增强视图
                logit_weak_sk2 = output.detach().clone()  # 来自第一个弱增强视图

                # 2. 对标记样本施加硬标签或软标签
                if args.hard_logit:
                    # 软标签混合（默认用标签平滑）
                    alpha = getattr(args, 'label_smoothing', 0.1)
                    eps = 1e-8
                    prob_weak = F.softmax(logit_weak_sk[:labeled_len], dim=-1)
                    prob_weak2 = F.softmax(logit_weak_sk2[:labeled_len], dim=-1)
                    onehot = F.one_hot(target, num_classes=args.num_classes).float()
                    smooth_label1 = (1 - alpha) * onehot + alpha * prob_weak
                    smooth_label2 = (1 - alpha) * onehot + alpha * prob_weak2
                    logit_weak_sk[:labeled_len] = torch.log(smooth_label1 + eps)
                    logit_weak_sk2[:labeled_len] = torch.log(smooth_label2 + eps)

                # 3. 通过队列获得 SK 伪标签，并传入先验
                ks_code = queue.get_SK_and_Update(logit_weak_sk, prior=blended_prior)
                ks_code2 = queue2.get_SK_and_Update(logit_weak_sk2, prior=blended_prior)

            # ---------- Generate pseudo label from cosine prob ----------

            max_probs, targets_u = torch.max(prob_cos2.detach(), dim=-1)

            conf_fm_b, hard_label_fm = torch.max(prob_cos, dim=-1)

            # ---------- Adaptive threshold ----------
            if adathres_bins is not None:
                # F1：每个 SNR 档独立 get/update
                if isinstance(adathres_bins[0], OpenFreeThreshold):
                    for ad_b in adathres_bins:
                        ad_b.set_epoch(epoch)
                edges_t = torch.tensor(snr_thresh_edges, device=args.device)
                bin_row = torch.bucketize(snr_row, edges_t)  # 0..n_bins-1
                thres_per_sample = torch.empty_like(conf_fm_b)
                for b, ad_b in enumerate(adathres_bins):
                    m_b = bin_row == b
                    if m_b.any():
                        ad_b.update(prob_cos[m_b])
                        thr_b = torch.as_tensor(ad_b.get(epoch), device=args.device,
                                                dtype=conf_fm_b.dtype)
                        thres_per_sample[m_b] = thr_b[hard_label_fm[m_b]]
                    else:
                        thres_per_sample[m_b] = torch.finfo(conf_fm_b.dtype).max  # 空档本批不选
            else:
                bin_row = None
                if isinstance(adathres, OpenFreeThreshold):
                    adathres.set_epoch(epoch)
                threshold = adathres.get(epoch)  # 仍用历史状态
                adathres.update(prob_cos)  # 基于余弦概率更新（平滑）
                threshold_t = torch.tensor(threshold, device=hard_label_fm.device)
                thres_per_sample = threshold_t[hard_label_fm]

            if epoch < 5:
                mask_fm = torch.ones_like(conf_fm_b, dtype=torch.bool)  # 全选
            else:
                # 正常阈值筛选
                mask_fm = conf_fm_b > thres_per_sample

            # ---------- Distill loss ----------
            if args.disable_distill:
                cluster_distill_loss = torch.tensor(0.0, device=args.device)
            elif getattr(args, 'distill_warmup_epochs', 0) > 0 and epoch < args.distill_warmup_epochs:
                # G2 蒸馏预热：stage 前 N epoch 跳过全部自蒸馏损失，
                # 让新类行先凭门控 CE 建立结构，之后再接入稳定性锚定
                cluster_distill_loss = torch.tensor(0.0, device=args.device)
            else:
                if args.use_cross_stage_distill and getattr(args, 'seen_classes', 0) > 0:
                    # 跨 stage teacher 输出维度为 seen_classes，student 对应截断
                    student_out_for_distill = student_out[:, :args.seen_classes]
                    teacher_out_for_distill = teacher_out
                    if getattr(args, 'gate_cross_stage_distill', False):
                        # 伪标签门控：仅对学生弱视图伪标签落在旧类（< seen_classes）的样本
                        # 施加跨 stage 蒸馏，避免 frozen teacher（仅旧类维度）把新类样本
                        # 拉向旧类。targets_u 为弱视图 prob_cos2 的 argmax（detach），
                        # 长度与每个视图块的样本数一致；对 student 3 视图与 teacher 2 视图
                        # 按相同样本索引过滤，保持 DistillLoss 的 B*n_views 行结构。
                        with torch.no_grad():
                            gate_mask = targets_u < args.seen_classes
                        if gate_mask.sum() > 0:
                            keep_idx = gate_mask.nonzero(as_tuple=True)[0]
                            student_views = student_out_for_distill.chunk(args.n_views + 1, dim=0)
                            teacher_views = teacher_out_for_distill.chunk(2, dim=0)
                            student_gated = torch.cat([v[keep_idx] for v in student_views], dim=0)
                            teacher_gated = torch.cat([v[keep_idx] for v in teacher_views], dim=0)
                            cluster_distill_loss = cluster_criterion(student_gated,
                                                                     teacher_gated, epoch)
                        else:
                            # 本 batch 无旧类样本，跳过跨 stage 蒸馏
                            cluster_distill_loss = torch.tensor(0.0, device=args.device)
                    else:
                        cluster_distill_loss = cluster_criterion(student_out_for_distill,
                                                                 teacher_out_for_distill, epoch)
                elif args.old_class_only_distill and getattr(args, 'seen_classes', 0) > 0:
                    # 只对旧类做自蒸馏，避免 teacher 概率压制新类
                    student_out_for_distill = student_out[:, :args.seen_classes]
                    teacher_out_for_distill = teacher_out[:, :args.seen_classes]
                    cluster_distill_loss = cluster_criterion(student_out_for_distill,
                                                             teacher_out_for_distill, epoch)
                else:
                    cluster_distill_loss = cluster_criterion(student_out, teacher_out, epoch)
            avg_probs = (student_out / 0.1).softmax(dim=1).mean(dim=0)
            me_max_loss = torch.sum(torch.xlogy(avg_probs, avg_probs)) + math.log(float(len(avg_probs)))
            cluster_distill_loss += args.memax_weight * me_max_loss

            # 动态自蒸馏权重调度
            effective_distill_weight = get_distill_weight(epoch, args)
            cluster_distill_loss = cluster_distill_loss * effective_distill_weight

            # ---------- Confidence loss ----------
            if args.has_confidence:
                if mask_fm.any():
                    if use_lowsnr_weight:
                        # F2：低 SNR 样本的伪标签不可靠，置信损失降权（仍参与 SK+一致性）
                        ce = F.cross_entropy(output3[mask_fm] / 0.1,
                                             targets_u[mask_fm], reduction='none')
                        w = torch.where(snr_row[mask_fm] < lowsnr_weight_edge,
                                        lowsnr_conf_weight, 1.0)
                        confidence_loss = (w * ce).sum() / w.sum().clamp(min=1e-8)
                    else:
                        confidence_loss = criterion(output3[mask_fm] / 0.1, targets_u[mask_fm])
                else:
                    confidence_loss = torch.tensor(0.0, device=args.device)
            else:
                confidence_loss = torch.tensor(0.0)

            # G5 门控新类样本的监督对比（同伪标签的新类强视图特征拉紧 -> 类内紧凑 -> 宏召回）
            if getattr(args, 'novel_supcon_weight', 0.0) > 0.0 and args.has_confidence:
                m_novel = mask_fm & (targets_u >= args.seen_classes)
                if int(m_novel.sum()) >= 4 and targets_u[m_novel].unique().numel() >= 2:
                    with torch.no_grad():
                        proj_strong = model[0](signals[weak_batch:])
                    feats_n = F.normalize(proj_strong[m_novel], dim=1)
                    sc = _get_supcon()(feats_n.unsqueeze(1), targets_u[m_novel])
                    confidence_loss = confidence_loss + args.novel_supcon_weight * sc

            # ---------- Clustering loss (使用余弦概率，匹配 ks_code) ----------
            cluster_loss = (-torch.mean(torch.sum(ks_code * torch.log(prob_cos + 1e-8), dim=1)) -
                            torch.mean(torch.sum(ks_code2 * torch.log(prob_cos2 + 1e-8), dim=1))) / 2

            # ---------- Supervised loss ----------
            if args.has_supervised:
                supervisd_loss = criterion(output[:labeled_len] / 0.1, target)
            else:
                supervisd_loss = torch.tensor(0.0)

            # 强弱一致性损失（对所有无标记样本）
            weak_prob = prob_cos2.detach()  # 弱增强的概率
            strong_log = F.log_softmax(output3 / 0.1, dim=1)  # 强增强的 log 概率
            consistency_loss = - (weak_prob * strong_log).sum(dim=1).mean()

            # ---------- Learning without Forgetting (LwF) ----------
            lwf_loss = torch.tensor(0.0, device=args.device)
            feat_distill_loss = torch.tensor(0.0, device=args.device)
            if old_teacher is not None and (args.use_lwf or args.use_feature_distill
                                            or getattr(args, 'use_afd_distill', False)):
                teacher_weak_input = torch.cat([x1, x2], dim=0).to(args.device)
                with torch.no_grad():
                    # old_teacher 是 Sequential(AWN, DINOHead)，需分别取 feature 和 logits
                    teacher_feat = old_teacher[0](teacher_weak_input)
                    # DINOHead 返回 (x_project, logits_cosine)，需解包取 logits
                    _, teacher_logits = old_teacher[1](teacher_feat)

                if args.use_lwf:
                    student_weak_logits = student_out[:weak_batch]  # [weak_batch, num_classes]
                    student_old_logits = student_weak_logits[:, :args.seen_classes]
                    lwf_loss = F.kl_div(
                        F.log_softmax(student_old_logits / args.lwf_temp, dim=-1),
                        F.softmax(teacher_logits / args.lwf_temp, dim=-1),
                        reduction='batchmean'
                    ) * (args.lwf_temp ** 2)

                if args.use_feature_distill:
                    # model[0] 为 AWN backbone，只返回 feature
                    student_feat = model[0](teacher_weak_input)
                    # 跨 stage feature distill：固定使用上一 stage frozen old_teacher 的特征
                    # 不受 --use_ema_teacher 影响，从而可与 EMA self-distill 共存
                    feat_distill_loss = F.mse_loss(student_feat, teacher_feat)

                if getattr(args, 'use_afd_distill', False):
                    # AFD-IL（IEEE TCCN 2025）importance-aware feature distillation：
                    # 用校准得到的 per-channel 权重加权逐通道 MSE，
                    # 权重 = 通道偏移与损失增量的相关性（见 calibrate_afd_weights）
                    student_feat = model[0](teacher_weak_input)
                    w = getattr(args, 'afd_channel_weights', None)
                    if w is None:
                        feat_distill_loss = F.mse_loss(student_feat, teacher_feat)
                    else:
                        feat_distill_loss = (w.to(student_feat.device) *
                                             (student_feat - teacher_feat) ** 2).mean()

            # ---------- Prototype isolation loss ----------
            proto_loss = torch.tensor(0.0, device=args.device)
            if args.use_prototype_isolation and prototypes is not None and args.seen_classes > 0:
                labeled_signals = signals[:labeled_len]
                labeled_feats = model[0](labeled_signals)
                proto_loss = prototype_isolation_loss(labeled_feats, target, prototypes, args)

            supervised_weight = max(0.3, 1.0 - 0.3 * epoch / args.increment_epochs)
            loss = (confidence_loss + supervised_weight * supervisd_loss + cluster_loss +
                    cluster_distill_loss + 0.1 * consistency_loss +
                    args.lwf_lambda * lwf_loss +
                    args.feature_distill_lambda * feat_distill_loss +
                    args.prototype_isolation_lambda * proto_loss)

            optimizer.zero_grad()
            loss.backward()
            # G3 新类行梯度放大（等效新行更高学习率；weight_g 冻结无梯度）
            if getattr(args, 'novel_lr_mult', 1.0) != 1.0 and getattr(args, 'seen_classes', 0) > 0:
                with torch.no_grad():
                    wv = model[1].last_layer.weight_v
                    if wv.grad is not None:
                        wv.grad[args.seen_classes:] *= args.novel_lr_mult
            optimizer.step()
            if args.ema_inf:
                ema_optimizer.step()

            train_unlabeled_loader.set_postfix(loss=loss.item(),
                                               lr=optimizer.param_groups[0]['lr'])

            total_loss.update(loss.item(), len(x1))
            conf_loss.update(confidence_loss.item(), len(x1))
            sup_loss.update(supervisd_loss.item(), len(x1))
            clu_loss.update(cluster_loss.item(), len(x1))
            distill_loss.update(cluster_distill_loss.item(), len(x1))
            lwf_loss_meter.update(lwf_loss.item(), len(x1))
            feat_distill_loss_meter.update(feat_distill_loss.item(), len(x1))
            proto_loss_meter.update(proto_loss.item(), len(x1))

        # ---------- ① recycled-CE 附加小批量（bank 样本 → 对齐后的新类列） ----------
        if recycle_loader is not None and recycle_w_eff > 0:
            for rsig, rlab in recycle_loader:
                rsig = rsig.to(args.device)
                rlab = rlab.to(args.device)
                _, rout = model(rsig)
                rloss = recycle_w_eff * criterion(rout / 0.1, rlab)
                optimizer.zero_grad()
                rloss.backward()
                optimizer.step()
                if args.ema_inf:
                    ema_optimizer.step()
                recycle_loss_meter.update(rloss.item(), len(rsig))

        scheduler.step()

        log_msg = (
            '====> Epoch: {}, Train Loss: {:.3f}, confidence_loss: {:.3f}, '
            'supervisd_loss: {:.3f}, cluster_loss:{:.3f}, distill_loss:{:.3f}'.format(
                epoch, total_loss.avg, conf_loss.avg,
                sup_loss.avg, clu_loss.avg, distill_loss.avg)
        )
        if args.use_lwf:
            log_msg += ', lwf_loss:{:.3f}'.format(lwf_loss_meter.avg)
        if args.use_feature_distill or getattr(args, 'use_afd_distill', False):
            log_msg += ', feat_distill_loss:{:.3f}'.format(feat_distill_loss_meter.avg)
        if args.use_prototype_isolation:
            log_msg += ', proto_loss:{:.3f}'.format(proto_loss_meter.avg)
        if use_recycle:
            log_msg += ', recycle_loss:{:.3f}'.format(recycle_loss_meter.avg)
        logger.info(log_msg)
        logger.info("threshold:{}".format(
            np.array2string(adathres.get(epoch), precision=2, suppress_small=True)
        ))
        if adathres_bins is not None:
            for b, ad_b in enumerate(adathres_bins):
                logger.info("threshold_bin{}:{}".format(
                    b, np.array2string(ad_b.get(epoch), precision=2, suppress_small=True)))

        if args.ema_inf:
            overall_acc = increment_valid(ema_model, valid_loader, logger, args)
        else:
            overall_acc = increment_valid(model, valid_loader, logger, args)

        # 保存最佳模型
        # -----------save best model in each task-----------
        if overall_acc > best_overall_acc:
            best_overall_acc = overall_acc
            if args.ema_inf:
                checkpoint = ema_model.state_dict()
            else:
                checkpoint = model.state_dict()
            torch.save(checkpoint, args.model_path)

            logger.info("best model epoch:{} | overall_acc:{:.4f}".format(epoch, overall_acc))


# Validing loop
def init_valid(model, valid_loader, logger, args):
    model.eval()

    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    valid_loader = tqdm(valid_loader, desc="Valding", colour='blue')

    with torch.no_grad():
        for signal, label, snr in valid_loader:
            signal, label = signal.to(args.device), label.to(args.device)

            _, logits = model(signal)   # 评估/测试时只用缩放后的 logits

            _, predicted = torch.max(logits.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

            valid_loader.set_postfix(acc=100. * correct / total)

    accuracy = 100. * correct / total
    return accuracy, all_preds, all_labels


def init_test(model, test_loader, logger, args):
    model.eval()

    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    test_loader = tqdm(test_loader, desc="Testing", colour='blue')

    with torch.no_grad():
        for signal, label, snr in test_loader:
            signal, label = signal.to(args.device), label.to(args.device)

            _, logits = model(signal)  # 评估/测试时只用缩放后的 logits

            _, predicted = torch.max(logits, dim=1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

            test_loader.set_postfix(acc=100. * correct / total)

    accuracy = 100. * correct / total

    logger.info(f"Test - Accuracy: {accuracy:.2f}%")


def increment_valid(model, val_loader, logger, args):
    model.eval()
    preds = []
    targets = []
    snrs_list = []

    val_loader = tqdm(val_loader, desc="Valid", colour='blue')
    with torch.no_grad():
        for signal, label, snr in val_loader:
            signal = signal.to(args.device)
            label = label.to(args.device)

            _, logits = model(signal)
            prob = F.softmax(logits, dim=1)
            conf, pred = prob.max(1)

            preds.extend(pred.cpu().numpy())
            targets.extend(label.cpu().numpy())
            snrs_list.extend(snr.cpu().numpy() if isinstance(snr, torch.Tensor) else snr)

    preds = np.array(preds, dtype=np.int64)
    targets = np.array(targets, dtype=np.int64)

    # 1. 全局聚类映射与总体准确率
    mapping, overall_acc, _ = cluster_acc(preds, targets, logger, 'all')

    # 2. 将预测映射为真实类别
    mapped_preds = np.array([mapping.get(p, -1) for p in preds])

    # 3. 定义子集掩码
    old_mask = targets < args.labeled_classes
    seen_mask = targets < args.seen_classes
    new_mask = ~seen_mask

    # 辅助函数
    def compute_acc(subset_mask, snr_mask):
        mask = subset_mask & snr_mask
        if mask.sum() == 0:
            return 0.0
        return (mapped_preds[mask] == targets[mask]).mean() * 100

    # 4. 所有数据的汇总指标
    all_mask = np.ones_like(targets, dtype=bool)
    old_acc_all = compute_acc(old_mask, all_mask)
    seen_acc_all = compute_acc(seen_mask, all_mask)
    new_acc_all = compute_acc(new_mask, all_mask)
    logger.info("Valid All Data Summary:")
    logger.info(f"old:{old_acc_all:.2f}% | seen:{seen_acc_all:.2f}% | "
                f"new:{new_acc_all:.2f}% | overall: {overall_acc * 100:.2f}%")

    return overall_acc


def increment_test(model, test_loader, logger, args):
    model.eval()
    preds = []
    targets = []
    snrs_list = []

    test_loader = tqdm(test_loader, desc="Testing", colour='blue')
    with torch.no_grad():
        for signal, label, snr in test_loader:
            signal = signal.to(args.device)
            label = label.to(args.device)

            _, logits = model(signal)
            prob = F.softmax(logits, dim=1)
            conf, pred = prob.max(1)

            preds.extend(pred.cpu().numpy())
            targets.extend(label.cpu().numpy())
            snrs_list.extend(snr.cpu().numpy() if isinstance(snr, torch.Tensor) else snr)

    preds = np.array(preds, dtype=np.int64)
    targets = np.array(targets, dtype=np.int64)
    snrs = np.array(snrs_list)

    # 1. 全局聚类映射与总体准确率
    mapping, overall_acc, _ = cluster_acc(preds, targets, logger, 'all')

    # 2. 将预测映射为真实类别
    mapped_preds = np.array([mapping.get(p, -1) for p in preds])

    # 3. 定义子集掩码
    old_mask = targets < args.labeled_classes
    seen_mask = targets < args.seen_classes
    new_mask = ~seen_mask

    # 辅助函数
    def compute_acc(subset_mask, snr_mask):
        mask = subset_mask & snr_mask
        if mask.sum() == 0:
            return 0.0
        return (mapped_preds[mask] == targets[mask]).mean() * 100

    # 4. 按 SNR 输出
    unique_snrs = np.unique(snrs)
    logger.info("Per-SNR Accuracy (old / seen / new / overall):")
    for snr_val in sorted(unique_snrs):
        snr_mask = snrs == snr_val
        old_acc = compute_acc(old_mask, snr_mask)
        seen_acc = compute_acc(seen_mask, snr_mask)
        new_acc = compute_acc(new_mask, snr_mask)
        overall = compute_acc(np.ones_like(snr_mask, dtype=bool), snr_mask)
        logger.info(f"  SNR {snr_val:>5} dB : old {old_acc:.2f}% | seen {seen_acc:.2f}% | "
                    f"new {new_acc:.2f}% | overall {overall:.2f}%")

    # 5. 所有数据的汇总指标
    all_mask = np.ones_like(targets, dtype=bool)
    old_acc_all = compute_acc(old_mask, all_mask)
    seen_acc_all = compute_acc(seen_mask, all_mask)
    new_acc_all = compute_acc(new_mask, all_mask)
    logger.info("Test All Data Summary:")
    logger.info(f"old:{old_acc_all:.2f}% | seen:{seen_acc_all:.2f}% | "
                f"new:{new_acc_all:.2f}% | overall: {overall_acc*100:.2f}%")

    return overall_acc