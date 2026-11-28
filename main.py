import argparse
import yaml
from config.root_config import *
from utils import *
from models.AWN_net import *
from train import *
from data.signal_dataset import (
    AddPhaseOffset, AddFrequencyOffset, Compose, H5SignalDataset, select_label,
    RMLExtractDataset, create_multi_task_split, create_train_val_test_split,
    SignalDataLoader, SignalDataset, MultiViewTransform, StrongWeakTransform)
from  plot_SNR_curves import parse_log, plot_stages
import warnings
warnings.filterwarnings("ignore")


def str2bool(v):
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')


def args_setting():
    parser = argparse.ArgumentParser(description='AWN-CL')
    parser.add_argument('--config', default='config.yaml', type=str, help='path to yaml config file')
    parser.add_argument('--seed', type=int, default=42, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--gpu', default='0', type=str, help='id(s) for CUDA_VISIBLE_DEVICES')

    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--num_workers', default=4, type=int)

    # 优化器参数设置
    parser.add_argument('--optimizer', default='AdamW', type=str)

    parser.add_argument('--init_lr', default=5e-4, type=float, help='the initial lr of sgd')
    parser.add_argument('--init_weight_decay', default=1e-4, type=float, help='weight decay of sgd')
    parser.add_argument('--increment_lr', default=5e-5, type=float, help='the initial lr of sgd')
    parser.add_argument('--increment_weight_decay', default=1e-5, type=float, help='weight decay of sgd')

    # 初始训练、增量训练参数设置
    parser.add_argument('--dataset', default='2016.10a', help='[protocol, 2016.10a, 2016.10b, 2018.01a, RML22]')
    parser.add_argument('--snr_range', default=(0, 20), type=tuple, help='the range of snr')
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--stage', default=4, type=int,
                        help='the number of stage include init stage and increment stage')
    parser.add_argument('--init_epochs', default=30, type=int)
    parser.add_argument('--labeled_classes', default=5, type=int,
                        help='the labeled classes of the dataset in init train')
    parser.add_argument('--increment_epochs', default=20, type=int)
    parser.add_argument('--increment_classes', default=2, type=int,
                        help='the incremental classes of the dataset in every stage')
    parser.add_argument('--labeled_batch_size', default=32, type=int)

    # 初始阶段训练
    parser.add_argument('--theta1', default=0.1, type=float, help='the factor of circle_loss')
    parser.add_argument('--theta2', default=0.4, type=float, help='the factor of supcon_loss')

    # 增量阶段训练
    parser.add_argument('--cosine_temp', default=0.5, type=float, help='the temp of cluster_loss')

    # memax weight for offline session
    parser.add_argument('--memax_weight', default=1.0, type=float)

    parser.add_argument('--warmup_teacher_temp', default=0.07, type=float,
                        help='Initial value for the teacher temperature.')
    parser.add_argument('--teacher_temp', default=0.04, type=float,
                        help='Final value (after linear warmup) of the teacher temperature.')
    parser.add_argument('--warmup_teacher_temp_epochs', default=10, type=int,
                        help='Number of warmup epochs for the teacher temperature.')

    # 增量阶段自蒸馏（DINO 风格）开关
    parser.add_argument('--disable_distill', action='store_true',
                        help='Disable the multi-view self-distillation (DistillLoss) in incremental training; '
                             'me_max_loss is still controlled by --memax_weight')

    # 自蒸馏改进方向
    parser.add_argument('--use_ema_teacher', action='store_true',
                        help='Use EMA model (instead of detached current model) as self-distillation teacher')
    parser.add_argument('--distill_weight', type=float, default=1.0,
                        help='Base weight for cluster_distill_loss (DistillLoss + me_max)')
    parser.add_argument('--distill_schedule', type=str, default='constant',
                        choices=['constant', 'linear_decay', 'cosine_decay'],
                        help='Schedule for distill_weight across incremental epochs')
    parser.add_argument('--old_class_only_distill', action='store_true',
                        help='Self-distillation only on seen/old classes to avoid suppressing novel classes')
    parser.add_argument('--fix_mixed_confusion', action='store_true',
                        help='Sign fix for mixed difficulty: confusion term = 1 - (top1-top2 margin), '
                             'so truly confused classes get higher difficulty/quota')
    parser.add_argument('--use_cross_stage_distill', action='store_true',
                        help='Use frozen model from previous stage as DINO self-distillation teacher')
    parser.add_argument('--use_composite_teacher', action='store_true',
                        help='Composite DINO teacher: old-class dims from frozen previous-stage model, '
                             'novel-class dims from EMA model (requires --use_ema_teacher and ema_inf)')
    parser.add_argument('--use_multi_teacher', action='store_true',
                        help='MTD-lite multi-teacher DINO distillation: average old-class logits of '
                             'frozen previous-stage model and EMA teacher (replaces the single '
                             'cross-stage teacher; requires --use_ema_teacher and ema_inf)')
    parser.add_argument('--gate_cross_stage_distill', action='store_true',
                        help='Gate cross-stage distillation: only samples whose pseudo-label '
                             'falls in old classes participate (protects novel-class learning)')
    parser.add_argument('--use_prototype_isolation', action='store_true',
                        help='Maintain old-class prototypes and pull old-class samples close while pushing novel-class samples away')
    parser.add_argument('--prototype_isolation_lambda', type=float, default=1.0,
                        help='Weight for prototype isolation loss')
    parser.add_argument('--prototype_update_momentum', type=float, default=0.9,
                        help='EMA momentum for updating old-class prototypes')

    ## Sinkhorn-Knopp parameters setting
    parser.add_argument('--sk-epsilon', default=0.1, type=float, help='epsilon for Sinkhorn-Knopp algorithm')
    parser.add_argument('--sk-iters', default=10, type=int, help='number of iterations for Sinkhorn-Knopp algorithm')
    parser.add_argument('--adjust-prior', default=-1, type=int,
                        help='whether to adjust the prior of SK-code according to labeled ratio in a batch; False: use uniform prior')
    parser.add_argument('--sk_prior_momentum', type=float, default=0.9)
    parser.add_argument('--sk_prior_blend', type=float, default=0.2, help='weight for uniform prior in blending')

    ## Structure setting
    ### Adaptive threshold
    parser.add_argument('--adathres', type=str, default='OpenFree',
                        help='OpenFree: adaptive threshold for seen and novel class groups \
                                FreeMatch: adaptive threshold for each class (1*10); \
                                trival: fix threshold')
    parser.add_argument('--adathres-init', type=float, default=-1,
                        help='initial threshold for Confidence loss. -1: use 1/num_classes')
    parser.add_argument('--adathres-alpha', type=float, default=0.99, help='alpha for adaptive threshold')
    parser.add_argument('--adathres_warm_threshold', type=float, default=0.5,
                        help='warm thresholds of Adaptive threshold')
    parser.add_argument('--adathres_min_threshold', type=float, default=0.3,
                        help='min thresholds of Adaptive threshold')
    parser.add_argument('--adathres_warmup', type=int, default=10,
                        help='warm epoch of Adaptive threshold')
    parser.add_argument('--adathres_novel_relax', type=float, default=1.0,
                        help='>1 relaxes the novel-group threshold schedule '
                             '(low-SNR plasticity boost; 1.0 = unchanged)')

    ### Logits Queue
    parser.add_argument('--queue-len', type=int, default=1024, help='length of the queue')
    ### Hard-logits (replace)
    parser.add_argument('--hard-logit', type=str2bool, default=True, help='whether to use hard-logit')
    ### Confidence loss
    parser.add_argument('--has-confidence', type=str2bool, default=True, help='whether to use confidence loss')
    ### Supervised loss
    parser.add_argument('--has-supervised', type=str2bool, default=True, help='whether to use supervised loss')
    ### EMA for Infernece
    parser.add_argument('--ema-inf', type=str2bool, default=True, help='whether to use EMA for inference. 1: true; 0: false')
    parser.add_argument('--ema-alpha', type=float, default=0.999,
                        help='Base EMA parameter for ema_model update. ')

    ### 密度选择机制参数
    parser.add_argument('--K', type=int, default=10, help='density_k')
    parser.add_argument('--K_d', type=int, default=20, help='density_k_d')
    parser.add_argument('--exemplars_per_class', type=int, default=50,
                        help='the max number of exemplars per class in density choose')
    parser.add_argument('--iou_threshold', type=float, default=0.3,
                        help='IoU threshold for NMS in density peaks')
    parser.add_argument('--min_quota', type=int, default=20,
                        help='Minimum exemplars per class in dynamic budget allocation')
    parser.add_argument('--difficulty_strategy', type=str, default='confidence',
                        choices=['confidence', 'distance', 'variance', 'mixed'],
                        help='Strategy to measure class difficulty for dynamic budget')
    parser.add_argument('--memory_selection', type=str, default='peak_plus_hard',
                        choices=['peak_plus_hard', 'peak_only', 'peak_plus_random',
                                 'peak_plus_confident_diverse', 'peak_plus_confident_diverse_weighted',
                                 'peak_plus_kcenter', 'peak_plus_kcenter_balanced', 'peak_plus_kcenter_adaptive', 'peak_plus_herding',
                                 'peak_plus_confident_snr', 'peak_plus_confident_random', 'peak_plus_lossfill',
                                 'peak_plus_csrel', 'peak_plus_boundary', 'igcd_peak_knn'],
                        help='Memory sample selection mode')
    parser.add_argument('--w_supp_conf', type=float, default=1.0,
                        help='Weight for confidence term in weighted confident_diverse supplement')
    parser.add_argument('--w_supp_div', type=float, default=1.0,
                        help='Weight for diversity term in weighted confident_diverse supplement')
    parser.add_argument('--supp_conf_threshold', type=float, default=0.5,
                        help='Confidence threshold for peak_plus_confident_random supplement')
    parser.add_argument('--supp_snr_percentile', type=float, default=20.0,
                        help='Bottom SNR percentile to filter out for peak_plus_confident_snr supplement')
    parser.add_argument('--kcenter_balance_factor', type=float, default=2.0,
                        help='For peak_plus_kcenter_balanced: max quota = total_budget / num_classes * factor')
    parser.add_argument('--kcenter_fill_ratio', type=float, default=1.0,
                        help='Fraction of remaining quota (quota - num_peak) to fill with k-center/herding supplement')
    parser.add_argument('--deterministic_memory', action='store_true',
                        help='Reset random seed before each memory buffer update to make memory selection deterministic')
    parser.add_argument('--adaptive_use_cv', action='store_true',
                        help='Use difficulty CV in adaptive k-center balance_factor computation')
    parser.add_argument('--adaptive_cv_scale', type=float, default=5.0,
                        help='Scale factor for difficulty CV in adaptive k-center')
    parser.add_argument('--adaptive_min_factor', type=float, default=1.0,
                        help='Minimum balance_factor for adaptive k-center')
    parser.add_argument('--budget_ratio', type=float, default=1.0,
                        help='Ratio of total memory budget relative to num_classes * exemplars_per_class')
    parser.add_argument('--w_conf', type=float, default=0.5,
                        help='Weight for confidence term in mixed difficulty (1 - mean_conf)')
    parser.add_argument('--w_confusion', type=float, default=0.3,
                        help='Weight for confusion term in mixed difficulty (top1_prob - top2_prob)')
    parser.add_argument('--w_scarcity', type=float, default=0.2,
                        help='Weight for peak scarcity term in mixed difficulty (1 / (num_peaks + 1))')

    ### Replay ratio scheduling
    parser.add_argument('--replay_ratio', type=float, default=None,
                        help='Target ratio of replay (old) samples in each mixed batch; '
                             'None means use labeled_batch_size (backward compatible)')
    parser.add_argument('--replay_schedule', type=str, default='constant',
                        choices=['constant', 'linear_decay', 'cosine_decay'],
                        help='How replay_ratio changes across incremental epochs')
    parser.add_argument('--replay_warmup_epochs', type=int, default=0,
                        help='Number of epochs over which to decay replay_ratio; 0 means no decay')
    parser.add_argument('--replay_ratio_min', type=float, default=0.25,
                        help='Minimum replay_ratio when using a decay schedule')

    ### Learning without Forgetting (LwF) distillation
    parser.add_argument('--use_lwf', action='store_true',
                        help='Enable Learning without Forgetting logit distillation from previous stage')
    parser.add_argument('--lwf_temp', type=float, default=2.0,
                        help='Temperature for LwF KL distillation')
    parser.add_argument('--lwf_lambda', type=float, default=1.0,
                        help='Weight for LwF loss')
    parser.add_argument('--use_feature_distill', action='store_true',
                        help='Enable feature-level distillation from previous stage')
    parser.add_argument('--feature_distill_lambda', type=float, default=1.0,
                        help='Weight for feature distillation loss')
    parser.add_argument('--use_afd_distill', action='store_true',
                        help='AFD-IL (IEEE TCCN 2025) style importance-aware adaptive weighted '
                             'feature distillation; replaces the LwF / cross-stage logit '
                             'distillation stack (mutually exclusive with them)')
    parser.add_argument('--afd_calib_batches', type=int, default=50,
                        help='Calibration batches for AFD channel importance (corr of feature '
                             'shift vs loss increase); only old-class pseudo-label samples used')
    parser.add_argument('--afd_recalib_every', type=int, default=1,
                        help='Re-calibrate AFD channel weights every N epochs (1 = every epoch)')
    parser.add_argument('--csrel_holdout_epochs', type=int, default=20,
                        help='CSReL holdout model training epochs (extra cost per stage)')
    parser.add_argument('--freeze_memory_after_stage0', action='store_true',
                        help='Ablation: build memory buffer only at stage 0 and freeze it '
                             '(skip per-stage re-selection with pseudo-labels)')
    parser.add_argument('--pseudo_conf_gate', type=float, default=0.0,
                        help='Pseudo-label purification: at stage>0, drop the bottom '
                             'quantile (this value, e.g. 0.3) of memory candidates by '
                             'per-class pseudo-label confidence (0 = disabled)')

    ### ---- E 组：借鉴 OpenGCD 的三个组件（默认全关，向后兼容） ----
    # ① 低置信样本聚类回收（对标 OG 的 uncertainty→NCD 回收通路）
    parser.add_argument('--use_recycle_cluster', action='store_true',
                        help='E1: recycle below-threshold, new-class-predicted unlabeled '
                             'samples via feature clustering + recycled CE (OG-inspired)')
    parser.add_argument('--recycle_weight', type=float, default=1.0,
                        help='E1: weight of the recycled-CE loss')
    parser.add_argument('--recycle_every', type=int, default=1,
                        help='E1: rebuild the recycle bank every N epochs (1 = every epoch)')
    parser.add_argument('--recycle_min_samples', type=int, default=200,
                        help='E1: skip recycling when the candidate pool is smaller than this')
    parser.add_argument('--recycle_ramp_epochs', type=int, default=5,
                        help='E1: linear warmup length (epochs) for recycle_weight')
    parser.add_argument('--recycle_cluster_max', type=int, default=50000,
                        help='E1: cap on candidate count fed to KMeans (subsampled if larger)')
    parser.add_argument('--recycle_consensus', action='store_true',
                        help='E1v2: keep only candidates whose prediction agrees with '
                             'the KMeans cluster assignment (drops misclustered noise)')
    # G 组：新类可塑性增压三机制（默认全关，向后兼容）
    parser.add_argument('--novel_temp', type=float, default=1.0,
                        help='G1: <1 锐化新类行 softmax（如 0.5），提升新类置信度以通过门控')
    parser.add_argument('--distill_warmup_epochs', type=int, default=0,
                        help='G2: 每个增量 stage 前 N epoch 跳过自蒸馏损失')
    parser.add_argument('--novel_lr_mult', type=float, default=1.0,
                        help='G3: 新类头行梯度乘数（等效更高学习率，如 2.0)')
    parser.add_argument('--novel_supcon_weight', type=float, default=0.0,
                        help='G5: 门控内伪标签为新类的强视图特征加监督对比损失的权重（如 1.0）')
    # ② 新类头 KMeans 初始化的聚类质量准则（silhouette 选最优重启）
    parser.add_argument('--kmeans_quality_select', action='store_true',
                        help='E2: best-of-N KMeans restarts by silhouette for new-head init')
    parser.add_argument('--kmeans_n_init', type=int, default=10,
                        help='E2: number of KMeans restarts to score')
    parser.add_argument('--kmeans_quality_sample', type=int, default=4096,
                        help='E2: subsample size for silhouette scoring')
    # ③ 增量阶段前端冻结（冻结 AWN 卷积前端，BN 一并锁定统计量）
    parser.add_argument('--freeze_frontend', action='store_true',
                        help='E3: freeze AWN conv1/conv2/conv3 during incremental stages')
    parser.add_argument('--freeze_levels', type=int, default=0,
                        help='E3: additionally freeze the first N wavelet levels (0 = none)')
    # ---- F 组：SNR 条件化（攻 RML22 负 SNR 坍缩区病因，2026-10-02 混淆矩阵分析驱动） ----
    parser.add_argument('--snr_stratified_thresh', action='store_true',
                        help='F1: per-SNR-bin adaptive confidence thresholds '
                             '(low-SNR samples get their own threshold curve)')
    parser.add_argument('--snr_thresh_edges', default='-6,6',
                        help='F1: comma-separated SNR bin edges (default -6,6 -> 3 bins)')
    parser.add_argument('--lowsnr_conf_weight', type=float, default=1.0,
                        help='F2: weight of confidence loss for samples with SNR below '
                             '--lowsnr_weight_edge (1.0 = disabled)')
    parser.add_argument('--lowsnr_weight_edge', type=float, default=0.0,
                        help='F2: SNR edge below which confidence loss is down-weighted')

    ### 特征提取网络AWN
    parser.add_argument('--num-levels', type=int, default=1, help='the level of AWN')

    ### DINO参数
    parser.add_argument('--n_layers', type=int, default=1, help='the n_layers of DINO')
    parser.add_argument('--hidden_dim', type=int, default=512, help='the hidden_dim of DINO')

    ### 保存路径
    parser.add_argument('--save_dir', default=exp_root, type=str,
                        help='the path to save the model and logs')

    # 先解析一次，只获取 config 文件路径
    cmd_args, remaining = parser.parse_known_args()

    # 加载 YAML 配置
    yaml_config = {}
    if os.path.exists(cmd_args.config):
        with open(cmd_args.config, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f) or {}

    # 用 YAML 的值设置默认值，然后重新解析全部命令行参数
    # 注意：命令行参数优先级应高于 YAML 配置
    parser.set_defaults(**yaml_config)
    args = parser.parse_args()

    return args


def freeze_backbone(model):
    # 对于 CNN 类型主干（如 ResNet）：
    # 非首次训练时全部冻结。
    if isinstance(model, nn.Module):
        for name, param in model.named_parameters():
            if "SE_attention" in name or "mlp" in name or "last_layer.weight_v" in name:
            # if "SE_attention" in name or "mlp" in name or "last_layer" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    # for name, param in model.named_parameters():
    #     print("{} : {}  |  requries_grad:{}".format(name, param.shape, param.requires_grad))



if __name__ == '__main__':
    args = args_setting()
    setup_seed(args.seed)
    args.device = torch.device("cuda:" + args.gpu if torch.cuda.is_available() else "cpu")

    # ----------create the output log---------
    log_dir = os.path.join(args.save_dir, args.dataset)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_dir = str(log_dir)
    logger = create_logger(os.path.join(log_dir, 'log.txt'))

    for arg in vars(args):
        logger.info('{} : {}'.format(arg, getattr(args, arg)))

        # --------------- 读取数据、划分任务、创建 dataloader -----------------#
    if args.dataset in ['2016.10a', '2016.10b', '2018.01a', 'RML22']:
        # 优先使用按数据集名映射的路径，找不到则回退到 RML_path
        dataset_root = RML_DATASET_PATHS.get(args.dataset, RML_path)
        dataset = RMLExtractDataset(
            root=dataset_root,
            dataset=args.dataset,
            num_classes=args.labeled_classes + (args.stage - 1) * args.increment_classes,
            snr_range=args.snr_range,
        )

        RML_train_data, RML_val_data, RML_test_data, _ = create_train_val_test_split(
            Signals=dataset.signals,
            Labels=dataset.labels,
            SNRs=dataset.snrs,
            snrs=dataset.snrs_list,
            mods=dataset.mods,
            logger=logger,
            val_size=0.2,
            test_size=0.2,
        )

        # --------- split different tasks (返回 LazyTaskDataset) --------------
        RML_train_task = create_multi_task_split(RML_train_data, n_tasks=args.stage)
        RML_val_task = create_multi_task_split(RML_val_data, n_tasks=args.stage)
        RML_test_task = create_multi_task_split(RML_test_data, n_tasks=args.stage)

    # 初始化密度选择机制
    density = density_choose(logger, args)

    # AFD 蒸馏与 LwF / 跨 stage logit 蒸馏互斥（蒸馏栈替换口径）
    if args.use_afd_distill and (args.use_lwf or args.use_cross_stage_distill
                                 or args.use_feature_distill or args.use_composite_teacher
                                 or args.use_multi_teacher):
        raise ValueError(
            '--use_afd_distill replaces the logit/feature distillation stack; '
            'do not combine with --use_lwf / --use_cross_stage_distill / '
            '--use_feature_distill / --use_composite_teacher / --use_multi_teacher')

    for stage_id in range(args.stage):
        logger.info("#" * 10)
        logger.info(f"stage:{stage_id}")
        logger.info("#" * 10)

        args.stage_id = stage_id  # 当前stage
        args.num_classes = args.labeled_classes + stage_id * args.increment_classes  # stage-i中的类别数

        # ------- 添加频率偏移和相位偏移 ---------#

        train_strong_transform = Compose([
            # AddFrequencyOffset(fs=args.fs, freq_offset_ratio=1e-2),
            AddPhaseOffset(phase_offset_ratio=1.0)])
        if args.stage_id == 0:
            train_transform = MultiViewTransform(base_transform=train_strong_transform, n_views=args.n_views)
        else:
            train_weak_transform = Compose([
                # AddFrequencyOffset(fs=args.fs, freq_offset_ratio=5e-3),
                AddPhaseOffset(phase_offset_ratio=0.5)])
            train_transform = StrongWeakTransform(
                weak_transform=train_weak_transform,
                strong_transform=train_strong_transform)

        if args.dataset in ['2016.10a', '2016.10b', '2018.01a', 'RML22']:
            train_task = select_label(RML_train_task[args.stage_id], label_num=args.num_classes)
            val_task = select_label(RML_val_task[args.stage_id], label_num=args.num_classes)
            test_task = select_label(RML_test_task[args.stage_id], label_num=args.num_classes)

            train_task = train_task.set_transform(train_transform)

            # ---------- create the data_loader --------------
            train_loader = SignalDataLoader(train_task, batch_size=args.batch_size, shuffle=True,
                                            num_workers=args.num_workers)
            val_loader = SignalDataLoader(val_task, batch_size=args.batch_size, shuffle=False,
                                          num_workers=args.num_workers, drop_last=False)
            test_loader = SignalDataLoader(test_task, batch_size=args.batch_size, shuffle=False,
                                           num_workers=args.num_workers, drop_last=False)

        elif args.dataset == 'protocol':
            # 与 OpenGCD/CAMP 的 protocol 设置对齐：
            #   - stage 0 (init) 使用 TrainData_awgn_STPos0_WLen2048.h5
            #   - stage i>0 使用 TestData{i}_awgn_STPos0_WLen2048.h5
            # 若 TrainData 不存在，则回退到原来的 TestData{stage_id+1} 方式。
            train_data_file = os.path.join(protocol_path, 'TrainData_awgn_STPos0_WLen2048.h5')
            if args.stage_id == 0 and os.path.exists(train_data_file):
                file_name = train_data_file
                logger.info(f"Protocol stage 0 (init): using TrainData")
            else:
                # stage_id=1 -> TestData1, stage_id=2 -> TestData2, ...
                file_name = os.path.join(protocol_path, 'TestData' + str(args.stage_id) + '_awgn_STPos0_WLen2048.h5')
                logger.info(f"Protocol stage {args.stage_id}: using TestData{args.stage_id}")
            dataset = H5SignalDataset(h5_file=file_name, snr_range=args.snr_range)

            # 过滤掉当前 stage 尚未引入的类别（与 RML 数据集的 select_label 行为一致）
            mask = dataset.labels < args.num_classes
            filtered_signals = dataset.signals[mask]
            filtered_labels = dataset.labels[mask]
            filtered_snrs = dataset.snrs[mask]

            train_data, val_data, test_data, test_idx = create_train_val_test_split(
                Signals=filtered_signals,
                Labels=filtered_labels,
                SNRs=filtered_snrs,
                snrs=torch.unique(filtered_snrs),
                mods=torch.unique(filtered_labels),
                logger=logger,
            )

            # ------------ turn data into Dataset ------------
            train_task = SignalDataset(*train_data, transform=train_transform)
            val_task = SignalDataset(*val_data)
            test_task = SignalDataset(*test_data)

            # ---------- create the data_loader --------------
            train_loader = SignalDataLoader(train_task, batch_size=args.batch_size, shuffle=True,
                                            num_workers=args.num_workers)
            val_loader = SignalDataLoader(val_task, batch_size=args.batch_size, shuffle=False,
                                          num_workers=args.num_workers, drop_last=False)
            test_loader = SignalDataLoader(test_task, batch_size=args.batch_size, shuffle=False,
                                           num_workers=args.num_workers, drop_last=False)
        else:
            raise ValueError('Unknown dataset')

        # 模型参数保存路径
        args.model_path = os.path.join(log_dir, 'stage' + str(stage_id) + '_best_model.pth')
        args.feature_dim = 64 * (args.num_levels + 1)

        # 创建模型
        model = torch.nn.Sequential(
            AWN(num_levels=args.num_levels),
            DINOHead(in_dim=args.feature_dim, out_dim=args.num_classes,
                     nlayers=args.n_layers, hidden_dim=args.hidden_dim)
        )
        model.to(args.device)

        # --------------------------
        # 初始训练过程
        # ---------------------------
        if stage_id == 0:
            # 首先检查当前 stage 是否已有最佳模型
            if os.path.exists(args.model_path):
                logger.info(f"Loading existing best model for stage {stage_id} from: {args.model_path}")
                checkpoint = torch.load(args.model_path, map_location=args.device, weights_only=False)
                # 直接加载完整模型
                model.load_state_dict(checkpoint)
                logger.info(f"Existing best model for stage {stage_id} loaded, skipping init_train")
            else:
                logger.info(f"No best model for stage {stage_id}, starting from previous stage")
                init_train(model, train_loader, val_loader, logger, args)
            # 测试
            init_test(model, test_loader, logger, args)
            # 更新密度选择机制缓存的样本
            if getattr(args, 'deterministic_memory', False):
                setup_seed(args.seed)
                logger.info(f'Reset seed to {args.seed} for deterministic memory selection')
            holdout_model = None
            if args.memory_selection == 'peak_plus_csrel':
                holdout_model = train_holdout_model(model, train_loader, args, logger)
            density.update_memory_buffer(model, train_loader, num_classes=args.num_classes,
                                         holdout_model=holdout_model)

        # ---------------------------
        # 增量学习过程
        # ---------------------------
        else:
            # stage-i中已见的类别数，即上一阶段的类别数量
            args.seen_classes = args.labeled_classes + (stage_id - 1) * args.increment_classes

            # 首先检查当前 stage 是否已有最佳模型
            if os.path.exists(args.model_path):
                logger.info(f"Loading existing best model for stage {stage_id} from: {args.model_path}")
                checkpoint = torch.load(args.model_path)
                # 直接加载完整模型
                model.load_state_dict(checkpoint)
                logger.info(f"Existing best model for stage {stage_id} loaded, skipping incremental_train")
            else:
                # 没有当前 stage 的最佳模型，需要从上个 stage 开始训练
                logger.info(f"No best model for stage {stage_id}, starting from previous stage")
                # 加载上个stage保存的模型参数(分类头last_layer除外)
                args.pre_model_path = os.path.join(log_dir, 'stage' + str(stage_id - 1) + '_best_model.pth')
                checkpoint = torch.load(args.pre_model_path, map_location=args.device, weights_only=False)

                # 可选：构造上一 stage 的冻结 teacher，用于 LwF / 跨 stage 自蒸馏 / feature distill / 多教师
                old_teacher = None
                if args.use_lwf or args.use_feature_distill or args.use_cross_stage_distill or args.use_composite_teacher or args.use_multi_teacher or args.use_afd_distill:
                    old_teacher = torch.nn.Sequential(
                        AWN(num_levels=args.num_levels),
                        DINOHead(in_dim=args.feature_dim, out_dim=args.seen_classes,
                                 nlayers=args.n_layers, hidden_dim=args.hidden_dim)
                    )
                    old_teacher.load_state_dict(checkpoint)
                    old_teacher.to(args.device)
                    old_teacher.eval()
                    for param in old_teacher.parameters():
                        param.requires_grad = False
                    logger.info(f"Created frozen old teacher (seen_classes={args.seen_classes}) for distillation")

                # 过滤掉 last_layer 相关参数，加载其余部分
                state_dict_filtered = {k: v for k, v in checkpoint.items() if "last_layer" not in k}
                model.load_state_dict(state_dict_filtered, strict=False)

                # 单独处理 last_layer 的部分权重
                with torch.no_grad():
                    old_weight_v = checkpoint["1.last_layer.weight_v"]
                    new_head = get_kmeans_centroid_for_new_head(train_loader, args)
                    model[1].last_layer.weight_v.data[:args.seen_classes] = old_weight_v
                    model[1].last_layer.weight_v.data[args.seen_classes:] = new_head

                # 冻结特征提取网络(AWN)的主干部分
                # freeze_backbone(model)

                # 增量学习
                incremental_train(model, train_loader, val_loader, logger, args,
                                    density=density, old_teacher=old_teacher, transform=train_transform)

            # 测试
            increment_test(model, test_loader, logger, args)

            # 更新密度选择机制缓存的样本
            if getattr(args, 'freeze_memory_after_stage0', False):
                logger.info('freeze_memory_after_stage0 enabled: skip memory buffer update')
            else:
                if getattr(args, 'deterministic_memory', False):
                    setup_seed(args.seed)
                    logger.info(f'Reset seed to {args.seed} for deterministic memory selection')
                holdout_model = None
                if args.memory_selection == 'peak_plus_csrel':
                    holdout_model = train_holdout_model(model, train_loader, args, logger)
                density.update_memory_buffer(model, train_loader, num_classes=args.num_classes,
                                             holdout_model=holdout_model)

    # 绘制SNR曲线
    data = parse_log(os.path.join(log_dir, 'log.txt'))
    if data:
        plot_stages(data, save_name=args.dataset)
    else:
        print("未能解析到任何有效数据，请检查文件路径和格式。")

