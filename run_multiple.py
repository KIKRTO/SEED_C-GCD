"""
多次运行 Proposed-ours-final-ablation-dynamic-budget 的某一固定配置，用于取平均。

用法示例（对 3 组 mixed 权重各跑 3 个 seed）：
    cd Proposed-ours-final-ablation-dynamic-budget
    python run_multiple.py --dataset 2016.10a --config config/2016a.yaml \
        --min_quota 15 --budget_ratio 0.90 --difficulty_strategy mixed \
        --weight_configs 0.5_0.3_0.2 0.7_0.2_0.1 0.4_0.4_0.2 \
        --num_runs 3

说明：
    - 每次运行使用不同 seed；
    - 结果保存到 results_multi/w{w_conf}_{w_confusion}_{w_scarcity}/seed{seed}/{dataset}/ 下；
    - 可用 --seeds 显式指定种子列表，覆盖 --num_runs；
    - 支持只跑单组权重：--weight_configs 0.5_0.3_0.2。
"""
import argparse
import os
import subprocess
import sys


def args_setting():
    parser = argparse.ArgumentParser(description='Run dynamic-budget multiple times for averaging')
    parser.add_argument('--config', default='config/2016a.yaml', type=str,
                        help='base yaml config file')
    parser.add_argument('--dataset', default='2016.10a', type=str,
                        help='dataset name')
    parser.add_argument('--min_quota', type=int, default=15,
                        help='min quota per class')
    parser.add_argument('--budget_ratio', type=float, default=0.90,
                        help='global budget ratio')
    parser.add_argument('--difficulty_strategy', default='mixed', type=str,
                        choices=['confidence', 'distance', 'variance', 'mixed'],
                        help='class difficulty scoring strategy')
    parser.add_argument('--memory_selection', default='peak_plus_hard', type=str,
                        choices=['peak_plus_hard', 'peak_only', 'peak_plus_random',
                                 'peak_plus_confident_diverse', 'peak_plus_confident_diverse_weighted',
                                 'peak_plus_kcenter', 'peak_plus_kcenter_balanced', 'peak_plus_kcenter_adaptive', 'peak_plus_herding',
                                 'peak_plus_confident_snr', 'peak_plus_confident_random', 'peak_plus_lossfill',
                                 'peak_plus_csrel', 'peak_plus_boundary', 'igcd_peak_knn'],
                        help='memory sample selection mode')
    parser.add_argument('--w_supp_conf', type=float, default=1.0,
                        help='weight for confidence term in weighted confident_diverse supplement')
    parser.add_argument('--w_supp_div', type=float, default=1.0,
                        help='weight for diversity term in weighted confident_diverse supplement')
    parser.add_argument('--supp_conf_threshold', type=float, default=0.5,
                        help='confidence threshold for peak_plus_confident_random supplement')
    parser.add_argument('--supp_snr_percentile', type=float, default=20.0,
                        help='bottom SNR percentile to filter out for peak_plus_confident_snr supplement')
    parser.add_argument('--kcenter_balance_factor', type=float, default=2.0,
                        help='for peak_plus_kcenter_balanced: max quota = total_budget / num_classes * factor')
    parser.add_argument('--kcenter_fill_ratio', type=float, default=1.0,
                        help='fraction of remaining quota to fill with k-center/herding supplement')
    parser.add_argument('--memax_weight', type=float, default=None,
                        help='weight for me_max entropy regularization (passed to main.py)')
    parser.add_argument('--deterministic_memory', action='store_true',
                        help='reset seed before each memory buffer update to make memory selection deterministic')
    parser.add_argument('--adaptive_use_cv', action='store_true',
                        help='use difficulty CV in adaptive k-center balance_factor computation')
    parser.add_argument('--adaptive_cv_scale', type=float, default=5.0,
                        help='scale factor for difficulty CV in adaptive k-center')
    parser.add_argument('--adaptive_min_factor', type=float, default=1.0,
                        help='minimum balance_factor for adaptive k-center')
    parser.add_argument('--weight_configs', nargs='+', type=str,
                        default=['0.5_0.3_0.2', '0.7_0.2_0.1', '0.4_0.4_0.2'],
                        help='list of mixed difficulty weight configs, e.g. 0.5_0.3_0.2')

    # Replay ratio scheduling
    parser.add_argument('--replay_ratio', type=float, default=None,
                        help='target ratio of replay samples in each mixed batch')
    parser.add_argument('--replay_schedule', type=str, default=None,
                        choices=['constant', 'linear_decay', 'cosine_decay'],
                        help='replay ratio schedule')
    parser.add_argument('--replay_warmup_epochs', type=int, default=None,
                        help='number of epochs over which to decay replay_ratio')
    parser.add_argument('--replay_ratio_min', type=float, default=None,
                        help='minimum replay_ratio when using decay schedule')

    # Learning without Forgetting distillation
    parser.add_argument('--use_lwf', action='store_true',
                        help='enable LwF logit distillation')
    parser.add_argument('--lwf_temp', type=float, default=None,
                        help='temperature for LwF distillation')
    parser.add_argument('--lwf_lambda', type=float, default=None,
                        help='weight for LwF loss')
    parser.add_argument('--use_feature_distill', action='store_true',
                        help='enable feature-level distillation')
    parser.add_argument('--feature_distill_lambda', type=float, default=None,
                        help='weight for feature distillation loss')
    parser.add_argument('--use_afd_distill', action='store_true',
                        help='AFD-IL style adaptive weighted feature distillation (replaces logit stack)')
    parser.add_argument('--afd_calib_batches', type=int, default=None,
                        help='calibration batches for AFD channel importance')
    parser.add_argument('--afd_recalib_every', type=int, default=None,
                        help='re-calibrate AFD channel weights every N epochs')
    parser.add_argument('--csrel_holdout_epochs', type=int, default=None,
                        help='CSReL holdout model training epochs')
    parser.add_argument('--freeze_memory_after_stage0', action='store_true',
                        help='ablation: freeze memory buffer after stage 0')
    parser.add_argument('--pseudo_conf_gate', type=float, default=None,
                        help='pseudo-label purification: drop bottom quantile of memory '
                             'candidates by per-class confidence at stage>0')
    parser.add_argument('--disable_distill', action='store_true',
                        help='disable multi-view self-distillation (DistillLoss) in incremental training')
    parser.add_argument('--use_ema_teacher', action='store_true',
                        help='use EMA model as self-distillation teacher')
    parser.add_argument('--ema-alpha', type=float, default=None, dest='ema_alpha',
                        help='EMA alpha for ema_model update (passed to main.py)')
    parser.add_argument('--distill_weight', type=float, default=None,
                        help='base weight for cluster_distill_loss')
    parser.add_argument('--distill_schedule', type=str, default=None,
                        choices=['constant', 'linear_decay', 'cosine_decay'],
                        help='schedule for distill_weight across incremental epochs')
    parser.add_argument('--old_class_only_distill', action='store_true',
                        help='self-distillation only on seen/old classes')
    parser.add_argument('--use_cross_stage_distill', action='store_true',
                        help='use frozen previous-stage model as DINO self-distillation teacher')
    parser.add_argument('--use_composite_teacher', action='store_true',
                        help='composite teacher: old-class dims from frozen previous-stage model, '
                             'novel-class dims from EMA model')
    parser.add_argument('--use_multi_teacher', action='store_true',
                        help='MTD-lite multi-teacher: average old-class logits of frozen previous-stage '
                             'model and EMA teacher (replaces single cross-stage teacher)')
    parser.add_argument('--gate_cross_stage_distill', action='store_true',
                        help='gate cross-stage distillation on pseudo-label in old classes')
    parser.add_argument('--fix_mixed_confusion', action='store_true',
                        help='sign fix for mixed difficulty: confusion term = 1 - (top1-top2 margin)')
    parser.add_argument('--use_prototype_isolation', action='store_true',
                        help='maintain old-class prototypes and isolate novel classes')
    parser.add_argument('--prototype_isolation_lambda', type=float, default=None,
                        help='weight for prototype isolation loss')
    parser.add_argument('--prototype_update_momentum', type=float, default=None,
                        help='EMA momentum for updating old-class prototypes')
    # ---- E 组：借鉴 OpenGCD 的三个组件 ----
    parser.add_argument('--use_recycle_cluster', action='store_true',
                        help='E1: recycle below-threshold new-class samples (passed to main.py)')
    parser.add_argument('--recycle_weight', type=float, default=None)
    parser.add_argument('--recycle_every', type=int, default=None)
    parser.add_argument('--recycle_min_samples', type=int, default=None)
    parser.add_argument('--recycle_ramp_epochs', type=int, default=None)
    parser.add_argument('--recycle_cluster_max', type=int, default=None)
    parser.add_argument('--recycle_consensus', action='store_true')
    parser.add_argument('--adathres_novel_relax', type=float, default=None)
    parser.add_argument('--novel_temp', type=float, default=None)
    parser.add_argument('--distill_warmup_epochs', type=int, default=None)
    parser.add_argument('--novel_lr_mult', type=float, default=None)
    parser.add_argument('--novel_supcon_weight', type=float, default=None)
    parser.add_argument('--kmeans_quality_select', action='store_true',
                        help='E2: best-of-N KMeans restarts by silhouette (passed to main.py)')
    parser.add_argument('--kmeans_n_init', type=int, default=None)
    parser.add_argument('--kmeans_quality_sample', type=int, default=None)
    parser.add_argument('--freeze_frontend', action='store_true',
                        help='E3: freeze AWN conv frontend during incremental stages')
    parser.add_argument('--freeze_levels', type=int, default=None)
    # ---- F 组：SNR 条件化 ----
    parser.add_argument('--snr_stratified_thresh', action='store_true',
                        help='F1: per-SNR-bin adaptive thresholds (passed to main.py)')
    parser.add_argument('--snr_thresh_edges', default=None)
    parser.add_argument('--lowsnr_conf_weight', type=float, default=None)
    parser.add_argument('--lowsnr_weight_edge', type=float, default=None)
    parser.add_argument('--num_runs', type=int, default=3,
                        help='number of repeated runs per weight config')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='explicit list of seeds (overrides --num_runs)')
    parser.add_argument('--results_root', default='results_multi', type=str,
                        help='root directory for all repeated runs')
    parser.add_argument('--skip_existing', action='store_true',
                        help='skip run if its log.txt already exists')
    return parser.parse_args()


def parse_weight_config(weight_str):
    """解析 '0.5_0.3_0.2' -> (0.5, 0.3, 0.2)"""
    parts = weight_str.strip().split('_')
    if len(parts) != 3:
        raise ValueError(f'Invalid weight config: {weight_str}. Expected format: w_conf_w_confusion_w_scarcity')
    return float(parts[0]), float(parts[1]), float(parts[2])


def main():
    args = args_setting()

    seeds = args.seeds if args.seeds is not None else [42 + i for i in range(args.num_runs)]

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Base config not found: {args.config}')

    os.makedirs(args.results_root, exist_ok=True)

    total_runs = len(args.weight_configs) * len(seeds)
    run_idx = 0

    for weight_config in args.weight_configs:
        w_conf, w_confusion, w_scarcity = parse_weight_config(weight_config)
        weight_dir = f'w{weight_config}'

        for seed in seeds:
            run_idx += 1
            save_dir = os.path.join(args.results_root, weight_dir, f'seed{seed}')
            log_path = os.path.join(save_dir, args.dataset, 'log.txt')

            if args.skip_existing and os.path.exists(log_path):
                print(f'[{run_idx}/{total_runs}] {weight_dir} seed={seed}: log.txt exists, skipping.')
                continue

            # 如果旧结果存在且不跳过，清理旧日志和模型，避免 logger 追加导致重复
            dataset_dir = os.path.join(save_dir, args.dataset)
            if os.path.exists(dataset_dir) and not args.skip_existing:
                import shutil
                shutil.rmtree(dataset_dir)
                print(f'[{run_idx}/{total_runs}] {weight_dir} seed={seed}: cleaned old results in {dataset_dir}')

            cmd = [
                sys.executable, 'main.py',
                '--config', args.config,
                '--dataset', args.dataset,
                '--min_quota', str(args.min_quota),
                '--budget_ratio', str(args.budget_ratio),
                '--difficulty_strategy', args.difficulty_strategy,
                '--memory_selection', args.memory_selection,
                '--w_conf', str(w_conf),
                '--w_confusion', str(w_confusion),
                '--w_scarcity', str(w_scarcity),
                '--w_supp_conf', str(args.w_supp_conf),
                '--w_supp_div', str(args.w_supp_div),
                '--supp_conf_threshold', str(args.supp_conf_threshold),
                '--supp_snr_percentile', str(args.supp_snr_percentile),
                '--kcenter_balance_factor', str(args.kcenter_balance_factor),
                '--kcenter_fill_ratio', str(args.kcenter_fill_ratio),
                '--seed', str(seed),
                '--save_dir', save_dir,
            ]
            if args.memax_weight is not None:
                cmd.extend(['--memax_weight', str(args.memax_weight)])
            if args.deterministic_memory:
                cmd.append('--deterministic_memory')
            if args.adaptive_use_cv:
                cmd.append('--adaptive_use_cv')
                cmd.extend(['--adaptive_cv_scale', str(args.adaptive_cv_scale)])
            if args.adaptive_min_factor != 1.0:
                cmd.extend(['--adaptive_min_factor', str(args.adaptive_min_factor)])

            if args.replay_ratio is not None:
                cmd.extend(['--replay_ratio', str(args.replay_ratio)])
            if args.replay_schedule is not None:
                cmd.extend(['--replay_schedule', args.replay_schedule])
            if args.replay_warmup_epochs is not None:
                cmd.extend(['--replay_warmup_epochs', str(args.replay_warmup_epochs)])
            if args.replay_ratio_min is not None:
                cmd.extend(['--replay_ratio_min', str(args.replay_ratio_min)])
            if args.use_lwf:
                cmd.append('--use_lwf')
            if args.lwf_temp is not None:
                cmd.extend(['--lwf_temp', str(args.lwf_temp)])
            if args.lwf_lambda is not None:
                cmd.extend(['--lwf_lambda', str(args.lwf_lambda)])
            if args.use_feature_distill:
                cmd.append('--use_feature_distill')
            if args.feature_distill_lambda is not None:
                cmd.extend(['--feature_distill_lambda', str(args.feature_distill_lambda)])
            if args.use_afd_distill:
                cmd.append('--use_afd_distill')
            if args.afd_calib_batches is not None:
                cmd.extend(['--afd_calib_batches', str(args.afd_calib_batches)])
            if args.afd_recalib_every is not None:
                cmd.extend(['--afd_recalib_every', str(args.afd_recalib_every)])
            if args.csrel_holdout_epochs is not None:
                cmd.extend(['--csrel_holdout_epochs', str(args.csrel_holdout_epochs)])
            if args.freeze_memory_after_stage0:
                cmd.append('--freeze_memory_after_stage0')
            if args.pseudo_conf_gate is not None:
                cmd.extend(['--pseudo_conf_gate', str(args.pseudo_conf_gate)])
            if args.disable_distill:
                cmd.append('--disable_distill')
            if args.use_ema_teacher:
                cmd.append('--use_ema_teacher')
            if args.ema_alpha is not None:
                cmd.extend(['--ema-alpha', str(args.ema_alpha)])
            if args.distill_weight is not None:
                cmd.extend(['--distill_weight', str(args.distill_weight)])
            if args.distill_schedule is not None:
                cmd.extend(['--distill_schedule', args.distill_schedule])
            if args.old_class_only_distill:
                cmd.append('--old_class_only_distill')
            if args.use_cross_stage_distill:
                cmd.append('--use_cross_stage_distill')
            if args.use_composite_teacher:
                cmd.append('--use_composite_teacher')
            if args.use_multi_teacher:
                cmd.append('--use_multi_teacher')
            if args.gate_cross_stage_distill:
                cmd.append('--gate_cross_stage_distill')
            if args.fix_mixed_confusion:
                cmd.append('--fix_mixed_confusion')
            if args.use_prototype_isolation:
                cmd.append('--use_prototype_isolation')
            if args.prototype_isolation_lambda is not None:
                cmd.extend(['--prototype_isolation_lambda', str(args.prototype_isolation_lambda)])
            if args.prototype_update_momentum is not None:
                cmd.extend(['--prototype_update_momentum', str(args.prototype_update_momentum)])

            # E 组透传
            if args.use_recycle_cluster:
                cmd.append('--use_recycle_cluster')
            if args.recycle_weight is not None:
                cmd.extend(['--recycle_weight', str(args.recycle_weight)])
            if args.recycle_every is not None:
                cmd.extend(['--recycle_every', str(args.recycle_every)])
            if args.recycle_min_samples is not None:
                cmd.extend(['--recycle_min_samples', str(args.recycle_min_samples)])
            if args.recycle_ramp_epochs is not None:
                cmd.extend(['--recycle_ramp_epochs', str(args.recycle_ramp_epochs)])
            if args.recycle_cluster_max is not None:
                cmd.extend(['--recycle_cluster_max', str(args.recycle_cluster_max)])
            if args.recycle_consensus:
                cmd.append('--recycle_consensus')
            if args.adathres_novel_relax is not None:
                cmd.extend(['--adathres_novel_relax', str(args.adathres_novel_relax)])
            if args.novel_temp is not None:
                cmd.extend(['--novel_temp', str(args.novel_temp)])
            if args.distill_warmup_epochs is not None:
                cmd.extend(['--distill_warmup_epochs', str(args.distill_warmup_epochs)])
            if args.novel_lr_mult is not None:
                cmd.extend(['--novel_lr_mult', str(args.novel_lr_mult)])
            if args.novel_supcon_weight is not None:
                cmd.extend(['--novel_supcon_weight', str(args.novel_supcon_weight)])
            if args.kmeans_quality_select:
                cmd.append('--kmeans_quality_select')
            if args.kmeans_n_init is not None:
                cmd.extend(['--kmeans_n_init', str(args.kmeans_n_init)])
            if args.kmeans_quality_sample is not None:
                cmd.extend(['--kmeans_quality_sample', str(args.kmeans_quality_sample)])
            if args.freeze_frontend:
                cmd.append('--freeze_frontend')
            if args.freeze_levels is not None:
                cmd.extend(['--freeze_levels', str(args.freeze_levels)])
            # F 组透传
            if args.snr_stratified_thresh:
                cmd.append('--snr_stratified_thresh')
            if args.snr_thresh_edges is not None:
                cmd.extend(['--snr_thresh_edges=' + str(args.snr_thresh_edges)])  # =号形式：负值边防 argparse 误判
            if args.lowsnr_conf_weight is not None:
                cmd.extend(['--lowsnr_conf_weight', str(args.lowsnr_conf_weight)])
            if args.lowsnr_weight_edge is not None:
                cmd.extend(['--lowsnr_weight_edge', str(args.lowsnr_weight_edge)])

            print('\n' + '=' * 60)
            print(f'[{run_idx}/{total_runs}] Running {weight_dir} with seed={seed}')
            print(f'save_dir: {save_dir}')
            print(f'Command: {" ".join(cmd)}')
            print('=' * 60)

            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f'[{run_idx}/{total_runs}] {weight_dir} seed={seed}: '
                      f'Experiment failed with return code {result.returncode}')
                break

            print(f'[{run_idx}/{total_runs}] {weight_dir} seed={seed}: Finished successfully.')

    print('\n' + '=' * 60)
    print(f'All runs finished. Results are in: {args.results_root}')
    print('=' * 60)

    analyze_script = os.path.join(os.path.dirname(__file__), 'analyze_multiple_results.py')
    if os.path.exists(analyze_script):
        cmd = [
            sys.executable, 'analyze_multiple_results.py',
            '--results_root', args.results_root,
            '--dataset', args.dataset,
        ]
        print(f'\nRunning analysis: {" ".join(cmd)}')
        subprocess.run(cmd)


if __name__ == '__main__':
    main()
