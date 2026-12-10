import csv
import datetime
import logging
import math
import os
import re
import time
from copy import deepcopy
from os import path as osp

import numpy as np
import torch
from tqdm import tqdm

from basicsr.data import build_dataloader, build_dataset
from basicsr.data.data_sampler import EnlargedSampler
from basicsr.data.prefetch_dataloader import CPUPrefetcher, CUDAPrefetcher
from basicsr.metrics import calculate_metric
from basicsr.models import build_model
from basicsr.utils import (AvgTimer, MessageLogger, check_resume, get_env_info, get_root_logger, get_time_str,
                           init_tb_logger, init_wandb_logger, make_exp_dirs, mkdir_and_rename, scandir,
                           tensor2img, imwrite)
from basicsr.utils.options import copy_opt_file, dict2str, parse_options


def init_tb_loggers(opt):
    if (opt['logger'].get('wandb') is not None) and (opt['logger']['wandb'].get('project')
                                                     is not None) and ('debug' not in opt['name']):
        assert opt['logger'].get('use_tb_logger') is True, 'should turn on tensorboard when using wandb'
        init_wandb_logger(opt)
    tb_logger = None
    if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name']:
        tb_logger = init_tb_logger(log_dir=osp.join(opt['root_path'], 'tb_logger', opt['name']))
    return tb_logger


def create_train_val_test_dataloader(opt, logger):
    """Create train, val and test loaders from opt['datasets'].

    Supported dataset keys:
      train
      val, val_1, val_xxx
      test, test_1, test_xxx
    """
    train_loader, train_sampler = None, None
    val_loaders, test_loaders = [], []
    total_epochs, total_iters = None, int(opt['train']['total_iter'])

    for phase, dataset_opt in opt['datasets'].items():
        phase_root = phase.split('_')[0]

        if phase_root == 'train':
            dataset_enlarge_ratio = dataset_opt.get('dataset_enlarge_ratio', 1)
            train_set = build_dataset(dataset_opt)
            train_sampler = EnlargedSampler(train_set, opt['world_size'], opt['rank'], dataset_enlarge_ratio)
            train_loader = build_dataloader(
                train_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=train_sampler,
                seed=opt['manual_seed'])

            num_iter_per_epoch = math.ceil(
                len(train_set) * dataset_enlarge_ratio / (dataset_opt['batch_size_per_gpu'] * opt['world_size']))
            total_epochs = math.ceil(total_iters / num_iter_per_epoch)
            logger.info('Training statistics:'
                        f'\n\tNumber of train images: {len(train_set)}'
                        f'\n\tDataset enlarge ratio: {dataset_enlarge_ratio}'
                        f'\n\tBatch size per gpu: {dataset_opt["batch_size_per_gpu"]}'
                        f'\n\tWorld size (gpu number): {opt["world_size"]}'
                        f'\n\tRequire iter number per epoch: {num_iter_per_epoch}'
                        f'\n\tTotal epochs: {total_epochs}; iters: {total_iters}.')

        elif phase_root == 'val':
            val_set = build_dataset(dataset_opt)
            val_loader = build_dataloader(
                val_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
            logger.info(f'Number of val images/folders in {dataset_opt["name"]}: {len(val_set)}')
            val_loaders.append(val_loader)

        elif phase_root == 'test':
            test_set = build_dataset(dataset_opt)
            test_loader = build_dataloader(
                test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
            logger.info(f'Number of test images/folders in {dataset_opt["name"]}: {len(test_set)}')
            test_loaders.append(test_loader)

        else:
            raise ValueError(f'Dataset phase {phase} is not recognized. Use train/val/test prefixes.')

    if train_loader is None:
        raise RuntimeError('No train dataset found in opt["datasets"].')

    return train_loader, train_sampler, val_loaders, test_loaders, total_epochs, total_iters


def load_resume_state(opt):
    resume_state_path = None
    if opt['auto_resume']:
        state_path = osp.join('experiments', opt['name'], 'training_states')
        if osp.isdir(state_path):
            states = list(scandir(state_path, suffix='state', recursive=False, full_path=False))
            if len(states) != 0:
                states = [float(v.split('.state')[0]) for v in states]
                resume_state_path = osp.join(state_path, f'{max(states):.0f}.state')
                opt['path']['resume_state'] = resume_state_path
    else:
        if opt['path'].get('resume_state'):
            resume_state_path = opt['path']['resume_state']

    if resume_state_path is None:
        return None

    device_id = torch.cuda.current_device()
    resume_state = torch.load(resume_state_path, map_location=lambda storage, loc: storage.cuda(device_id))
    check_resume(opt, resume_state['iter'])
    return resume_state


def safe_img_name(path_like):
    """Create a filesystem-safe image id from normal paths or H5-style path:index strings."""
    if isinstance(path_like, (list, tuple)):
        path_like = path_like[0]
    s = str(path_like)
    s = osp.splitext(osp.basename(s))[0]
    s = re.sub(r'[^A-Za-z0-9_.-]+', '_', s)
    return s[:180]


def extract_cell_id(path_like):
    """ Extract CELL<number> from an SRCaco2 image/path name.
        tile_LowRes512-7_0_0_320_1664_1984_CELL2 -> CELL2 """
    if isinstance(path_like, (list, tuple)):
        path_like = path_like[0]
    match = re.search( r'(CELL\d+)', str(path_like), flags=re.IGNORECASE )
    if match:
        return match.group(1).upper()
    return 'UNKNOWN'

def crop_roi(img, roi_opt):
    """Crop image ROI. Supports center crop or explicit x/y/w/h.

    roi_opt examples:
      {'mode': 'center', 'size': 128}
      {'x': 64, 'y': 64, 'w': 128, 'h': 128}
    """
    h, w = img.shape[:2]

    if roi_opt is None:
        return img

    if all(k in roi_opt for k in ['x', 'y', 'w', 'h']):
        x, y, rw, rh = int(roi_opt['x']), int(roi_opt['y']), int(roi_opt['w']), int(roi_opt['h'])
    else:
        size = int(roi_opt.get('size', roi_opt.get('crop_size', min(h, w) // 2)))
        rh = rw = min(size, h, w)
        y = max(0, (h - rh) // 2)
        x = max(0, (w - rw) // 2)

    return img[y:y + rh, x:x + rw, ...]


def resolve_final_test_paths(opt, dataset_name):
    """Resolve robust final-test output directories for a training run.

    BasicSR training options normally define ``experiments_root`` and
    ``visualization`` but may not define ``results_root``. Final-test metrics
    are therefore stored inside the experiment directory by default.
    """
    path_opt = opt.setdefault('path', {})

    experiment_root = path_opt.get('experiments_root')
    if not experiment_root:
        root_path = opt.get('root_path', osp.abspath('.'))
        experiment_root = osp.join(root_path, 'experiments', opt['name'])
        path_opt['experiments_root'] = experiment_root

    results_root = path_opt.get('results_root') or experiment_root
    visualization_root = path_opt.get('visualization') or osp.join(experiment_root, 'visualization')

    # Persist the resolved values so subsequent code and logs see consistent paths.
    path_opt.setdefault('results_root', results_root)
    path_opt.setdefault('visualization', visualization_root)

    dataset_dir = safe_img_name(dataset_name)
    result_root = osp.join(results_root)
    vis_root = osp.join(visualization_root, dataset_dir)

    os.makedirs(result_root, exist_ok=True)
    return result_root, vis_root


def write_metrics_csv(rows, metric_csv):
    """Write per-image metric rows, including a valid empty CSV if needed."""
    all_keys = sorted({key for row in rows for key in row.keys()} - {'image'})
    fieldnames = ['image'] + all_keys

    with open(metric_csv, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(summary, summary_csv):
    """Write aggregate metrics in a stable two-column CSV format."""
    with open(summary_csv, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['metric', 'value'])
        for key, value in summary.items():
            writer.writerow([key, value])


def summarize_rows(rows, metric_names, prefix=''):
    summary = {}
    for m in metric_names:
        key = f'{prefix}{m}'
        vals = [r[key] for r in rows if key in r and r[key] is not None]
        if len(vals) == 0:
            continue
        vals = np.asarray(vals, dtype=np.float64)
        summary[f'{key}_mean'] = float(np.mean(vals))
        summary[f'{key}_std'] = float(np.std(vals))
    return summary


def summarize_rows_by_cell(
    rows,
    metric_names,
    roi_enabled=True,
):
    """Compute full-image and ROI summaries separately for each cell."""
    grouped_rows = {}

    for row in rows:
        cell_id = row.get('cell', 'UNKNOWN')
        grouped_rows.setdefault(cell_id, []).append(row)

    summaries = {}

    for cell_id in sorted(grouped_rows):
        cell_rows = grouped_rows[cell_id]

        full_summary = summarize_rows(
            cell_rows,
            metric_names,
            prefix='',
        )

        roi_summary = {}
        if roi_enabled:
            roi_summary = summarize_rows(
                cell_rows,
                metric_names,
                prefix='roi_',
            )

        summaries[cell_id] = {
            'count': len(cell_rows),
            **full_summary,
            **roi_summary,
        }

    return summaries

def write_combined_metrics_csv(
    rows,
    summary,
    cell_summaries,
    metric_names,
    csv_path,
    roi_enabled=True,
):
    """
    Save per-image, overall-summary, and per-cell-summary results
    into a single CSV file.
    """

    fieldnames = [
        'row_type',
        'image',
        'cell',
        'count',
    ]

    for metric_name in metric_names:
        fieldnames.append(metric_name)

        if roi_enabled:
            fieldnames.append(f'roi_{metric_name}')

        fieldnames.extend([
            f'{metric_name}_mean',
            f'{metric_name}_std',
        ])

        if roi_enabled:
            fieldnames.extend([
                f'roi_{metric_name}_mean',
                f'roi_{metric_name}_std',
            ])

    with open(csv_path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction='ignore',
        )
        writer.writeheader()

        # -------------------------------------------------------------
        # Per-image rows
        # -------------------------------------------------------------
        for row in rows:
            writer.writerow({
                'row_type': 'image',
                **row,
            })

        # -------------------------------------------------------------
        # Overall summary row
        # -------------------------------------------------------------
        writer.writerow({
            'row_type': 'overall_summary',
            'image': '',
            'cell': 'ALL',
            'count': len(rows),
            **summary,
        })

        # -------------------------------------------------------------
        # Per-cell summary rows
        # -------------------------------------------------------------
        for cell_id, cell_summary in cell_summaries.items():
            writer.writerow({
                'row_type': 'cell_summary',
                'image': '',
                'cell': cell_id,
                **cell_summary,
            })

def format_metric_summary(
    title,
    summary,
    metric_names,
    roi_enabled=True,
    count=None,
):
    lines = [title]

    if count is not None:
        lines.append(f'\t # images : {count}')

    for metric_name in metric_names:
        full_value = summary.get(
            f'{metric_name}_mean'
        )
        roi_value = summary.get(
            f'roi_{metric_name}_mean'
        )

        if full_value is None:
            continue

        if roi_enabled and roi_value is not None:
            lines.append(
                f'\t # {metric_name:<8}: '
                f'{full_value:>8.4f}'
                f'    ROI: {roi_value:>8.4f}'
            )
        else:
            lines.append(
                f'\t # {metric_name:<8}: '
                f'{full_value:>8.4f}'
            )

    return '\n'.join(lines)


def get_dataset_phase(dataloader):
    dataset_opt = getattr(dataloader.dataset, 'opt', {}) or {}

    phase = str(
        dataset_opt.get(
            'phase',
            dataset_opt.get('split', ''),
        )
    ).lower()

    dataset_name = str(
        dataset_opt.get('name', '')
    ).lower()

    if phase in {'train', 'val', 'test'}:
        return phase

    for candidate in ('test', 'val', 'train'):
        if (
            f'_{candidate}' in dataset_name
            or dataset_name.endswith(candidate)
        ):
            return candidate

    return 'test'

def resolve_save_img(opt, dataloader, default=False):
    """Resolve save_img independently for train/val/test evaluation."""

    dataset_opt = getattr(dataloader.dataset, 'opt', {}) or {}

    phase = str(
        dataset_opt.get(
            'phase',
            dataset_opt.get('split', '')
        )
    ).lower()

    dataset_name = str(
        dataset_opt.get('name', '')
    ).lower()

    # Resolve phase from dataset name when phase is unavailable.
    if phase not in {'train', 'val', 'test'}:
        if '_test' in dataset_name or dataset_name.endswith('test'):
            phase = 'test'
        elif '_val' in dataset_name or dataset_name.endswith('val'):
            phase = 'val'
        elif '_train' in dataset_name or dataset_name.endswith('train'):
            phase = 'train'

    if phase == 'test':
        return bool(
            opt.get('test', {}).get(
                'save_img',
                default,
            )
        )

    if phase == 'val':
        return bool(
            opt.get('val', {}).get(
                'save_img',
                default,
            )
        )

    if phase == 'train':
        return bool(
            opt.get('train_eval', {}).get(
                'save_img',
                default,
            )
        )

    return bool(default)

@torch.no_grad()
def final_test_with_roi(model, test_loader, opt, logger, current_iter='latest'):
    """Final test evaluator with full-image and ROI metrics.

    It writes:
      experiments/<exp>/final_test/<dataset>/per_image_metrics.csv
      experiments/<exp>/final_test/<dataset>/summary_metrics.csv
      experiments/<exp>/visualization/final_test/<dataset>/*_SR.png

    If ``path.results_root`` is present, metric files are written there instead.
    """
    dataset_opt = getattr( test_loader.dataset,'opt',{},)
    dataset_name = dataset_opt.get('name','unknown_dataset',)
    metrics = opt.get('val', {}).get('metrics', {})
    metric_names = list(metrics.keys())
    split_name = get_dataset_phase(test_loader)
    split_opt = (opt.get('evaluation', {}).get(split_name, {}))

    test_opt = opt.get('test', {})

    save_img = bool( split_opt.get('save_img',
            opt.get(split_name, {}).get('save_img',False,),))

    roi_enabled = bool(split_opt.get( 'roi_eval',
            opt.get('test', {}).get( 'roi_eval',True,),))

    roi_opt = split_opt.get( 'roi',
        opt.get('test', {}).get( 'roi',
            { 'mode': 'center', 'size': 128, },),)

    result_root, vis_root = resolve_final_test_paths(opt, dataset_name)
    if save_img:
        os.makedirs(vis_root, exist_ok=True)

    # logger.info(f'Final-test metric directory: {result_root}')
    # if save_img:
    #     logger.info(f'Final-test image directory: {vis_root}')
    logger.info(f'Evaluating split: {split_name}')
    logger.info(f'Save images: {save_img}')

    rows = []
    pbar = tqdm(test_loader, total=len(test_loader), dynamic_ncols=True, desc=f'Final test {dataset_name}', unit='img')

    for idx, val_data in enumerate(pbar):
        lq_path = val_data.get('lq_path', [f'{idx:06d}'])
        img_name = safe_img_name(lq_path)
        pbar.set_postfix({'img': img_name})

        model.feed_data(val_data)
        model.test()
        visuals = model.get_current_visuals()

        sr_img = tensor2img([visuals['result']])
        lq_img = tensor2img([visuals['lq']]) if 'lq' in visuals else None
        gt_img = tensor2img([visuals['gt']]) if 'gt' in visuals else None

        # row = {'image': img_name}
        cell_id = extract_cell_id(lq_path)

        row = {'image': img_name, 'cell': cell_id }

        if gt_img is not None:
            metric_data = {'img': sr_img, 'img2': gt_img}
            for name, opt_ in metrics.items():
                row[name] = float(calculate_metric(metric_data, deepcopy(opt_)))

            if roi_enabled:
                sr_roi = crop_roi(sr_img, roi_opt)
                gt_roi = crop_roi(gt_img, roi_opt)
                roi_metric_data = {'img': sr_roi, 'img2': gt_roi}
                for name, opt_ in metrics.items():
                    row[f'roi_{name}'] = float(calculate_metric(roi_metric_data, deepcopy(opt_)))

        rows.append(row)

        if save_img:
            imwrite(sr_img, osp.join(vis_root, f'{img_name}_SR.png'))
            if gt_img is not None:
                imwrite(gt_img, osp.join(vis_root, f'{img_name}_GT.png'))
            if lq_img is not None:
                imwrite(lq_img, osp.join(vis_root, f'{img_name}_LQ.png'))
            if roi_enabled and gt_img is not None:
                imwrite(crop_roi(sr_img, roi_opt), osp.join(vis_root, f'{img_name}_ROI_SR.png'))
                imwrite(crop_roi(gt_img, roi_opt), osp.join(vis_root, f'{img_name}_ROI_GT.png'))

        # Release references without deleting attributes expected by BasicSR models.
        if hasattr(model, 'lq'):
            model.lq = None
        if hasattr(model, 'gt'):
            model.gt = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    full_summary = summarize_rows( rows, metric_names,prefix='')

    roi_summary = (
        summarize_rows( rows, metric_names, prefix='roi_')
        if roi_enabled else {} )

    summary = { **full_summary, **roi_summary }

    cell_summaries = summarize_rows_by_cell(
        rows, metric_names, roi_enabled=roi_enabled, )

    combined_csv = osp.join( result_root, 'evaluation_metrics.csv', )

    write_combined_metrics_csv(
        rows=rows,
        summary=summary,
        cell_summaries=cell_summaries,
        metric_names=metric_names,
        csv_path=combined_csv,
        roi_enabled=roi_enabled,
    )

    logger.info( f'Final test results saved to: {result_root}')
    logger.info( f'Combined metrics CSV: {combined_csv}' )

    # for k, v in summary.items():
    #     logger.info(f'Final test {dataset_name} | {k}: {v:.6f}')
    # lines = [f'Final Test {dataset_name}']
    # for metric_name in metric_names:
    #     full_key = f'{metric_name}_mean'
    #     roi_key = f'roi_{metric_name}_mean'

    #     full_value = summary.get(full_key)
    #     roi_value = summary.get(roi_key)

    #     if full_value is None:
    #         continue

    #     if roi_enabled and roi_value is not None:
    #         lines.append(
    #             f'\t # {metric_name}: {full_value:.4f}'
    #             f'\t ROI: {roi_value:.4f}'
    #         )
    #     else:
    #         lines.append(
    #             f'\t # {metric_name}: {full_value:.4f}'
    #         )

    # logger.info('\n'.join(lines))
    logger.info(
        format_metric_summary(
            title=f'{split_name.capitalize()} {dataset_name}',
            summary=summary,
            metric_names=metric_names,
            roi_enabled=roi_enabled,
            count=len(rows)))


    for cell_id, cell_summary in cell_summaries.items():
        logger.info(
            format_metric_summary(
                title=(f'{split_name.capitalize()} {dataset_name} ' f'[{cell_id}]'),
                summary=cell_summary,
                metric_names=metric_names,
                roi_enabled=roi_enabled,
                count=cell_summary['count']))

    # logger.info(f'Per-cell metrics: {cell_summaries}')

    return summary


def train_pipeline(root_path):
    opt, args = parse_options(root_path, is_train=True)
    opt['root_path'] = root_path

    torch.backends.cudnn.benchmark = True

    resume_state = load_resume_state(opt)
    if resume_state is None:
        make_exp_dirs(opt)
        if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name'] and opt['rank'] == 0:
            mkdir_and_rename(osp.join(opt['root_path'], 'tb_logger', opt['name']))

    copy_opt_file(args.opt, opt['path']['experiments_root'])

    log_file = osp.join(opt['path']['log'], f"train_test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))
    tb_logger = init_tb_loggers(opt)

    train_loader, train_sampler, val_loaders, test_loaders, total_epochs, total_iters = create_train_val_test_dataloader(
        opt, logger)

    print(f'Number of train images: {len(train_loader.dataset)}')
    print(f'Number of val datasets: {len(val_loaders)}')
    print(f'Number of test datasets: {len(test_loaders)}')

    model = build_model(opt)
    if resume_state:
        model.resume_training(resume_state)
        logger.info(f"Resuming training from epoch: {resume_state['epoch']}, iter: {resume_state['iter']}.")
        start_epoch = resume_state['epoch']
        current_iter = resume_state['iter']
    else:
        start_epoch = 0
        current_iter = 0

    msg_logger = MessageLogger(opt, current_iter, tb_logger)

    prefetch_mode = opt['datasets']['train'].get('prefetch_mode')
    if prefetch_mode is None or prefetch_mode == 'cpu':
        prefetcher = CPUPrefetcher(train_loader)
    elif prefetch_mode == 'cuda':
        prefetcher = CUDAPrefetcher(train_loader, opt)
        logger.info(f'Use {prefetch_mode} prefetch dataloader')
        if opt['datasets']['train'].get('pin_memory') is not True:
            raise ValueError('Please set pin_memory=True for CUDAPrefetcher.')
    else:
        raise ValueError(f"Wrong prefetch_mode {prefetch_mode}. Supported ones are: None, 'cuda', 'cpu'.")

    logger.info(f'Start training from epoch: {start_epoch}, iter: {current_iter}')
    data_timer, iter_timer = AvgTimer(), AvgTimer()
    start_time = time.time()
    use_tqdm = opt['logger'].get('use_tqdm', True)

    pbar = None
    if use_tqdm and opt['rank'] == 0:
        pbar = tqdm(total=total_iters, initial=current_iter, dynamic_ncols=True,
                    desc=f"Training {opt['name']}", unit='iter')

    for epoch in range(start_epoch, total_epochs + 1):
        train_sampler.set_epoch(epoch)
        prefetcher.reset()
        train_data = prefetcher.next()

        while train_data is not None:
            data_timer.record()
            current_iter += 1
            if current_iter > total_iters:
                break

            model.update_learning_rate(current_iter, warmup_iter=opt['train'].get('warmup_iter', -1))
            model.feed_data(train_data)
            model.optimize_parameters(current_iter)
            iter_timer.record()

            if current_iter == 1:
                msg_logger.reset_start_time()

            log_vars = model.get_current_log()
            lr = model.get_current_learning_rate()[0]
            if pbar is not None:
                postfix = {'epoch': epoch, 'lr': f'{lr:.2e}'}
                for k, v in log_vars.items():
                    try:
                        postfix[k] = f'{float(v):.4e}'
                    except Exception:
                        postfix[k] = v
                pbar.set_postfix(postfix)
                pbar.update(1)

            if (not use_tqdm) and current_iter % opt['logger']['print_freq'] == 0:
                log_print_vars = {'epoch': epoch, 'iter': current_iter}
                log_print_vars.update({'lrs': model.get_current_learning_rate()})
                log_print_vars.update({'time': iter_timer.get_avg_time(), 'data_time': data_timer.get_avg_time()})
                log_print_vars.update(model.get_current_log())
                msg_logger(log_print_vars)

            if current_iter % opt['logger']['save_checkpoint_freq'] == 0:
                if pbar is not None:
                    pbar.write(f'[Iter {current_iter}] Saving models and training states.')
                else:
                    logger.info('Saving models and training states.')
                model.save(epoch, current_iter)

            if opt.get('val') is not None and current_iter % opt['val']['val_freq'] == 0:
                if pbar is not None:
                    pbar.write(f'[Iter {current_iter}] Running validation...')
                else:
                    logger.info(f'Running validation at iter {current_iter}.')
                if len(val_loaders) > 1:
                    logger.warning('Multiple validation datasets are *only* supported by SRModel.')
                for val_loader in val_loaders:
                    model.validation(val_loader, current_iter, tb_logger, opt['val'])

            data_timer.start()
            iter_timer.start()
            train_data = prefetcher.next()

    if pbar is not None:
        pbar.close()

    consumed_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logger.info(f'End of training. Time consumed: {consumed_time}')
    logger.info('Save the latest model.')
    model.save(epoch=-1, current_iter=-1)

    if opt.get('val') is not None:
        for val_loader in val_loaders:
            model.validation(val_loader, current_iter, tb_logger, opt['val'])

    if opt.get('test', {}).get('final_test', True):
        if len(test_loaders) == 0:
            logger.warning('Final test requested, but no test dataset was found. Add datasets:test or datasets:test_xxx.')
        elif opt.get('rank', 0) != 0:
            logger.info('Skipping final-test file generation on non-zero distributed rank.')
        else:
            logger.info('Start final test evaluation after training.')
            for test_loader in test_loaders:
                final_test_with_roi(model, test_loader, opt, logger, current_iter='latest')

    if tb_logger:
        tb_logger.close()


if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    train_pipeline(root_path)
