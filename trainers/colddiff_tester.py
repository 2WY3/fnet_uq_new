import os
import tqdm
import time
import random
import hashlib
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torchvision.utils import save_image

import sys

sys.path.append('..')
from trainers.basic_trainer import BasicTrainer
from datasets.aapmmyo import AAPMMyoDataset, CTTools
from utilities.metrics import compute_measure
from utilities.quantile_report import QuantileReport, target_file
from utilities.quantile_uq import is_interval_mode, model_config


class ColdDiffTester(BasicTrainer):
    def __init__(self, opt, net, test_window=None, data_range=1, **kwargs):
        super().__init__()
        self.opt = opt
        self.net = net
        self.quantile_mode = is_interval_mode(opt)
        self.cttool = CTTools()
        if test_window is not None:
            assert isinstance(test_window, list)
            print('Test window: ', test_window)
        else:
            test_window = [(3000, 500), (500, 50), (2000, 0)] # [window width, window center]
        self.test_window = test_window
        self.save_fig = self.opt.tester_save_image
        self.data_range = data_range
        self.tables = defaultdict(dict)  # simply record metrics
        self.tables_stat = defaultdict(dict)  # record statistics
        for (width, center) in self.test_window:
            for metric_name in ['psnr', 'ssim', 'rmse']:
                self.tables[f'({width},{center})_' + metric_name] = []
                self.tables[f'({width},{center})_' + metric_name + '_direct'] = []
        self.tables['times'] = []
        if self.quantile_mode:
            self.tables['sample_index'] = []
            self.tables['sample_file'] = []
        if getattr(self.opt, 'use_uncertainty', False):
            self.tables['uncertainty_error_pearson'] = []
            self.tables['uncertainty_error_spearman'] = []

        self.save_dir = os.path.join(self.opt.tester_save_path, self.opt.tester_save_name)
        self.recon_quality = None
        if getattr(opt, 'recon_quality_metrics', False):
            from utilities.recon_quality import ReconQualityReport

            if os.path.isdir(self.save_dir) and os.listdir(self.save_dir):
                raise FileExistsError('Test results already exist: {}. Use a new test directory.'.format(self.save_dir))
            self.recon_quality = ReconQualityReport(self.save_dir, opt.num_views)
        os.makedirs(self.save_dir, exist_ok=True)
        print(f'Save figures to {self.save_dir}? : ', self.save_fig)
        self.saved_slice = 0
        self.seed_torch(seed=3407 if self.quantile_mode else 1)

    def seed_torch(self, seed=1):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def prepare_dataset(self, split= 'test'):
        opt = self.opt
        dataset_name = opt.dataset_name.lower()
        if dataset_name == 'aapm':
            self.test_dataset = AAPMMyoDataset(opt.dataset_path, mode=split, dataset_shape=opt.dataset_shape)
        else:
            raise NotImplementedError(f'Dataset {dataset_name} not implemented, try aapm.')

        self.test_loader = DataLoader(self.test_dataset, batch_size=1,
                                      num_workers=self.opt.num_workers, shuffle=False)

    def save_multiple_images(self, nrows, ncols, images, titles=None, tight=False, cmaps='gray', save_path= None, font_size= 10):
        num_imgs = len(images)
        num_plots = int(nrows * ncols)
        assert num_imgs <= num_plots, f'num_imgs = {num_imgs}, nrows = {nrows}, ncols = {ncols}.'
        cmaps = [cmaps] * num_imgs if not isinstance(cmaps, (list, tuple)) else cmaps
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 2), dpi=300)
        axes = axes.flatten()
        for i in range(num_imgs):
            if isinstance(images[i], torch.Tensor):
                axes[i].imshow(images[i].cpu().squeeze(), cmap=cmaps[i])
            else:
                axes[i].imshow(images[i].squeeze(), cmap=cmaps[i])
            axes[i].axis('off')
            if titles is not None:
                axes[i].set_title(titles[i], fontsize=font_size)

        if num_imgs < num_plots:
            for i in range(num_imgs, num_plots):
                axes[i].axis('off')
        if tight:
            fig.tight_layout()
        fig.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)

    def generate_sparse_and_gt_data(self, mu_ct, num_views):
        if self.opt.dist:
            sparse_mu, gt_mu = self.net.module.generate_sparse_and_full_ct(mu_ct, num_views= num_views)
        else:
            sparse_mu, gt_mu = self.net.generate_sparse_and_full_ct(mu_ct, num_views= num_views)

        return sparse_mu, gt_mu

    @staticmethod
    def normalize_map(value, eps=1e-8):
        value = value.detach()
        value = value - value.amin(dim=(-2, -1), keepdim=True)
        denom = value.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
        return value / denom

    @staticmethod
    def tensor_pearson(x, y, eps=1e-8):
        x = x.float().reshape(-1)
        y = y.float().reshape(-1)
        x = x - x.mean()
        y = y - y.mean()
        denom = torch.sqrt((x * x).mean() * (y * y).mean()).clamp_min(eps)
        return ((x * y).mean() / denom).detach().cpu().item()

    @staticmethod
    def rank_tensor(x):
        x = x.float().reshape(-1)
        order = torch.argsort(x)
        ranks = torch.empty_like(x)
        ranks[order] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
        return ranks

    def uncertainty_error_corr(self, uncertainty, error):
        pearson = self.tensor_pearson(uncertainty, error)
        spearman = self.tensor_pearson(self.rank_tensor(uncertainty), self.rank_tensor(error))
        return pearson, spearman
    
    def iterative_sample(self):
        self.prepare_dataset(self.opt.split)
        self.net = self.load_model(net=self.net, net_checkpath=self.opt.net_checkpath, output=True)

        self.net = self.net.cuda()
        self.net = self.net.eval()
        report = None
        if self.quantile_mode:
            report = QuantileReport(os.path.join(self.save_dir, 'quantile_uq'),
                                    (self.opt.quantile_lower, self.opt.quantile_upper),
                                    self.opt.quantile_preview_limit, self.opt.quantile_display_max)

        net_for_print = self.net.module if hasattr(self.net, 'module') else self.net
        print(
            f"[Test] fnet_mode={getattr(net_for_print, 'fnet_mode', 'plain')}, "
            f"use_fnet={getattr(net_for_print, 'use_fnet', True)}, "
            f"use_lowpass_fnet={getattr(net_for_print, 'use_lowpass_fnet', False)}, "
            f"lowpass_cutoff={getattr(net_for_print, 'lowpass_cutoff', None)}, "
            f"use_uncertainty={getattr(net_for_print, 'use_uncertainty', False)}"
        )
        pbar = tqdm.tqdm(self.test_loader, ncols=60)
        with torch.no_grad():
            for i, data in enumerate(pbar):
                if getattr(self.opt, 'test_max_samples', 0) and i >= self.opt.test_max_samples:
                    break
                # 1. 获取测试切片序列（Dataset 已经帮我们打包好前后两帧了）
                mu_ct_seq = data.to('cuda') # Shape 已经是: [B, 2, C, H, W]
                
                # 2. 维度展平，用于通过退化算子
                B, T_seq, C, H, W = mu_ct_seq.shape
                mu_ct_flat = mu_ct_seq.view(B * T_seq, C, H, W)

                timestep_st = self.net.view_list.index(self.opt.num_views)
                
                # 3. 生成带伪影的图像
                sparse_mu_flat, gt_mu_flat = self.generate_sparse_and_gt_data(mu_ct_flat, num_views=self.opt.num_views)
                
                # 4. 还原回序列维度
                sparse_mu_seq = sparse_mu_flat.view(B, T_seq, C, H, W)
                sparse_mu = sparse_mu_seq[:, 1]
                
                time_stamp = time.time()
                
                # 5. 调用模型进行多步采样
                # 注意：你可能需要根据 sample 方法的具体实现来决定如何传递参数
                # 这里假设 sample 方法能够处理我们修改后的网络输出 (返回序列和光流)
                return_uncertainty = getattr(self.opt, 'use_uncertainty', False)
                if hasattr(self.net, 'module'):
                    sample_output = self.net.module.iterative_sample(
                        sparse_mu_seq,
                        timestep_st,
                        self.opt.budget_ratio,
                        self.opt.refine_budget,
                        return_uncertainty=return_uncertainty,
                        return_details=self.quantile_mode,
                    )
                else:
                    sample_output = self.net.iterative_sample(
                        sparse_mu_seq,
                        timestep_st,
                        self.opt.budget_ratio,
                        self.opt.refine_budget,
                        return_uncertainty=return_uncertainty,
                        return_details=self.quantile_mode,
                    )
                if return_uncertainty:
                    recon_mu_seq, direct_recon_mu_seq, uncertainty_seq, _ = sample_output[:4]
                else:
                    recon_mu_seq, direct_recon_mu_seq = sample_output
                    uncertainty_seq = None
                
                self.tables['times'].append(time.time() - time_stamp)

                # 7. 提取当前帧 (t 帧) 的结果进行评估
                # 序列的索引 1 代表当前帧
                recon_mu = recon_mu_seq[:, 1]
                direct_recon_mu = direct_recon_mu_seq[:, 1]
                gt_mu = gt_mu_flat.view(B, T_seq, C, H, W)[:, 1]
                uncertainty_mu = uncertainty_seq[:, 1] if uncertainty_seq is not None else None

                if report is not None or self.recon_quality is not None:
                    filename = target_file(self.test_dataset, i)
                if self.recon_quality is not None:
                    self.recon_quality.record(i, filename, gt_mu[0, 0].cpu().numpy(),
                                              direct_recon_mu[0, 0].cpu().numpy(),
                                              recon_mu[0, 0].cpu().numpy())
                if report is not None:
                    self.tables['sample_index'].append(i)
                    self.tables['sample_file'].append(filename)
                    diagnostic_rows = {}
                    for stage, detail in sample_output[4].items():
                        diagnostic_rows[stage] = report.record(
                            i, filename, stage, detail, gt_mu, self.opt.num_views)
                    report.record_final_state(i, recon_mu, sample_output[4]['last_step']['prediction'])

                if uncertainty_mu is not None:
                    paired_prediction = (sample_output[4]['last_step']['prediction']
                                         if self.quantile_mode else recon_mu)
                    error_mu = torch.abs(paired_prediction - gt_mu)
                    if self.quantile_mode:
                        row = diagnostic_rows['last_step']
                        pearson = row['all_width_error_pearson']
                        spearman = row['all_width_error_spearman']
                        pearson = np.nan if pearson is None else pearson
                        spearman = np.nan if spearman is None else spearman
                    else:
                        pearson, spearman = self.uncertainty_error_corr(uncertainty_mu, error_mu)
                    self.tables['uncertainty_error_pearson'].append(pearson)
                    self.tables['uncertainty_error_spearman'].append(spearman)

                    if self.save_fig and not self.quantile_mode:
                        self.save_png(
                            self.normalize_map(uncertainty_mu),
                            'uncertainty',
                            window_name='uncertainty',
                        )
                        self.save_png(
                            self.normalize_map(error_mu),
                            'error',
                            window_name='uncertainty',
                        )

                for (width, center) in self.test_window:
                    sparse_hu = self.cttool.window_transform(
                        self.cttool.mu2HU(sparse_mu),
                        width=width,
                        center=center,
                    )
                    recon_hu = self.cttool.window_transform(self.cttool.mu2HU(recon_mu), width=width, center=center)
                    direct_recon_hu = self.cttool.window_transform(self.cttool.mu2HU(direct_recon_mu), width=width, center=center)
                    gt_hu = self.cttool.window_transform(self.cttool.mu2HU(gt_mu), width=width, center=center)
                    rmse, psnr, ssim = compute_measure(recon_hu, gt_hu, self.data_range)
                    rmse_direct, psnr_direct, ssim_direct = compute_measure(direct_recon_hu, gt_hu, self.data_range)
                    self.tables[f'({width},{center})_psnr'].append(psnr)
                    self.tables[f'({width},{center})_ssim'].append(ssim)
                    self.tables[f'({width},{center})_rmse'].append(rmse)
                    self.tables[f'({width},{center})_psnr_direct'].append(psnr_direct)
                    self.tables[f'({width},{center})_ssim_direct'].append(ssim_direct)
                    self.tables[f'({width},{center})_rmse_direct'].append(rmse_direct)

                    if self.save_fig:
                        self.save_png(sparse_hu, 'input', window_name=f'({width},{center})')
                        self.save_png(recon_hu, 'pred', window_name=f'({width},{center})')

                self.saved_slice += 1
        self.save_csv()
        if self.recon_quality is not None:
            summary = self.recon_quality.finish()
            for row in summary:
                print('[Reconstruction quality] {stage}: NMAE={nmae}, NHFEN={nhfen}'.format(**row))
            print('Reconstruction quality tables written in:', self.save_dir)
        if report is not None:
            digest = hashlib.sha256()
            with open(self.opt.net_checkpath, 'rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            report.finish({
                'checkpoint': os.path.abspath(self.opt.net_checkpath),
                'checkpoint_sha256': digest.hexdigest(), 'model_config': model_config(self.opt),
                'dataset_path': os.path.abspath(self.opt.dataset_path), 'seed': 3407,
                'budget_ratio': self.opt.budget_ratio, 'refine_budget': self.opt.refine_budget,
                'time_back_ssim_threshold': self.opt.time_back_ssim_threshold,
                'uq_sampling': False,
                'stage_note': 'Bounds are absolute clean-target quantiles from the indicated network call; '
                              'last_step prediction is saved explicitly, not silently paired with another timestep.',
            })
            print('Raw quantile diagnostics saved to:', report.output_dir)

    def save_png(self, value, name, window_name):
        save_dir = os.path.join(self.save_dir, window_name)
        os.makedirs(save_dir, exist_ok=True)
        saved_slice = str(self.saved_slice).rjust(3, '0')
        if name in ['gt', 'input']:
            fullname = f'{saved_slice}_{name}.png'
        else:
            fullname = f'{saved_slice}_{name}_{self.opt.network}.png'
        save_path = os.path.join(save_dir,fullname)
        save_image(value, save_path, normalize=False)

    def write_stat_table(self,):
        for (width, center) in self.test_window:
            for metric_name in ['psnr', 'ssim', 'rmse', 'psnr_direct', 'ssim_direct', 'rmse_direct']:
                table_tmp = self.tables[f'({width},{center})_' + metric_name]
                self.tables_stat[f'({width},{center})']['avg_' + metric_name] = np.mean(table_tmp)
                self.tables_stat[f'({width},{center})']['std_' + metric_name] = np.std(table_tmp)
                self.tables_stat[f'({width},{center})']['min_' + metric_name] = np.min(table_tmp)
                self.tables_stat[f'({width},{center})']['max_' + metric_name] = np.max(table_tmp)
            table_tmp = self.tables['times']
            metric_name = 'times'
            self.tables_stat[f'({width},{center})']['avg_' + metric_name] = np.mean(table_tmp)
            self.tables_stat[f'({width},{center})']['std_' + metric_name] = np.std(table_tmp)
            self.tables_stat[f'({width},{center})']['min_' + metric_name] = np.min(table_tmp)
            self.tables_stat[f'({width},{center})']['max_' + metric_name] = np.max(table_tmp)
            print(f"Averaged PSNR under window {(width, center)}: {self.tables_stat[f'({width},{center})']['avg_psnr']}")
            print(f"Averaged SSIM under window {(width, center)}: {self.tables_stat[f'({width},{center})']['avg_ssim']}")
            print(f"Averaged RMSE under window {(width, center)}: {self.tables_stat[f'({width},{center})']['avg_rmse']}")

        for metric_name in ['uncertainty_error_pearson', 'uncertainty_error_spearman']:
            if metric_name in self.tables and len(self.tables[metric_name]) > 0:
                table_tmp = self.tables[metric_name]
                self.tables_stat['uncertainty']['avg_' + metric_name] = np.mean(table_tmp)
                self.tables_stat['uncertainty']['std_' + metric_name] = np.std(table_tmp)
                self.tables_stat['uncertainty']['min_' + metric_name] = np.min(table_tmp)
                self.tables_stat['uncertainty']['max_' + metric_name] = np.max(table_tmp)
                print(f"Averaged {metric_name}: {self.tables_stat['uncertainty']['avg_' + metric_name]}")

    def save_csv(self,):
        self.write_stat_table()
        df = pd.DataFrame(self.tables)
        csv_path = os.path.join(self.save_dir, self.opt.network + str(self.opt.num_views) +'_all.csv')
        df.to_csv(csv_path)
        print('Table written in: ', csv_path)
        if self.quantile_mode:
            unique = df.drop_duplicates('sample_file', keep='first')
            stem = self.opt.network + str(self.opt.num_views)
            unique.to_csv(os.path.join(self.save_dir, stem + '_unique_all.csv'), index=False)
            unique_stats = []
            for width, center in self.test_window:
                window = '({},{})'.format(width, center)
                row = {'window': window, 'unique_targets': len(unique)}
                for metric in ['psnr', 'ssim', 'rmse', 'psnr_direct', 'ssim_direct', 'rmse_direct']:
                    values = unique[window + '_' + metric]
                    row['avg_' + metric] = float(values.mean())
                    row['std_' + metric] = float(np.std(values))
                unique_stats.append(row)
            pd.DataFrame(unique_stats).to_csv(os.path.join(self.save_dir, stem + '_unique_stat.csv'), index=False)

        df_stat = pd.DataFrame(self.tables_stat)
        csv_stat_path = os.path.join(self.save_dir, self.opt.network + str(self.opt.num_views) +'_stat.csv')
        df_stat.to_csv(csv_stat_path)
        print('Table (stat) written in: ', csv_stat_path)
        print(df_stat)
