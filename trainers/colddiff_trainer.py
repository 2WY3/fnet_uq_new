import os
try:
    import wandb
except ImportError:
    wandb = None
import tqdm
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from networks.colddiff import backward_warp
import torch.nn.functional as F
import sys
from utilities.frequency_utils import low_pass_filter, bandpass_frequency_loss
from utilities.quantile_uq import is_interval_mode, quantile_loss
from utilities.fullq_uq import continuous_pinball_loss
from utilities.quantile_report import QuantileReport, fixed_pair_indices, target_file

sys.path.append('..')
from trainers.basic_trainer import BasicTrainer
from datasets.aapmmyo import AAPMMyoDataset

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

class ColdDiffTrainer(BasicTrainer):
    def __init__(self, opt=None, net=None, loss_type='l2'):
        super().__init__()
        self.opt = opt
        self.net = net

        dataset_name = opt.dataset_name.lower()
        if dataset_name == 'aapm':
            self.train_dataset = AAPMMyoDataset(opt.dataset_path, mode='train', dataset_shape=opt.dataset_shape)
            self.val_dataset = AAPMMyoDataset(opt.dataset_path, mode='val', dataset_shape=opt.dataset_shape)
        else:
            raise NotImplementedError(f'Dataset {dataset_name} not implemented, try aapm.')
        self.checkpoint_path = os.path.join(opt.checkpoint_root, opt.checkpoint_dir)

        if opt.use_wandb:
            if wandb is None:
                raise ImportError('wandb is optional; install it only when using --use_wandb')
            if opt.local_rank == 0:  # only on main process
                self.wandb_init(self.opt)

        self.best_val_loss = np.inf

        self.update_ema_iter = opt.update_ema_iter
        self.start_ema_iter = opt.start_ema_iter
        self.ema_net = copy.deepcopy(net)
        # set grad false
        for param in self.ema_net.parameters():
            param.requires_grad = False
        self.ema = EMA(opt.ema_decay)

        self.criterion = self.get_pixel_criterion(loss_type)
        self.itlog_intv = opt.log_interval
        self.warp_weight = getattr(opt, "warp_weight", 1.0)
        self.use_fnet = getattr(net, "use_fnet", getattr(opt, "fnet_mode", "plain") != "off")

        self.use_lowpass_warp_loss = getattr(opt, "use_lowpass_warp_loss", False)
        self.lowpass_cutoff = getattr(opt, "lowpass_cutoff", 0.25)

        self.freq_loss_weight = getattr(opt, "freq_loss_weight", 0.0)
        self.freq_artifact_weight = getattr(opt, "freq_artifact_weight", 0.0)
        self.freq_band_center = getattr(opt, "freq_band_center", 0.10)
        self.freq_band_width = getattr(opt, "freq_band_width", 0.80)
        self.use_uncertainty = getattr(opt, "use_uncertainty", False)
        self.uncertainty_loss_weight = getattr(opt, "uncertainty_loss_weight", 0.05)
        self.uncertainty_reg_weight = getattr(opt, "uncertainty_reg_weight", 0.01)
        self.uncertainty_hf_cutoff = getattr(opt, "uncertainty_hf_cutoff", 0.25)
        self.quantile_mode = is_interval_mode(opt)
        self.fullq_mode = getattr(opt, 'uncertainty_method', 'legacy') == 'qutcc_fullq'
        self.quantile_levels = (getattr(opt, 'quantile_lower', 0.1), getattr(opt, 'quantile_upper', 0.9))
        self.quantile_hf_weight = getattr(opt, 'quantile_hf_weight', 0.05) if self.quantile_mode else 0.0
        if self.quantile_mode:
            self.uncertainty_loss_weight = getattr(opt, 'quantile_loss_weight', 0.05)
        if min(self.uncertainty_loss_weight, self.quantile_hf_weight) < 0:
            raise ValueError('UQ loss weights must be nonnegative')

    @staticmethod
    def wandb_init(opt, key=None):
        if key is None:
            print('WANDB key not provided, attempting anonymous login...')
        else:
            wandb.login(key=key)
        wandb_root = opt.wandb_root
        wandb_dir = opt.wandb_dir
        wandb_path = os.path.join(wandb_root, wandb_dir)
        if not os.path.exists(wandb_path):
            os.makedirs(wandb_path)
        # wandb.init(project=opt.wandb_project, name=str(wandb_dir), dir=wandb_path, resume='allow', reinit=True,)
        wandb.init(project=opt.wandb_project, entity=opt.wandb_entity, name=opt.run_name, config=opt)

    def save_opt(self, optimizer=None, scheduler= None, opt_name=''):
        checkpoint_path = os.path.join(self.opt.checkpoint_root, self.opt.checkpoint_dir)
        optimizer_param = optimizer.state_dict() if optimizer is not None else self.optimizer.state_dict()
        scheduler_param = scheduler.state_dict()
        if scheduler is not None:
            opt_check = {
                'optimizer': optimizer_param,
                'scheduler': scheduler_param,
                'epoch': self.epoch,
            }
        else:
            opt_check = {
                'optimizer': optimizer_param,
                'epoch' : self.epoch,
            }
        self.save_checkpoint(opt_check, checkpoint_path, self.opt.checkpoint_dir +'-opt-' + opt_name, 'latest')

    def reset_parameters(self):
        if self.opt.dist:
            self.ema_net.load_state_dict(self.net.module.state_dict())
        else:
            self.ema_net.load_state_dict(self.net.state_dict())


    def step_ema(self, n_iter):
        if n_iter < self.start_ema_iter:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_net, self.net)

    def generate_sparse_and_gt_data(self, mu_ct, num_views):
        if self.opt.dist:
            sparse_mu, gt_mu = self.net.module.generate_sparse_and_full_ct(mu_ct, num_views= num_views)
        else:
            sparse_mu, gt_mu = self.net.generate_sparse_and_full_ct(mu_ct, num_views= num_views)

        return sparse_mu, gt_mu

    @staticmethod
    def unpack_network_output(network_output, return_quantiles=False):
        quantiles = network_output[3] if len(network_output) == 4 else None
        if len(network_output) >= 3:
            recon_mu_seq, flow, uncertainty_seq = network_output[:3]
        else:
            recon_mu_seq, flow = network_output
            uncertainty_seq = None
        result = recon_mu_seq, flow, uncertainty_seq
        return result + (quantiles,) if return_quantiles else result

    
    def compute_warp_loss(self, gt_prev, gt_curr, flow):
        """
        low-pass warp loss:
        让 FNet 主要学习低频结构对齐，而不是学习条纹伪影对齐。
        """
        if not self.use_fnet or flow is None or self.warp_weight <= 0:
            return gt_curr.new_tensor(0.0)

        if self.use_lowpass_warp_loss:
            gt_prev_warp = low_pass_filter(gt_prev, cutoff=self.lowpass_cutoff)
            gt_curr_warp = low_pass_filter(gt_curr, cutoff=self.lowpass_cutoff)
        else:
            gt_prev_warp = gt_prev
            gt_curr_warp = gt_curr
    
        warped_gt_prev = backward_warp(gt_prev_warp, flow)
        return F.mse_loss(warped_gt_prev, gt_curr_warp)
        
        
    def compute_frequency_loss(self, recon_mu_seq, gt_mu_seq, sparse_mu_seq):
        """
        recon_mu_seq:  [B, T, C, H, W]
        gt_mu_seq:     [B, T, C, H, W]
        sparse_mu_seq: [B, T, C, H, W]
    
        第一项：重建图像 Fourier magnitude 约束。
        第二项：可选，伪影 Fourier magnitude 约束。
               pred_artifact = sparse - recon
               gt_artifact   = sparse - gt
        """
        b, t_seq, c, h, w = recon_mu_seq.shape
    
        recon_flat = recon_mu_seq.reshape(b * t_seq, c, h, w)
        gt_flat = gt_mu_seq.reshape(b * t_seq, c, h, w)
        sparse_flat = sparse_mu_seq.reshape(b * t_seq, c, h, w)
    
        loss_img_freq = bandpass_frequency_loss(
            recon_flat,
            gt_flat,
            center=self.freq_band_center,
            width=self.freq_band_width,
        )
    
        if self.freq_artifact_weight > 0:
            pred_artifact = sparse_flat - recon_flat
            gt_artifact = sparse_flat - gt_flat
    
            loss_artifact_freq = bandpass_frequency_loss(
                pred_artifact,
                gt_artifact,
                center=self.freq_band_center,
                width=self.freq_band_width,
            )
        else:
            loss_artifact_freq = recon_flat.new_tensor(0.0)
    
        return loss_img_freq + self.freq_artifact_weight * loss_artifact_freq

    def compute_uncertainty_loss(self, recon_mu_seq, gt_mu_seq, uncertainty_seq, quantiles=None):
        if not self.use_uncertainty or uncertainty_seq is None:
            return recon_mu_seq.new_tensor(0.0)

        if self.quantile_mode:
            if quantiles is None:
                raise ValueError('Quantile mode requires raw lower and upper predictions')
            if getattr(self, 'fullq_mode', False):
                return continuous_pinball_loss(quantiles['prediction'], gt_mu_seq, quantiles['levels'])
            return quantile_loss(quantiles[0], quantiles[1], gt_mu_seq, self.quantile_levels)

        b, t_seq, c, h, w = recon_mu_seq.shape
        recon_flat = recon_mu_seq.reshape(b * t_seq, c, h, w)
        gt_flat = gt_mu_seq.reshape(b * t_seq, c, h, w)
        uncertainty_flat = uncertainty_seq.reshape(b * t_seq, c, h, w)

        recon_hf = recon_flat - low_pass_filter(recon_flat, cutoff=self.uncertainty_hf_cutoff)
        gt_hf = gt_flat - low_pass_filter(gt_flat, cutoff=self.uncertainty_hf_cutoff)
        hf_error = torch.abs(recon_hf - gt_hf)
        weighted_error = torch.exp(-uncertainty_flat) * hf_error
        return (weighted_error + self.uncertainty_reg_weight * uncertainty_flat).mean()

    def compute_plain_hf_loss(self, prediction, target):
        if not self.quantile_hf_weight:
            return prediction.new_tensor(0.0)
        shape = (-1,) + tuple(prediction.shape[-3:])
        prediction, target = prediction.reshape(shape), target.reshape(shape)
        error = (prediction - low_pass_filter(prediction, self.uncertainty_hf_cutoff)
                 - target + low_pass_filter(target, self.uncertainty_hf_cutoff))
        return error.abs().mean()

    def train(self, ):
        self.iter_log_flag = False
        losses, rmses, psnrs, ssims = [], [], [], []

        self.net.train()
        self.ema_net.train()
        pbar = tqdm.tqdm(self.train_loader, ncols=60) if self.opt.use_tqdm else self.train_loader
        for i, data in enumerate(pbar):
            if getattr(self.opt, 'train_max_batches', 0) and i >= self.opt.train_max_batches:
                break
            # 1. 维度展平 [B, Sequence, C, H, W] -> [B*Seq, C, H, W]
            mu_ct_seq = data.to('cuda')
            B, T_seq, C, H, W = mu_ct_seq.shape
            mu_ct_flat = mu_ct_seq.view(B * T_seq, C, H, W)

            if self.opt.dist:
                t_single = torch.randint(0, self.net.module.num_timesteps, (1,), device=mu_ct_seq.device).long()
                num_views = self.net.module.view_list[t_single.item()]
            else:
                t_single = torch.randint(0, self.net.num_timesteps, (1, ), device=mu_ct_seq.device).long()
                num_views = self.net.view_list[t_single.item()]
                
            t = t_single.repeat((B, ))

            # 2. 生成伪影图像，然后恢复序列维度
            sparse_mu_flat, gt_mu_flat = self.generate_sparse_and_gt_data(mu_ct_flat, num_views=num_views)
            sparse_mu_seq = sparse_mu_flat.view(B, T_seq, C, H, W)
            gt_mu_seq = gt_mu_flat.view(B, T_seq, C, H, W)

            # 3. 网络前向传播
            recon_mu_seq, flow, uncertainty_seq, quantiles = self.unpack_network_output(
                self.net(sparse_mu_seq, t), return_quantiles=True)

            # 4. 计算联合损失 (UNet重建损失 + FNet光流扭曲损失)
            gt_prev = gt_mu_seq[:, 0]
            gt_curr = gt_mu_seq[:, 1]
            loss_diff = (
    self.criterion(recon_mu_seq[:, 0], gt_prev)
    + self.criterion(recon_mu_seq[:, 1], gt_curr)
)

            loss_warp = self.compute_warp_loss(gt_prev, gt_curr, flow)
            
            if self.freq_loss_weight > 0:
                loss_freq = self.compute_frequency_loss(
                    recon_mu_seq=recon_mu_seq,
                    gt_mu_seq=gt_mu_seq,
                    sparse_mu_seq=sparse_mu_seq,
                )
            else:
                loss_freq = loss_diff.new_tensor(0.0)

            loss_uncertainty = self.compute_uncertainty_loss(
                recon_mu_seq=recon_mu_seq,
                gt_mu_seq=gt_mu_seq,
                uncertainty_seq=uncertainty_seq,
                quantiles=quantiles,
            )
            
            loss = (
                loss_diff
                + self.warp_weight * loss_warp
                + self.freq_loss_weight * loss_freq
                + self.uncertainty_loss_weight * loss_uncertainty
                + self.quantile_hf_weight * self.compute_plain_hf_loss(recon_mu_seq, gt_mu_seq)
            )

            # 5. 联合反向传播（原有的 optimizer 包含了 FNet 和 UNet 所有的 parameters）
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()

            # 6. 计算准确率 (重新展平)
            losses.append(loss.item())
            recon_mu_flat = recon_mu_seq.view(B * T_seq, C, H, W)
            rmse, psnr, ssim = self.get_metrics_by_window(recon_mu_flat, gt_mu_flat)
            rmses.append(rmse)
            psnrs.append(psnr)
            ssims.append(ssim)

            if self.opt.local_rank == 0 and self.iter != 0 and self.iter % self.itlog_intv == 0:
                log_info = {
                    'loss': np.mean(losses[-self.itlog_intv:]), 'rmse': np.mean(rmses[-self.itlog_intv:]),
                    'ssim': np.mean(ssims[-self.itlog_intv:]), 'psnr': np.mean(psnrs[-self.itlog_intv:]), }
                if self.opt.use_wandb:
                    self.wandb_logger('train/iter', **log_info)
            self.iter += 1

            if self.iter % self.update_ema_iter == 0:
                self.step_ema(self.iter)

            # 7. EMA 第二阶段更新 (EPCT 策略)
            if self.iter > self.start_ema_iter:
                recon_mu_seq, _, _ = self.unpack_network_output(self.ema_net(sparse_mu_seq, t))
                recon_mu_seq = recon_mu_seq.detach()
                recon_mu_flat = recon_mu_seq.view(B * T_seq, C, H, W)
                
                if t_single.item() > 0:
                    t_nxt = torch.randint(0, t_single.item(), (1,), device=mu_ct_seq.device).long()
                    t_new = t_nxt.repeat((B,))
                    if self.opt.dist:
                        num_views_nxt = self.net.module.view_list[t_nxt.item()]
                    else:
                        num_views_nxt = self.net.view_list[t_nxt.item()]
                        
                    current_sparse_mu_hat_flat, _ = self.generate_sparse_and_gt_data(recon_mu_flat, num_views=num_views)
                    nxt_sparse_mu_hat_flat, _ = self.generate_sparse_and_gt_data(recon_mu_flat, num_views=num_views_nxt)

                    nxt_sparse_mu_flat = sparse_mu_flat - current_sparse_mu_hat_flat + nxt_sparse_mu_hat_flat
                    nxt_sparse_mu_seq = nxt_sparse_mu_flat.view(B, T_seq, C, H, W)
                    
                    nxt_recon_mu_seq, nxt_flow, nxt_uncertainty_seq, nxt_quantiles = self.unpack_network_output(
                        self.net(nxt_sparse_mu_seq, t_new), return_quantiles=True
                    )
                else:
                    nxt_recon_mu_seq, nxt_flow, nxt_uncertainty_seq, nxt_quantiles = self.unpack_network_output(
                        self.net(recon_mu_seq, t), return_quantiles=True
                    )

                # EMA 分支的联合损失
                loss_diff_nxt = (
    self.criterion(nxt_recon_mu_seq[:, 0], gt_prev)
    + self.criterion(nxt_recon_mu_seq[:, 1], gt_curr)
)

                loss_warp_nxt = self.compute_warp_loss(gt_prev, gt_curr, nxt_flow)
                
                if self.freq_loss_weight > 0:
                    if t_single.item() > 0:
                        freq_input_seq = nxt_sparse_mu_seq
                    else:
                        freq_input_seq = recon_mu_seq.detach()
                
                    loss_freq_nxt = self.compute_frequency_loss(
                        recon_mu_seq=nxt_recon_mu_seq,
                        gt_mu_seq=gt_mu_seq,
                        sparse_mu_seq=freq_input_seq,
                    )
                else:
                    loss_freq_nxt = loss_diff_nxt.new_tensor(0.0)

                loss_uncertainty_nxt = self.compute_uncertainty_loss(
                    recon_mu_seq=nxt_recon_mu_seq,
                    gt_mu_seq=gt_mu_seq,
                    uncertainty_seq=nxt_uncertainty_seq,
                    quantiles=nxt_quantiles,
                )
                
                loss = (
                    loss_diff_nxt
                    + self.warp_weight * loss_warp_nxt
                    + self.freq_loss_weight * loss_freq_nxt
                    + self.uncertainty_loss_weight * loss_uncertainty_nxt
                    + self.quantile_hf_weight * self.compute_plain_hf_loss(nxt_recon_mu_seq, gt_mu_seq)
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optimizer.step()

                losses.append(loss.item())
                nxt_recon_mu_flat = nxt_recon_mu_seq.view(B * T_seq, C, H, W)
                rmse, psnr, ssim = self.get_metrics_by_window(nxt_recon_mu_flat, gt_mu_flat)
                rmses.append(rmse)
                psnrs.append(psnr)
                ssims.append(ssim)

                if self.opt.local_rank == 0 and self.iter != 0 and self.iter % self.itlog_intv == 0:
                    log_info = {
                        'loss': np.mean(losses[-self.itlog_intv:]), 'rmse': np.mean(rmses[-self.itlog_intv:]),
                        'ssim': np.mean(ssims[-self.itlog_intv:]), 'psnr': np.mean(psnrs[-self.itlog_intv:]), }
                    if self.opt.use_wandb:
                        self.wandb_logger('train/iter', **log_info)
                self.iter += 1

                if self.iter % self.update_ema_iter == 0:
                    self.step_ema(self.iter)

        # epoch info
        if self.opt.local_rank == 0:
            print('Logging epoch information...')
            epoch_log = {
                'loss': np.mean(losses),
                'rmse': np.mean(rmses),
                'ssim': np.mean(ssims),
                'psnr': np.mean(psnrs),}
            current_lr = self.optimizer.state_dict()['param_groups'][0]['lr']

            print(f'Epoch {self.epoch} learning rate: {current_lr}')
            print(f'Epoch {self.epoch} train loss: {epoch_log["loss"]}')
            print(f'Epoch {self.epoch} train rmse: {epoch_log["rmse"]}')
            print(f'Epoch {self.epoch} train ssim: {epoch_log["ssim"]}')
            print(f'Epoch {self.epoch} train psnr: {epoch_log["psnr"]}')

            if self.opt.use_wandb:
                self.wandb_logger('train/epoch', step_name='epoch', step=self.epoch, **epoch_log)
                self.wandb_logger('settings', step_name='epoch', step=self.epoch,
                                  **{'current_lr': current_lr, 'batch_size': self.opt.batch_size})

    def val(self, ):
        self.net.eval()
        self.ema_net.eval()
        losses = []
        rmses, psnrs, ssims = [], [], []
        rmses_direct, psnrs_direct, ssims_direct = [], [], []
        ema_rmses, ema_psnrs, ema_ssims = [], [], []
        ema_rmses_direct, ema_psnrs_direct, ema_ssims_direct = [], [], []

        pbar = tqdm.tqdm(self.val_loader, ncols=60) if self.opt.use_tqdm else self.val_loader
        with torch.no_grad():
            for i, data in enumerate(pbar):
                if getattr(self.opt, 'val_max_batches', 0) and i >= self.opt.val_max_batches:
                    break
                mu_ct_seq = data.to('cuda')
                B, T_seq, C, H, W = mu_ct_seq.shape
                mu_ct_flat = mu_ct_seq.view(B * T_seq, C, H, W)

                if self.opt.dist:
                    num_views = self.net.module.view_list[-1]
                    timestep_st = self.net.module.num_timesteps - 1
                else:
                    num_views = self.net.view_list[-1]
                    timestep_st = self.net.num_timesteps - 1
                    
                # 退化算子处理展平后的数据
                sparse_mu_flat, gt_mu_flat = self.generate_sparse_and_gt_data(mu_ct_flat, num_views=num_views)
                # 恢复序列维度
                sparse_mu_seq = sparse_mu_flat.view(B, T_seq, C, H, W)
                gt_mu_seq = gt_mu_flat.view(B, T_seq, C, H, W)
                
                if self.opt.dist:
                    recon_mu_seq, direct_recon_mu_seq = self.net.module.sample(sparse_mu_seq, timestep_st)
                else:
                    recon_mu_seq, direct_recon_mu_seq = self.net.sample(sparse_mu_seq, timestep_st)
                recon_mu_ema_seq, direct_recon_mu_ema_seq = self.ema_net.sample(sparse_mu_seq, timestep_st)

                # 提取当前帧 (index=1) 用于计算评价指标
                recon_mu = recon_mu_seq[:, 1]
                direct_recon_mu = direct_recon_mu_seq[:, 1]
                recon_mu_ema = recon_mu_ema_seq[:, 1]
                direct_recon_mu_ema = direct_recon_mu_ema_seq[:, 1]
                gt_mu = gt_mu_seq[:, 1]

                loss = self.criterion(recon_mu, gt_mu)
                losses.append(loss.item())

                rmse, psnr, ssim = self.get_metrics_by_window(recon_mu, gt_mu)
                rmses.append(rmse)
                psnrs.append(psnr)
                ssims.append(ssim)

                rmse_direct, psnr_direct, ssim_direct = self.get_metrics_by_window(direct_recon_mu, gt_mu)
                rmses_direct.append(rmse_direct)
                psnrs_direct.append(psnr_direct)
                ssims_direct.append(ssim_direct)

                ema_rmse, ema_psnr, ema_ssim = self.get_metrics_by_window(recon_mu_ema, gt_mu)
                ema_rmses.append(ema_rmse)
                ema_psnrs.append(ema_psnr)
                ema_ssims.append(ema_ssim)

                ema_rmse_direct, ema_psnr_direct, ema_ssim_direct = self.get_metrics_by_window(direct_recon_mu_ema, gt_mu)
                ema_rmses_direct.append(ema_rmse_direct)
                ema_psnrs_direct.append(ema_psnr_direct)
                ema_ssims_direct.append(ema_ssim_direct)

        save_condition = False

        if np.mean(losses) < self.best_val_loss:
            self.best_val_loss = np.mean(losses)
            save_condition = True

        if self.opt.local_rank == 0:
            print('Logging validation information...')
            epoch_log = {
                'loss': np.mean(losses),
                'rmse': np.mean(rmses), 'rmse_direct': np.mean(rmses_direct), 'ema_rmse': np.mean(ema_rmses), 'ema_rmse_direct': np.mean(ema_rmses_direct),
                'ssim': np.mean(ssims), 'ssim_direct': np.mean(ssims_direct), 'ema_ssim': np.mean(ema_ssims), 'ema_ssim_direct': np.mean(ema_ssims_direct),
                'psnr': np.mean(psnrs), 'psnr_direct': np.mean(psnrs_direct), 'ema_psnr': np.mean(ema_psnrs), 'ema_psnr_direct': np.mean(ema_psnrs_direct), }

            print(f'Epoch {self.epoch} val loss: {epoch_log["loss"]}')
            print(f'Epoch {self.epoch} val rmse, multi-step: {epoch_log["rmse"]}, direct: {epoch_log["rmse_direct"]}')
            print(f'Epoch {self.epoch} val ssim, multi-step: {epoch_log["ssim"]}, direct: {epoch_log["ssim_direct"]}')
            print(f'Epoch {self.epoch} val psnr, multi-step: {epoch_log["psnr"]}, direct: {epoch_log["psnr_direct"]}')
            print(f'Epoch {self.epoch} val ema rmse, multi-step: {epoch_log["ema_rmse"]}, direct: {epoch_log["ema_rmse_direct"]}')
            print(f'Epoch {self.epoch} val ema ssim, multi-step: {epoch_log["ema_ssim"]}, direct: {epoch_log["ema_ssim_direct"]}')
            print(f'Epoch {self.epoch} val ema psnr, multi-step: {epoch_log["ema_psnr"]}, direct: {epoch_log["ema_psnr_direct"]}')


            if self.opt.use_wandb:
                self.wandb_logger('val/epoch', step_name='epoch', step=self.epoch, **epoch_log)

        return save_condition

    def monitor_quantiles(self):
        model = self.net.module if hasattr(self.net, 'module') else self.net
        states = {module: module.training for module in model.modules()}
        device = next(model.parameters()).device
        view = self.opt.quantile_monitor_view
        step_index = model.view_list.index(view)
        path = os.path.join(self.checkpoint_path, 'quantile_monitor', 'epoch_{:03d}'.format(self.epoch + 1))
        report = QuantileReport(path, self.quantile_levels, self.opt.quantile_preview_limit,
                                self.opt.quantile_display_max)
        try:
            model.eval()
            with torch.no_grad():
                indices = fixed_pair_indices(len(self.val_dataset), self.opt.quantile_monitor_samples)
                for index in indices:
                    sequence = self.val_dataset[index].unsqueeze(0).to(device)
                    _, length, channels, height, width = sequence.shape
                    sparse, reference = model.generate_sparse_and_full_ct(
                        sequence.reshape(length, channels, height, width), view)
                    sparse = sparse.reshape(1, length, channels, height, width)
                    step = torch.full((1,), step_index, dtype=torch.long, device=device)
                    detail = model.predict_pair(sparse[:, 0], sparse[:, 1], step, return_details=True)[5]['current']
                    detail.update(timestep=step_index, views=view)
                    report.record(index, target_file(self.val_dataset, index), 'single_step',
                                  detail, reference[1:2], view)
            summary = report.finish({'epoch': self.epoch + 1, 'split': 'validation', 'views': view,
                                     'uncertainty_method': self.opt.uncertainty_method})
            stats = summary['stages']['single_step']
            print('[Quantile monitor] epoch {}: body coverage={}, mean width(mu)={}; {}'.format(
                self.epoch + 1, stats.get('body_picp'), stats.get('body_mean_width_mu'), path))
            if getattr(self, 'fullq_mode', False):
                print('[Full-q monitor] mean pinball={}, interval score={}, raw crossing={}, same-step PSNR={}'.format(
                    stats.get('body_mean_pinball_mu'), stats.get('body_interval_score_mu'),
                    stats.get('body_raw_crossing_fraction'), stats.get('all_prediction_window_psnr')))
            return summary
        finally:
            for module, state in states.items():
                module.training = state

    def fit(self, ):
        opt = self.opt
        if opt.dist:
            opt.local_rank = int(os.environ["LOCAL_RANK"])
            self.net = nn.SyncBatchNorm.convert_sync_batchnorm(self.net)
            self.ema_net = nn.SyncBatchNorm.convert_sync_batchnorm(self.ema_net)
            dist.init_process_group(backend='nccl')

        torch.cuda.set_device(opt.local_rank)
        device = torch.device('cuda', opt.local_rank)

        print(f'''Summary:
            Sparse Angles:         {opt.num_views}
            Number of Epochs:      {opt.epochs}
            Batch Size:            {opt.batch_size}
            Initial Learning rate: {opt.lr}
            Training Size:         {len(self.train_dataset)}
            Validation Size:       {len(self.val_dataset)}
            Checkpoints Saved:     {opt.checkpoint_dir}
            Checkpoints Loaded:    {opt.net_checkpath}
            Device:                {device}
        ''')

        # resume model
        if self.opt.resume:
            resume_flag = False
            if self.opt.net_checkpath:
                self.net = self.load_model(net=self.net, net_checkpath=self.opt.net_checkpath, output=True)
                resume_flag = True
            assert resume_flag
        else:  # try init param
            try:
                self.weights_init(self.net)
            except Exception as err:
                print(f'init failed: {err}')
            if self.quantile_mode:
                self.net.denoise_fn.reset_quantile_heads()

        self.net = self.net.to(device)
        self.ema_net = self.ema_net.to(device)

        if opt.dist:
            self.net = torch.nn.parallel.DistributedDataParallel(self.net, device_ids=[opt.local_rank],
                                                                 output_device=opt.local_rank,
                                                                 find_unused_parameters=True)
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_dataset)
            val_sampler = torch.utils.data.distributed.DistributedSampler(self.val_dataset)
        else:
            train_sampler = None
            val_sampler = None

        self.reset_parameters()
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=opt.batch_size,
            num_workers=opt.num_workers,
            sampler=train_sampler,
            pin_memory=True,
            shuffle= (train_sampler is None),
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=1,
            num_workers=opt.num_workers,
            sampler=val_sampler,
        )

        # init and resume optimizer
        self.optimizer = self.get_optimizer(self.net)
        # Not use scheduler at current stage
        self.scheduler = self.get_scheduler(self.optimizer)

        if self.opt.resume_opt:
            self.resume_opt()
            print(f'resumed optimizers at epoch {self.epoch}.')

        # start training
        start_epoch = self.epoch
        self.iter = getattr(self, 'resume_iter', 0)
        for self.epoch in range(start_epoch, opt.epochs):
            print(f'start training epoch: {self.epoch}')
            if self.opt.dist:
                self.train_loader.sampler.set_epoch(self.epoch)
            self.train()
            if self.scheduler is not None:
                self.scheduler.step()
            save_condition = ((self.epoch + 1) % self.opt.save_epochs == 0) or ((self.epoch + 1) == self.opt.epochs)

            if self.opt.local_rank == 0 and self.epoch >= 0 and save_condition:
                self.save_model(net=self.net, net_name='colddiff', ddp_model= self.opt.dist)
                self.save_model(net=self.ema_net, net_name='colddiff_ema')
                if self.epoch >= 5:  # temporarily save less
                    self.save_opt(optimizer=self.optimizer, scheduler= self.scheduler, opt_name='colddiff')
            if self.epoch % self.opt.val_interval == 0 or (self.epoch + 1) == self.opt.epochs:
                val_save_conditon = self.val()
                if val_save_conditon:
                    self.save_model(net=self.net, net_name='colddiff', best_val_model= True, ddp_model= self.opt.dist)
                    self.save_model(net=self.ema_net, net_name='colddiff_ema')
            every = getattr(opt, 'quantile_monitor_every', 0)
            if self.quantile_mode and every > 0 and ((self.epoch + 1) == 1 or (self.epoch + 1) % every == 0):
                if opt.dist:
                    dist.barrier()
                if opt.local_rank == 0:
                    self.monitor_quantiles()
                if opt.dist:
                    dist.barrier()
            if hasattr(self, 'save_training_state') and opt.local_rank == 0:
                self.save_training_state()
