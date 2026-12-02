import sys
sys.path.append('..')

from wrappers.basic_wrapper import DiffusionSparseWrapper
from networks.diffunet import UnetResNetBlock
from utilities.metrics import compute_SSIM
from datasets.aapmmyo import CTTools
from utilities.frequency_utils import low_pass_filter
from utilities.quantile_uq import is_interval_mode, validate_levels, width_to_control
from utilities.fullq_uq import validate_epsilon

import torch
import torch.nn as nn
import torch.nn.functional as F


class FNet(nn.Module):
    """Optical flow estimation network."""
    def __init__(self, in_nc):
        super(FNet, self).__init__()
        self.encoder1 = nn.Sequential(
            nn.Conv2d(2 * in_nc, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.encoder2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.encoder3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.decoder1 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder2 = nn.Sequential(
            nn.Conv2d(256, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder3 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow = nn.Sequential(
            nn.Conv2d(64, 32, 3, 1, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, 3, 1, 1, bias=True),
        )

    def forward(self, x1, x2):
        out = self.encoder1(torch.cat([x1, x2], dim=1))
        out = self.encoder2(out)
        out = self.encoder3(out)
        out = F.interpolate(self.decoder1(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = F.interpolate(self.decoder2(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = F.interpolate(self.decoder3(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = torch.tanh(self.flow(out)) * 24
        return out


def backward_warp(x, flow, mode='bilinear', padding_mode='border'):
    n, c, h, w = x.size()
    iu = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(n, -1, h, -1)
    iv = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(n, -1, -1, w)
    grid = torch.cat([iu, iv], 1).to(flow.device)
    flow = torch.cat([
        flow[:, 0:1, ...] / ((w - 1.0) / 2.0),
        flow[:, 1:2, ...] / ((h - 1.0) / 2.0),
    ], dim=1)
    grid = (grid + flow).permute(0, 2, 3, 1)
    if int(''.join(torch.__version__.split('.')[:2])) >= 14:
        output = F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
    else:
        output = F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode)
    return output


def insert_interpolated_elements(view_list, k):
    if len(view_list) < 2 or k <= 0:
        return view_list.copy()

    new_list = []
    for i in range(len(view_list) - 1):
        current = view_list[i]
        next_val = view_list[i + 1]
        new_list.append(current)
        step = (next_val - current) / (k + 1)
        for j in range(1, k + 1):
            interpolated = current + step * j
            new_list.append(round(interpolated))

    new_list.append(view_list[-1])
    return new_list


class UncertaintyFrequencyContextRefiner(nn.Module):
    """Lightweight memory/context high-frequency residual refiner."""
    def __init__(self, bank_size=128, context_dim=16, hidden_dim=32, hf_cutoff=0.25):
        super().__init__()
        self.hf_cutoff = hf_cutoff
        self.uncertainty_proj = nn.Sequential(
            nn.Conv2d(1, context_dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(context_dim, context_dim, 3, 1, 1),
        )
        self.memory_bank = nn.Parameter(torch.randn(bank_size, context_dim) * 0.02)
        self.context_bank = nn.Parameter(torch.randn(bank_size, context_dim) * 0.02)
        self.residual_head = nn.Sequential(
            nn.Conv2d(context_dim + 4, hidden_dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1, 3, 1, 1),
        )

    def retrieve_context(self, uncertainty_s):
        uncertainty_feat = self.uncertainty_proj(uncertainty_s)
        b, c, h, w = uncertainty_feat.shape
        query = uncertainty_feat.permute(0, 2, 3, 1).reshape(b * h * w, c)
        query = F.normalize(query, dim=1)
        memory = F.normalize(self.memory_bank, dim=1)
        weights = torch.softmax(torch.matmul(query, memory.t()), dim=1)
        context = torch.matmul(weights, self.context_bank)
        context = context.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return context

    def forward(self, recon_mu, sparse_mu, uncertainty_s):
        context = self.retrieve_context(uncertainty_s)
        hf_recon = recon_mu - low_pass_filter(recon_mu, cutoff=self.hf_cutoff)
        hf_sparse = sparse_mu - low_pass_filter(sparse_mu, cutoff=self.hf_cutoff)
        refine_input = torch.cat([recon_mu, hf_recon, hf_sparse, uncertainty_s, context], dim=1)
        hf_residual = self.residual_head(refine_input)
        gate = (1.0 - torch.exp(-uncertainty_s)).clamp(0.0, 1.0)
        return recon_mu + gate * hf_residual


class ColdDiffusion(DiffusionSparseWrapper):
    def __init__(self, opt, **wrapper_kwargs):
        super().__init__(**wrapper_kwargs)
        self.opt = opt
        self.fnet_mode = self.resolve_fnet_mode(opt)
        self.use_fnet = self.fnet_mode != 'off'
        self.use_uncertainty = getattr(opt, 'use_uncertainty', False)
        self.uncertainty_method = getattr(opt, 'uncertainty_method', 'legacy')
        self.quantile_mode = is_interval_mode(opt)
        self.fullq_mode = self.uncertainty_method == 'qutcc_fullq'
        self.quantile_levels = (getattr(opt, 'quantile_lower', .1), getattr(opt, 'quantile_upper', .9))
        self.fullq_epsilon = getattr(opt, 'fullq_epsilon', 1e-4)
        if self.fullq_mode:
            validate_epsilon(self.fullq_epsilon)
        self.quantile_control_scale = getattr(opt, 'quantile_control_scale', 0.02)
        if self.quantile_mode:
            if not self.use_uncertainty:
                raise ValueError('--uncertainty_method quantile requires --use_uncertainty')
            validate_levels(getattr(opt, 'quantile_lower', 0.1), getattr(opt, 'quantile_upper', 0.9))
            width_to_control(torch.zeros(1), self.quantile_control_scale)
            if getattr(opt, 'use_uncertainty_sampling', False):
                raise ValueError('Quantile mode disables UQ sampling: the legacy threshold is not transferable')
            if getattr(opt, 'quantile_monitor_every', 0) < 0:
                raise ValueError('quantile_monitor_every must be nonnegative')
        self.use_uncertainty_warp_gate = (
            self.use_uncertainty and getattr(opt, 'use_uncertainty_warp_gate', False)
        )
        self.use_uncertainty_context = (
            self.use_uncertainty and getattr(opt, 'use_uncertainty_context', False)
        )
        self.use_uncertainty_sampling = (
            self.use_uncertainty and getattr(opt, 'use_uncertainty_sampling', False)
        )
        self.uncertainty_sampling_threshold = getattr(opt, 'uncertainty_sampling_threshold', 0.25)
        self.uncertainty_hf_cutoff = getattr(opt, 'uncertainty_hf_cutoff', 0.25)

        self.denoise_fn = UnetResNetBlock(
            in_channels=2,
            ch=opt.unet_dim,
            resolution=getattr(opt, 'dataset_shape', 256),
            return_uncertainty=self.use_uncertainty,
            uncertainty_method=self.uncertainty_method,
            quantile_initial_width=getattr(opt, 'quantile_initial_width', 0.02),
            fullq_checkpoint=getattr(opt, 'fullq_checkpoint', False),
        )
        if self.use_uncertainty_context:
            context_dim = max(8, min(32, opt.unet_dim // 4))
            self.context_refiner = UncertaintyFrequencyContextRefiner(
                bank_size=getattr(opt, 'context_bank_size', 128),
                context_dim=context_dim,
                hf_cutoff=self.uncertainty_hf_cutoff,
            )
        else:
            self.context_refiner = None

        self.fnet = FNet(in_nc=1) if self.use_fnet else None
        self.use_lowpass_fnet = self.fnet_mode == 'lowpass'
        self.lowpass_cutoff = getattr(opt, 'lowpass_cutoff', 0.25)
        self.view_list = [288, 234, 180, 126, 72, 54, 36, 18]
        self.num_timesteps = len(self.view_list)
        if self.quantile_mode and getattr(opt, 'quantile_monitor_every', 0):
            if getattr(opt, 'quantile_monitor_view', 36) not in self.view_list:
                raise ValueError('Unsupported quantile monitor view count')
            if getattr(opt, 'quantile_monitor_samples', 32) < 1:
                raise ValueError('quantile_monitor_samples must be positive')
        self.cttool = CTTools()

    @staticmethod
    def resolve_fnet_mode(opt):
        mode = getattr(opt, 'fnet_mode', 'plain')
        if mode not in {'off', 'plain', 'lowpass'}:
            raise ValueError(f'Unsupported fnet_mode: {mode}')

        if mode != 'off' and getattr(opt, 'use_lowpass_fnet', False):
            return 'lowpass'
        return mode

    def estimate_flow(self, x_curr, x_prev):
        if not self.use_fnet:
            return None

        if self.use_lowpass_fnet:
            x_curr_for_flow = low_pass_filter(x_curr, cutoff=self.lowpass_cutoff)
            x_prev_for_flow = low_pass_filter(x_prev, cutoff=self.lowpass_cutoff)
        else:
            x_curr_for_flow = x_curr
            x_prev_for_flow = x_prev

        flow = self.fnet(x_curr_for_flow, x_prev_for_flow)
        return flow

    def generate_sparse_and_gt_data(self, mu_ct, num_views):
        if self.opt.dist:
            sparse_mu, gt_mu = self.module.generate_sparse_and_full_ct(mu_ct, num_views=num_views)
        else:
            sparse_mu, gt_mu = self.generate_sparse_and_full_ct(mu_ct, num_views=num_views)
        return sparse_mu, gt_mu

    def control_score(self, uncertainty):
        if self.quantile_mode:
            return width_to_control(uncertainty, self.quantile_control_scale)
        return uncertainty

    def denoise_with_uncertainty(self, denoise_input, t, sparse_ref, return_details=False,
                                sample_quantiles=False):
        if self.fullq_mode:
            denoise_output = self.denoise_fn.fullq_prediction(denoise_input, t, self.quantile_levels)
        elif self.quantile_mode:
            denoise_output = self.denoise_fn(denoise_input, t, return_quantiles=True)
        else:
            denoise_output = self.denoise_fn(denoise_input, t)
        if not self.use_uncertainty:
            return denoise_output, None

        recon_mu, uncertainty_s = denoise_output[:2]
        preliminary = recon_mu
        control = self.control_score(uncertainty_s)
        if self.context_refiner is not None:
            recon_mu = self.context_refiner(recon_mu, sparse_ref, control)
        if return_details:
            if not self.quantile_mode:
                raise ValueError('Quantile details require quantile mode')
            detail = {
                'preliminary': preliminary, 'prediction': recon_mu,
                'lower': denoise_output[2], 'upper': denoise_output[3],
                'width': uncertainty_s, 'control': control,
            }
            if self.fullq_mode:
                detail.update(raw_lower=denoise_output[4], raw_upper=denoise_output[5])
                if sample_quantiles:
                    q = self.fullq_epsilon + (1 - 2 * self.fullq_epsilon) * torch.rand(
                        denoise_input.shape[0], device=denoise_input.device, dtype=denoise_input.dtype)
                    detail['sampled_quantile'] = q
                    detail['sampled_prediction'] = self.denoise_fn.predict_quantile(denoise_input, t, q)
            return recon_mu, uncertainty_s, detail
        return recon_mu, uncertainty_s

    def predict_pair(self, x_prev, x_curr, t, return_details=False, sample_quantiles=False):
        flow = self.estimate_flow(x_curr, x_prev)

        in_prev = torch.cat([x_prev, torch.zeros_like(x_prev)], dim=1)
        previous = self.denoise_with_uncertainty(in_prev, t, sparse_ref=x_prev,
                                                return_details=return_details,
                                                sample_quantiles=sample_quantiles)
        pred_prev, s_prev = previous[:2]

        if flow is None:
            warped_pred_prev = torch.zeros_like(pred_prev)
        else:
            warped_pred_prev = backward_warp(pred_prev, flow)

        if flow is not None and self.use_uncertainty_warp_gate and s_prev is not None:
            warped_s_prev = backward_warp(self.control_score(s_prev), flow)
            confidence = torch.exp(-warped_s_prev).clamp(0.0, 1.0)
            warped_pred_prev = confidence * warped_pred_prev + (1.0 - confidence) * x_curr

        in_curr = torch.cat([x_curr, warped_pred_prev], dim=1)
        current = self.denoise_with_uncertainty(in_curr, t, sparse_ref=x_curr,
                                               return_details=return_details,
                                               sample_quantiles=sample_quantiles)
        pred_curr, s_curr = current[:2]
        if return_details:
            return pred_prev, pred_curr, flow, s_prev, s_curr, {
                'previous': previous[2], 'current': current[2]}
        return pred_prev, pred_curr, flow, s_prev, s_curr

    def pack_prediction(self, pred_prev, pred_curr, s_prev, s_curr):
        recon_seq = torch.stack([pred_prev, pred_curr], dim=1)
        if not self.use_uncertainty:
            return recon_seq, None
        uncertainty_seq = torch.stack([s_prev, s_curr], dim=1)
        return recon_seq, uncertainty_seq

    def forward(self, x_seq, t):
        x_prev = x_seq[:, 0]
        x_curr = x_seq[:, 1]
        sample_quantiles = (self.fullq_mode and self.training and torch.is_grad_enabled()
                            and any(p.requires_grad for p in self.denoise_fn.parameters()))
        pair = self.predict_pair(x_prev, x_curr, t, return_details=self.quantile_mode,
                                 sample_quantiles=sample_quantiles)
        pred_prev, pred_curr, flow, s_prev, s_curr = pair[:5]
        recon_seq, uncertainty_seq = self.pack_prediction(pred_prev, pred_curr, s_prev, s_curr)
        if self.quantile_mode:
            details = pair[5]
            if self.fullq_mode:
                sampled = None
                if sample_quantiles:
                    sampled = {
                        'prediction': torch.stack([details[k]['sampled_prediction']
                                                   for k in ('previous', 'current')], dim=1),
                        'levels': torch.stack([details[k]['sampled_quantile']
                                               for k in ('previous', 'current')], dim=1),
                    }
                return recon_seq, flow, uncertainty_seq, sampled
            lower = torch.stack([details['previous']['lower'], details['current']['lower']], dim=1)
            upper = torch.stack([details['previous']['upper'], details['current']['upper']], dim=1)
            return recon_seq, flow, uncertainty_seq, (lower, upper)
        if self.use_uncertainty:
            return recon_seq, flow, uncertainty_seq
        return recon_seq, flow

    @staticmethod
    def _to_float(value):
        if torch.is_tensor(value):
            return value.detach().mean().item()
        return float(value)

    @torch.no_grad()
    def sample(self, x_seq, t=None, return_uncertainty=False):
        self.denoise_fn.eval()
        if t is None:
            t = self.num_timesteps - 1

        b = x_seq.shape[0]
        x_deg_seq = x_seq.clone()
        t_start = t
        t_id_list = [t_start, 0]

        sequential_budget = t_start + 1
        t_id_list = insert_interpolated_elements(t_id_list, sequential_budget - 2)
        direct_recon_seq = None
        direct_uncertainty_seq = None
        uncertainty_seq = None

        for id_id, t_id in enumerate(t_id_list):
            step = torch.full((b,), t_id, dtype=torch.long, device=x_seq.device)

            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            pred_prev, pred_curr, _, s_prev, s_curr = self.predict_pair(x_prev, x_curr, step)
            x0_hat_seq, uncertainty_seq = self.pack_prediction(pred_prev, pred_curr, s_prev, s_curr)

            if id_id == 0:
                direct_recon_seq = x0_hat_seq
                direct_uncertainty_seq = uncertainty_seq

            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])
            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                x0_hat_flat, num_views=self.view_list[t_id]
            )
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])

            if id_id < len(t_id_list) - 1:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat, num_views=self.view_list[t_id_list[id_id + 1]]
                )
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

        if return_uncertainty and self.use_uncertainty:
            return x_deg_seq, direct_recon_seq, uncertainty_seq, direct_uncertainty_seq
        return x_deg_seq, direct_recon_seq

    @torch.no_grad()
    def iterative_sample(self, x_deg_seq, t_start, iterative_budget, refine_budget=2,
                         return_uncertainty=False, return_details=False):
        if return_details and not self.quantile_mode:
            raise ValueError('Quantile details require quantile mode')
        if not 1 <= refine_budget <= self.num_timesteps:
            raise ValueError('refine_budget must be between 1 and the number of timesteps')
        self.denoise_fn.eval()
        x_deg_seq_in = x_deg_seq.clone()

        current_t = t_start
        b = x_deg_seq.shape[0]

        previous_direct_recon_seq = None
        direct_recon_seq = None
        direct_uncertainty_seq = None
        uncertainty_seq = None
        quantile_details = {}

        def evaluate_pair(previous, current, step):
            pair = self.predict_pair(previous, current, step, return_details=return_details)
            if return_details:
                detail = dict(pair[5]['current'])
                detail['timestep'] = int(step[0].item())
                detail['views'] = self.view_list[detail['timestep']]
                if 'direct' not in quantile_details:
                    quantile_details['direct'] = detail
                quantile_details['last_step'] = detail
            return pair[:5]

        while iterative_budget > 0:
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)

            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            pred_prev, pred_curr, _, s_prev, s_curr = evaluate_pair(x_prev, x_curr, step)
            x0_hat_seq, uncertainty_seq = self.pack_prediction(pred_prev, pred_curr, s_prev, s_curr)

            if direct_recon_seq is None:
                direct_recon_seq = x0_hat_seq
                direct_uncertainty_seq = uncertainty_seq

            uncertainty_high = False
            if self.use_uncertainty_sampling and uncertainty_seq is not None:
                uncertainty_high = (
                    uncertainty_seq[:, 1].mean().item() > self.uncertainty_sampling_threshold
                )

            if current_t <= 0:
                sequential_flag = False
                iterative_budget = iterative_budget - 1
            elif previous_direct_recon_seq is None:
                sequential_flag = True
            else:
                curr_ssim = compute_SSIM(
                    self.cttool.window_transform(self.cttool.mu2HU(x0_hat_seq[:, 1]), 3000, 500),
                    self.cttool.window_transform(self.cttool.mu2HU(previous_direct_recon_seq[:, 1]), 3000, 500),
                    data_range=1,
                    spatial_dims=2,
                )
                semantic_not_converged = self._to_float(curr_ssim) < self.opt.time_back_ssim_threshold
                if semantic_not_converged or uncertainty_high:
                    sequential_flag = True
                else:
                    sequential_flag = False
                    iterative_budget = iterative_budget - 1

            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])

            if iterative_budget == 0:
                x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat, num_views=self.view_list[current_t]
                )
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat, num_views=self.view_list[refine_budget - 1]
                )
                current_t = refine_budget - 1
                x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                if sequential_flag:
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat, num_views=self.view_list[current_t]
                    )
                    if current_t > 0:
                        x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                            x0_hat_flat, num_views=self.view_list[current_t - 1]
                        )
                    else:
                        x_nxt_deg_flat = x0_hat_flat
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    current_t = current_t - 1
                    x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = x0_hat_seq
                else:
                    reset_next_t = max(t_start - 1, 0)
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat, num_views=self.view_list[t_start]
                    )
                    x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                        x0_hat_flat, num_views=self.view_list[reset_next_t]
                    )
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    current_t = reset_next_t
                    x_deg_seq = x_deg_seq_in - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = None

        for _ in range(refine_budget):
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)

            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            pred_prev, pred_curr, _, s_prev, s_curr = evaluate_pair(x_prev, x_curr, step)
            x0_hat_seq, uncertainty_seq = self.pack_prediction(pred_prev, pred_curr, s_prev, s_curr)
            if direct_recon_seq is None:
                direct_recon_seq = x0_hat_seq
                direct_uncertainty_seq = uncertainty_seq
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])

            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(
                x0_hat_flat, num_views=self.view_list[current_t]
            )
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])

            if current_t > 0:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(
                    x0_hat_flat, num_views=self.view_list[current_t - 1]
                )
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

            current_t = max(current_t - 1, 0)

        if return_details:
            return x_deg_seq, direct_recon_seq, uncertainty_seq, direct_uncertainty_seq, quantile_details
        if return_uncertainty and self.use_uncertainty:
            return x_deg_seq, direct_recon_seq, uncertainty_seq, direct_uncertainty_seq
        return x_deg_seq, direct_recon_seq
