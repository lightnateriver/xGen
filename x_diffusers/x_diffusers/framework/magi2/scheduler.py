# SPDX-License-Identifier: Apache-2.0
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Self-contained FlowUniPCMultistepScheduler for MAGI-2 Preview on xGen."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import KarrasDiffusionSchedulers, SchedulerMixin, SchedulerOutput


def safe_linalg_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(matrix, rhs)
    except RuntimeError:
        solved = np.linalg.solve(matrix.detach().cpu().numpy(), rhs.detach().cpu().numpy())
        return torch.from_numpy(solved).to(device=matrix.device, dtype=matrix.dtype)


class FlowUniPCMultistepScheduler(SchedulerMixin, ConfigMixin):
    """Flow-matching UniPC multistep scheduler matching MAGI-2 Preview."""

    _compatibles = [e.name for e in KarrasDiffusionSchedulers]
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: float | None = 1.0,
        use_dynamic_shifting: bool = False,
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: tuple = (),
        solver_p: SchedulerMixin | None = None,
        timestep_spacing: str = "linspace",
        steps_offset: int = 0,
        final_sigmas_type: str | None = "zero",
        **kwargs,
    ) -> None:
        if solver_type not in ("bh1", "bh2"):
            if solver_type in ("midpoint", "heun", "logrho"):
                self.register_to_config(solver_type="bh2")
            else:
                raise NotImplementedError(f"{solver_type} is not implemented for {self.__class__}")

        self.predict_x0 = predict_x0
        self.num_inference_steps: int | None = None

        alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
        if not use_dynamic_shifting:
            assert shift is not None
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.sigmas = sigmas.to("cpu")
        self.timesteps = self.sigmas * num_train_timesteps
        self.num_train_timesteps = num_train_timesteps

        self.model_outputs: list[torch.Tensor | None] = [None] * solver_order
        self.timestep_list: list[Any | None] = [None] * solver_order
        self.lower_order_nums = 0
        self.disable_corrector = list(disable_corrector)
        self.solver_p = solver_p
        self.last_sample: torch.Tensor | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None
        self.this_order: int = 1
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()

    @property
    def step_index(self) -> int | None:
        return self._step_index

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: list[float] | None = None,
        mu: float | None = None,
        shift: float | None = None,
    ) -> None:
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError("Must pass `mu` when `use_dynamic_shifting` is True")
        if sigmas is None:
            assert num_inference_steps is not None
            sigmas_arr = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
        else:
            sigmas_arr = np.asarray(sigmas, dtype=np.float64)

        if self.config.use_dynamic_shifting:
            assert mu is not None
            sigmas_arr = math.exp(mu) / (math.exp(mu) + (1 / sigmas_arr - 1) ** 1.0)
        else:
            s = self.config.shift if shift is None else shift
            sigmas_arr = s * sigmas_arr / (1 + (s - 1) * sigmas_arr)

        if self.config.final_sigmas_type == "sigma_min":
            sigma_last = self.sigma_min
        elif self.config.final_sigmas_type == "zero":
            sigma_last = 0.0
        else:
            raise ValueError(f"Unsupported final_sigmas_type: {self.config.final_sigmas_type}")

        timesteps = sigmas_arr * self.config.num_train_timesteps
        sigmas_full = np.concatenate([sigmas_arr, [sigma_last]]).astype(np.float32)

        self.sigmas = torch.from_numpy(sigmas_full).to("cpu")
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(timesteps)
        self.clear_history()
        self._step_index = None
        self._begin_index = None

    def clear_history(self) -> None:
        self.model_outputs = [None] * self.config.solver_order
        self.timestep_list = [None] * self.config.solver_order
        self.lower_order_nums = 0
        self.last_sample = None

    def _sigma_to_alpha_sigma_t(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return 1 - sigma, sigma

    def convert_model_output(self, model_output: torch.Tensor, *, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None
        sigma = self.sigmas[self._step_index].to(sample.device)
        if self.config.prediction_type != "flow_prediction":
            raise ValueError("FlowUniPCMultistepScheduler requires prediction_type='flow_prediction'")
        if self.predict_x0:
            return sample - sigma * model_output
        return sample - (1 - sigma) * model_output

    def multistep_uni_p_bh_update(
        self,
        model_output: torch.Tensor,
        *,
        sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = sample
        device = sample.device
        sigma_t = self.sigmas[self._step_index + 1].to(device)
        sigma_s0 = self.sigmas[self._step_index].to(device)
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        d1s = []
        for i in range(1, order):
            si = self._step_index - i
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si].to(device))
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)

        rks.append(1.0)
        rks_t = torch.tensor(rks, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        B_h = hh if self.config.solver_type == "bh1" else torch.expm1(hh)

        R_list, b_list = [], []
        for i in range(1, order + 1):
            R_list.append(torch.pow(rks_t, i - 1))
            b_list.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i

        R = torch.stack(R_list)
        b = torch.tensor(b_list, device=device)

        if d1s:
            d1s_t = torch.stack(d1s, dim=1)
            if order == 2:
                rhos_p = torch.tensor([0.5], dtype=x.dtype, device=device)
            else:
                rhos_p = safe_linalg_solve(R[:-1, :-1], b[:-1]).to(device=device, dtype=x.dtype)
            pred_res = torch.einsum("k,bkc...->bc...", rhos_p, d1s_t)
        else:
            pred_res = 0

        if self.predict_x0:
            x_t = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0 - alpha_t * B_h * pred_res
        else:
            x_t = alpha_t / alpha_s0 * x - sigma_t * h_phi_1 * m0 - sigma_t * B_h * pred_res
        return x_t.to(x.dtype)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        *,
        last_sample: torch.Tensor,
        this_sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = last_sample
        model_t = this_model_output
        device = this_sample.device
        sigma_t = self.sigmas[self._step_index].to(device)
        sigma_s0 = self.sigmas[self._step_index - 1].to(device)
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        d1s = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si].to(device))
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)

        rks.append(1.0)
        rks_t = torch.tensor(rks, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        B_h = hh if self.config.solver_type == "bh1" else torch.expm1(hh)

        R_list, b_list = [], []
        for i in range(1, order + 1):
            R_list.append(torch.pow(rks_t, i - 1))
            b_list.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i

        R = torch.stack(R_list)
        b = torch.tensor(b_list, device=device)
        d1s_t = torch.stack(d1s, dim=1) if d1s else None

        if order == 1:
            rhos_c = torch.tensor([0.5], dtype=x.dtype, device=device)
        else:
            rhos_c = safe_linalg_solve(R, b).to(device=device, dtype=x.dtype)

        corr_res = torch.einsum("k,bkc...->bc...", rhos_c[:-1], d1s_t) if d1s_t is not None else 0
        d1_t = model_t - m0
        if self.predict_x0:
            x_t = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0 - alpha_t * B_h * (corr_res + rhos_c[-1] * d1_t)
        else:
            x_t = alpha_t / alpha_s0 * x - sigma_t * h_phi_1 * m0 - sigma_t * B_h * (corr_res + rhos_c[-1] * d1_t)
        return x_t.to(x.dtype)

    def _init_step_index(self, timestep: torch.Tensor | int) -> None:
        if self._begin_index is not None:
            self._step_index = self._begin_index
            return
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else timestep
        indices = (self.timesteps == t).nonzero()
        pos = 1 if len(indices) > 1 else 0
        self._step_index = int(indices[pos].item())

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | torch.Tensor,
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> SchedulerOutput | tuple[torch.Tensor]:
        if self.num_inference_steps is None:
            raise ValueError("Call set_timesteps before step()")
        if self._step_index is None:
            self._init_step_index(timestep)
        assert self._step_index is not None

        use_corrector = (
            self._step_index > 0
            and (self._step_index - 1) not in self.disable_corrector
            and self.last_sample is not None
        )
        converted = self.convert_model_output(model_output, sample=sample)
        if use_corrector:
            assert self.last_sample is not None
            sample = self.multistep_uni_c_bh_update(
                converted, last_sample=self.last_sample, this_sample=sample, order=self.this_order
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = converted
        self.timestep_list[-1] = timestep

        this_order = (
            min(self.config.solver_order, len(self.timesteps) - self._step_index)
            if self.config.lower_order_final
            else self.config.solver_order
        )
        self.this_order = min(this_order, self.lower_order_nums + 1)
        self.last_sample = sample
        prev_sample = self.multistep_uni_p_bh_update(model_output, sample=sample, order=self.this_order)

        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)
