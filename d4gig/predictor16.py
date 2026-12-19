"""Inference for group16: q(X|A), followed by the B-only Bayesian update.

A fixed random split of the input
is used; rerunning with the same image shape/device/seed is reproducible. The
returned posterior has ALREADY incorporated B. Never update it with full Z.
"""
from pathlib import Path
import math
import torch

from .models16 import GReadout
from .physics16 import (FORMAT, prepare_backend, prepare_observation,
                       split_observation, evaluate_g,
                       original_observation_log_density as _original_log_density)
from .support16.checkpoint_io import load_weights


class Predictor16:
    def __init__(self, checkpoint, device='cpu', seed=16042):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError('Train the G readout or pass --checkpoint: ' + str(self.checkpoint))
        payload = load_weights(self.checkpoint)
        if payload.get('format') != FORMAT or payload.get('phase') != 'g':
            raise ValueError('GR2R-G inference requires its own G-estimator checkpoint')
        self.device = torch.device(device)
        self.seed = int(seed)
        self.run_config = dict(payload['run_config'])
        self.model_config = dict(payload['model_config'])
        self.epoch = int(payload['completed_epoch'])
        self.looks = float(self.run_config.get('looks', 4.))
        self.split_fraction = float(self.run_config.get('split_fraction', .5))
        if not (math.isfinite(self.looks) and self.looks > 0 and 0 < self.split_fraction < 1):
            raise ValueError('Invalid saved Gamma split settings')
        self.input_looks = self.looks*self.split_fraction
        self.target_looks = self.looks*(1-self.split_fraction)
        self.model = GReadout(features=int(self.model_config['features']),
                              scale_policy=self.model_config.get('scale_policy'),
                              convolution=self.model_config.get('convolution'),
                              edge_gate=self.model_config.get('edge_gate'),
                              edge_gate_source_looks=self.model_config.get('edge_gate_source_looks'))
        if self.model.get_config() != self.model_config:
            raise ValueError('Checkpoint G-readout architecture/configuration differs from this implementation')
        if 'ema_state_dict' in payload:
            ema = payload['ema_state_dict']
            if any(not (key.startswith('module.') or key == 'n_averaged') for key in ema):
                raise ValueError('Unexpected last-checkpoint EMA state format')
            state = {key[len('module.'):]: value for key, value in ema.items() if key.startswith('module.')}
            self.weight_source = 'last-EMA'
        else:
            state = payload['model_state_dict']
            self.weight_source = 'prediction-model-state'
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device).eval()
        self.backend = prepare_backend(self.device)

    @torch.no_grad()
    def predict(self, z, invalid=None, seed=None, *, checker_overlap=False):
        """B1HW linear Z -> fields; physical GIG fields have shape B3HW.

        ratio is the conventional full-observation Z/R, not B/R. MMSE is based
        on q(X|A,B), and uses the same numerical protection as training.
        """
        z = z.to(device=self.device, dtype=torch.float32)
        invalid = invalid.to(self.device) if invalid is not None else None
        clean, valid = prepare_observation(z, invalid)
        use_seed = self.seed if seed is None else int(seed)
        generator = torch.Generator(device=self.device).manual_seed(use_seed)
        a, b = split_observation(clean, valid, self.looks, self.split_fraction, generator)
        prior = self.model(a, valid)
        if checker_overlap:
            from .overlap_checker import correct_prior
            prior = correct_prior(prior,a,valid)
        evaluated = evaluate_g(prior,b,valid,self.target_looks)
        mmse = evaluated['mmse']
        nan = torch.full_like(clean, float('nan'))
        parameter_mask = valid.expand(-1, 3, -1, -1)
        prior = evaluated['g'].masked_fill(~parameter_mask, float('nan'))
        post = evaluated['posterior_g'].masked_fill(~parameter_mask, float('nan'))
        return dict(posterior_g=post, conditioned_prior_g=prior,
                    condition_A=torch.where(valid, a, nan), target_B=torch.where(valid, b, nan),
                    mmse=mmse, valid=valid, ratio=torch.where(valid, clean/mmse, nan),
                    split_seed=use_seed, looks=self.looks, input_looks=self.input_looks,
                    target_looks=self.target_looks, split_fraction=self.split_fraction,
                    nll=float(evaluated['losses'].mean()), clip_pixels=evaluated['clip_pixels'],
                    fp64_pixels=evaluated['fp64_pixels'],
                    posterior_contract='q(X|A,B): q(X|A) updated only with B at L_B')

    __call__ = predict

    @torch.no_grad()
    def posterior_log_density(self, prediction, xgrid, image=0, chunk=16):
        """log q(X|A,B) [grid, valid pixels], no further observation update.

        xgrid is a finite positive 1-D intensity grid. Pixel columns follow
        row-major order of prediction['valid'][image,0].
        """
        from .backend16.mixture_ops import gig_log_prob
        grid = torch.as_tensor(xgrid, dtype=torch.float32, device=self.device)
        if grid.ndim != 1 or grid.numel() == 0 or not bool(torch.isfinite(grid).all()) or bool((grid <= 0).any()):
            raise ValueError('Expected a finite positive 1-D X grid')
        if int(chunk) < 1:
            raise ValueError('chunk must be positive')
        mask = prediction['valid'][image, 0]
        g = prediction['posterior_g'][image, :, mask]
        rows = []
        cache = None
        for start in range(0, grid.numel(), int(chunk)):
            points = grid[start:start+int(chunk), None].expand(-1, g.shape[1])
            value, cache = gig_log_prob(g[None], points, cache=cache, return_cache=True)
            rows.append(value[0])
        return torch.cat(rows, dim=0)

    @torch.no_grad()
    def original_observation_log_density(self, prediction, zgrid, image=0, chunk=16):
        """log p(Z|A) [grid, valid pixels], with Z=r*A+(1-r)*B.

        This is a shifted/scaled target G density supported on Z>r*A.
        It is not an ordinary L=4 G density of q(X|A).
        """
        grid = torch.as_tensor(zgrid, dtype=torch.float32, device=self.device)
        if grid.ndim != 1 or grid.numel() == 0 or not bool(torch.isfinite(grid).all()):
            raise ValueError('Expected a finite nonempty 1-D Z grid')
        if int(chunk) < 1:
            raise ValueError('chunk must be positive')
        mask = prediction['valid'][image, 0]
        return _original_log_density(prediction['conditioned_prior_g'][image, :, mask],
            prediction['condition_A'][image, 0, mask], grid,
            self.looks, self.split_fraction, int(chunk))


def load_predictor(checkpoint, device='cpu', seed=16042):
    return Predictor16(checkpoint, device=device, seed=seed)
