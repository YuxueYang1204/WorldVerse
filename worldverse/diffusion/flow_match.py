"""Flow-matching inference scheduler for Wan2.1-based WorldVerse models."""
import torch


class FlowMatchScheduler:
    def __init__(self, shift: float = 5.0):
        self.num_train_timesteps = 1000
        self.default_shift = float(shift)
        self.sigmas = None
        self.timesteps = None

    def set_timesteps(self, num_inference_steps: int = 35, denoising_strength: float = 1.0, shift: float | None = None):
        sigma_min = 0.0
        sigma_max = 1.0
        shift = self.default_shift if shift is None else float(shift)
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps

    def step(self, model_output, timestep, sample, to_final: bool = False):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_next = 0
        else:
            sigma_next = self.sigmas[timestep_id + 1]
        return sample + model_output * (sigma_next - sigma)
