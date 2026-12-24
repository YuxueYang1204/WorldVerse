"""Minimal inference BasePipeline and PipelineUnit primitives."""
import torch

from ..core.device import get_device_type, parse_device_type


class PipelineUnit:
    def __init__(
        self,
        seperate_cfg: bool = False,
        input_params: tuple[str, ...] = None,
        output_params: tuple[str, ...] = None,
        input_params_posi: dict[str, str] = None,
        input_params_nega: dict[str, str] = None,
        onload_model_names: tuple[str, ...] = None,
    ):
        self.seperate_cfg = seperate_cfg
        self.input_params = input_params
        self.output_params = output_params
        self.input_params_posi = input_params_posi
        self.input_params_nega = input_params_nega
        self.onload_model_names = onload_model_names

    def process(self, pipe, **kwargs) -> dict:
        return {}


class PipelineUnitRunner:
    def __call__(
        self,
        unit: PipelineUnit,
        pipe,
        inputs_shared: dict,
        inputs_posi: dict,
        inputs_nega: dict,
    ):
        if unit.seperate_cfg:
            processor_inputs = {name: inputs_posi.get(src) for name, src in unit.input_params_posi.items()}
            if unit.input_params is not None:
                for name in unit.input_params:
                    processor_inputs[name] = inputs_shared.get(name)
            processor_outputs = unit.process(pipe, **processor_inputs)
            inputs_posi.update(processor_outputs)
            if inputs_shared["cfg_scale"] != 1:
                processor_inputs = {name: inputs_nega.get(src) for name, src in unit.input_params_nega.items()}
                if unit.input_params is not None:
                    for name in unit.input_params:
                        processor_inputs[name] = inputs_shared.get(name)
                processor_outputs = unit.process(pipe, **processor_inputs)
                inputs_nega.update(processor_outputs)
            else:
                inputs_nega.update(processor_outputs)
        else:
            processor_inputs = {name: inputs_shared.get(name) for name in unit.input_params}
            processor_outputs = unit.process(pipe, **processor_inputs)
            inputs_shared.update(processor_outputs)
        return inputs_shared, inputs_posi, inputs_nega


class BasePipeline(torch.nn.Module):
    def __init__(
        self,
        device=None,
        torch_dtype=torch.bfloat16,
        height_division_factor=16,
        width_division_factor=16,
    ):
        super().__init__()
        self.device = device or get_device_type()
        self.torch_dtype = torch_dtype
        self.device_type = parse_device_type(self.device)
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.unit_runner = PipelineUnitRunner()

    def to(self, *args, **kwargs):
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.device = device
            self.device_type = parse_device_type(device)
        if dtype is not None:
            self.torch_dtype = dtype
        super().to(*args, **kwargs)
        return self

    def check_resize_height_width(self, height, width, num_frames=None, verbose=1):
        if height % self.height_division_factor != 0:
            height = (height + self.height_division_factor - 1) // self.height_division_factor * self.height_division_factor
            if verbose > 0:
                print(f"height % {self.height_division_factor} != 0. Rounding up to {height}.")
        if width % self.width_division_factor != 0:
            width = (width + self.width_division_factor - 1) // self.width_division_factor * self.width_division_factor
            if verbose > 0:
                print(f"width % {self.width_division_factor} != 0. Rounding up to {width}.")
        if num_frames is None:
            return height, width
        return height, width, num_frames

    def load_models_to_device(self, model_names):
        """Hook overridden by ``configure_inference`` for resident vs stage-boundary CPU offload."""
        return

    def generate_noise(
        self,
        shape,
        seed=None,
        rand_device="cpu",
        rand_torch_dtype=torch.float32,
        device=None,
        torch_dtype=None,
    ):
        generator = None if seed is None else torch.Generator(rand_device).manual_seed(seed)
        noise = torch.randn(shape, generator=generator, device=rand_device, dtype=rand_torch_dtype)
        return noise.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device)
