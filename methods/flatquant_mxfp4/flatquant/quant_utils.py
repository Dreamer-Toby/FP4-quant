import math

import torch
import torch.nn.functional as F

def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x


def get_qmin_qmax(bits, sym):
    if sym:
        q_max = torch.tensor(2 ** (bits - 1) - 1)
        q_min = -q_max -1
    else:
        q_max, q_min = torch.tensor(2 ** bits - 1), 0
    return q_max, q_min


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(round_ste(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(round_ste(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


_FP32_MIN_NORMAL = 2 ** (-126)
_MXFP4_EBITS = 2
_MXFP4_MBITS = 3
_MXFP4_EMAX = 2
_MXFP4_MAX_NORM = 6.0


def _ste_floor(x: torch.Tensor):
    return (torch.floor(x) - x).detach() + x


def _ste_round(x: torch.Tensor, round_mode: str = "nearest"):
    if round_mode == "nearest":
        return round_ste(x)
    if round_mode == "floor":
        return _ste_floor(x)
    raise ValueError(f"Unsupported round mode: {round_mode}")


def _safe_lshift(x: torch.Tensor, bits: int, exp: torch.Tensor | None):
    if exp is None:
        return x * (2 ** bits)
    return x / torch.pow(2.0, exp) * (2 ** bits)


def _safe_rshift(x: torch.Tensor, bits: int, exp: torch.Tensor | None):
    if exp is None:
        return x / (2 ** bits)
    return x / (2 ** bits) * torch.pow(2.0, exp)


def _quantize_elemwise_fp4_core(x: torch.Tensor, round_mode: str = "nearest"):
    private_exp = _ste_floor(
        torch.log2(
            torch.abs(x) + _FP32_MIN_NORMAL * (x == 0).to(x.dtype)
        )
    )

    # Minimum representable exponent for fp4_e2m1.
    min_exp = -(2 ** (_MXFP4_EBITS - 1)) + 2
    private_exp = private_exp.clamp(min=min_exp)

    out = _safe_lshift(x, _MXFP4_MBITS - 2, private_exp)
    out = _ste_round(out, round_mode)
    out = _safe_rshift(out, _MXFP4_MBITS - 2, private_exp)
    out = torch.clamp(out, min=-_MXFP4_MAX_NORM, max=_MXFP4_MAX_NORM)
    out[x == float("inf")] = float("inf")
    out[x == -float("inf")] = -float("inf")
    out[torch.isnan(x)] = float("nan")
    return out


def quantize_mxfp4(
    x: torch.Tensor,
    block_size: int = 32,
    axis: int = -1,
    scale_bits: int = 8,
    shared_exp_method: str = "max",
    round_mode: str = "nearest",
    flush_fp32_subnorms: bool = False,
):
    """
    MXFP4 fake quantization using shared exponents, matching Microxcaling style.
    """
    if shared_exp_method != "max":
        raise ValueError(f"Unsupported shared_exp_method={shared_exp_method}, only 'max' is supported.")

    if x.numel() == 0:
        return x

    if scale_bits <= 0:
        scale_bits = 8

    work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    work = x.to(work_dtype)
    orig_dtype = x.dtype

    ndim = work.ndim
    if ndim == 0:
        return work.to(orig_dtype)

    axis = axis + ndim if axis < 0 else axis
    if axis < 0 or axis >= ndim:
        raise ValueError(f"Invalid axis={axis} for tensor ndim={ndim}")

    perm = list(range(ndim))
    if axis != ndim - 1:
        perm[axis], perm[-1] = perm[-1], perm[axis]
        work = work.permute(perm).contiguous()

    last_dim = work.shape[-1]
    if block_size <= 0:
        block_size = last_dim
    block_size = min(block_size, last_dim)

    n_blocks = math.ceil(last_dim / block_size)
    pad = n_blocks * block_size - last_dim
    if pad > 0:
        work = F.pad(work, (0, pad), mode="constant", value=0)

    flat = work.reshape(-1, n_blocks, block_size)
    shared = torch.max(flat.abs(), dim=-1, keepdim=True).values
    shared_exp = _ste_floor(
        torch.log2(shared + _FP32_MIN_NORMAL * (shared == 0).to(shared.dtype))
    )

    if flush_fp32_subnorms:
        flat = flat * (shared_exp > -126).to(flat.dtype)

    shared_exp = shared_exp - _MXFP4_EMAX
    scale_emax = 2 ** (scale_bits - 1) - 1
    shared_exp = torch.clamp(shared_exp, min=-scale_emax, max=scale_emax)

    scaled = flat / torch.pow(2.0, shared_exp)
    quantized = _quantize_elemwise_fp4_core(scaled, round_mode=round_mode)
    dequantized = quantized * torch.pow(2.0, shared_exp)

    work = dequantized.reshape(*work.shape)
    if pad > 0:
        work = work[..., :last_dim]

    if axis != ndim - 1:
        inv_perm = [0] * ndim
        for i, p in enumerate(perm):
            inv_perm[p] = i
        work = work.permute(inv_perm).contiguous()

    return work.to(orig_dtype)


class ActivationQuantizer(torch.nn.Module):
    '''
        A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
        for the activations.
    '''
    def __init__(
        self,
        bits,
        sym=False,
        lac=False,
        groupsize=-1,
        clip_ratio=None,
        quant_format="int",
        mx_block_size=32,
        mx_scale_bits=8,
        mx_shared_exp_method="max",
        mx_round="nearest",
    ):
        super(ActivationQuantizer, self).__init__()
        self.bits = bits
        self.q_max, self.q_min = get_qmin_qmax(bits, sym)
        self.sym = sym
        self.quant_format = quant_format.lower()
        if self.quant_format not in {"int", "mxfp4"}:
            raise ValueError(f"Unsupported quant_format={quant_format}")
        self.mx_block_size = mx_block_size
        self.mx_scale_bits = mx_scale_bits
        self.mx_shared_exp_method = mx_shared_exp_method
        self.mx_round = mx_round
        self.groupsize = groupsize
        if self.groupsize > 0:
            raise NotImplementedError("Not support per-group quantization for activation yet.")
        self.lac = lac
        self._clip_ratio = clip_ratio
        if self.lac:
            init_value = 4.
            self.sigmoid = torch.nn.Sigmoid()
            self.clip_factor_a_max = torch.nn.Parameter(torch.ones((1, ))*init_value, requires_grad=True)
            self.clip_factor_a_min = torch.nn.Parameter(torch.ones((1, ))*init_value, requires_grad=True)
        
        self.enable = True

    def forward(self, x):
        if self.bits == 16 or (not self.enable):
            return x
        fq_x = self.fake_quant(x)
        return fq_x

    def fake_quant(self, x):
        if self.quant_format == "mxfp4":
            return quantize_mxfp4(
                x,
                block_size=self.mx_block_size,
                axis=-1,
                scale_bits=self.mx_scale_bits,
                shared_exp_method=self.mx_shared_exp_method,
                round_mode=self.mx_round,
            )
        x_dtype = x.dtype
        scale, zero = self.get_scale_zero(x)
        if self.sym:
            return sym_quant_dequant(x, scale, self.q_max.to(x)).to(x_dtype)
        else:
            return asym_quant_dequant(x, scale, zero, self.q_max.to(x)).to(x_dtype)  # TODO

    def get_scale_zero(self, x):
        q_max = self.q_max.to(x)
        init_shape = x.shape
        reshaped_x = x.reshape((-1, x.shape[-1]))
        xmax, xmin = reshaped_x.amax(1, keepdim=True), reshaped_x.amin(1, keepdim=True)
        tmp = torch.zeros_like(xmax)
        xmax, xmin = torch.maximum(xmax, tmp), torch.minimum(xmin, tmp)
        # # if self.groupsize > 0:
        # #     assert x.shape[-1] % self.groupsize == 0
        # #     x = x.reshape((-1, self.groupsize))
        # #     # TODO: add padding
        if self.lac:
            xmax = xmax * self.sigmoid(self.clip_factor_a_max)
            xmin = xmin * self.sigmoid(self.clip_factor_a_min)
        elif self._clip_ratio is not None:
            xmax = xmax * self._clip_ratio
            xmin = xmin * self._clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            scale = (xmax / q_max)
            scale[tmp] = 1
            scale = scale.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            zero = torch.zeros_like(scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            scale = (xmax - xmin) / q_max
            zero = torch.round(-xmin / scale)

            scale = scale.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            zero = zero.repeat(1, reshaped_x.shape[-1]).reshape(init_shape)

        return scale, zero


class WeightQuantizer(torch.nn.Module):
    '''From GPTQ Repo'''

    def __init__(self, shape=1):
        super(WeightQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(shape))
        self.register_buffer('zero', torch.zeros(shape))

        self.enable = True
        self.quant_format = "int"
        self.mx_block_size = 32
        self.mx_scale_bits = 8
        self.mx_shared_exp_method = "max"
        self.mx_round = "nearest"

    def configure(
        self,
        bits, perchannel=False, sym=True,
        mse=False, norm=2.4, grid=100, maxshrink=.8,
        quant_format="int", mx_block_size=32, mx_scale_bits=8,
        mx_shared_exp_method="max", mx_round="nearest",
    ):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.quant_format = quant_format.lower()
        self.mx_block_size = mx_block_size
        self.mx_scale_bits = mx_scale_bits
        self.mx_shared_exp_method = mx_shared_exp_method
        self.mx_round = mx_round
        if self.quant_format not in {"int", "mxfp4"}:
            raise ValueError(f"Unsupported quant_format={quant_format}")
        if self.quant_format == "mxfp4":
            self.maxq = torch.tensor(0)
        elif sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2 ** bits - 1)

    def find_params(self, x):
        if self.bits == 16 or (not self.enable):
            return
        if self.quant_format == "mxfp4":
            shape = x.shape
            if self.perchannel:
                target_shape = [shape[0]] + [1] * (len(shape) - 1)
            else:
                target_shape = [1] * len(shape)
            self.scale = torch.ones(target_shape, device=x.device, dtype=x.dtype)
            self.zero = torch.zeros_like(self.scale)
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:

                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:

            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return

    def quantize(self, x):
        x_dtype = x.dtype
        if self.enable and self.ready() and self.bits < 16:
            if self.quant_format == "mxfp4":
                return quantize_mxfp4(
                    x,
                    block_size=self.mx_block_size,
                    axis=-1,
                    scale_bits=self.mx_scale_bits,
                    shared_exp_method=self.mx_shared_exp_method,
                    round_mode=self.mx_round,
                ).to(x_dtype)
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
            return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)
        return x
    
    def forward(self, x):
        return self.quantize(x)

    def enabled(self):
        if self.quant_format == "mxfp4":
            return True
        return self.maxq > 0

    def ready(self):
        if self.quant_format == "mxfp4":
            return True
        return torch.all(self.scale != 0)


def set_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, (WeightQuantizer, ActivationQuantizer)):
            m.enable = enable
    return model


def set_weight_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, WeightQuantizer):
            m.enable = enable
    return model


def set_act_quantizer_state(model, enable=True):
    for m in model.modules():
        if isinstance(m, ActivationQuantizer):
            m.enable = enable
    return model

