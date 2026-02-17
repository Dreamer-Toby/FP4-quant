import math
import transformers
import torch
import torch.nn.functional as F
import utils
import hadamard_utils
import fast_hadamard_transform

def get_minq_maxq(bits, sym):
    if sym:
        maxq = torch.tensor(2**(bits-1)-1)
        minq = -maxq -1
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq

def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero

def asym_dequant(q, scale, zero):
    return scale * (q - zero)

def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))

def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq+1), maxq)
    return q, scale
def sym_dequant(q, scale):
    return scale * q

def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


_FP32_MIN_NORMAL = 2 ** (-126)
_MXFP4_EBITS = 2
_MXFP4_MBITS = 3
_MXFP4_EMAX = 2
_MXFP4_MAX_NORM = 6.0


def _safe_lshift(x: torch.Tensor, bits: int, exp: torch.Tensor | None):
    if exp is None:
        return x * (2 ** bits)
    return x / torch.pow(2.0, exp) * (2 ** bits)


def _safe_rshift(x: torch.Tensor, bits: int, exp: torch.Tensor | None):
    if exp is None:
        return x / (2 ** bits)
    return x / (2 ** bits) * torch.pow(2.0, exp)


def _quantize_elemwise_fp4_core(x: torch.Tensor, round_mode: str = "nearest"):
    private_exp = torch.floor(
        torch.log2(
            torch.abs(x) + _FP32_MIN_NORMAL * (x == 0).to(x.dtype)
        )
    )
    min_exp = -(2 ** (_MXFP4_EBITS - 1)) + 2
    private_exp = private_exp.clamp(min=min_exp)

    out = _safe_lshift(x, _MXFP4_MBITS - 2, private_exp)
    if round_mode == "nearest":
        out = torch.round(out)
    elif round_mode == "floor":
        out = torch.floor(out)
    else:
        raise ValueError(f"Unsupported round mode: {round_mode}")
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
):
    if shared_exp_method != "max":
        raise ValueError(f"Unsupported shared_exp_method={shared_exp_method}, only 'max' is supported.")
    if x.numel() == 0:
        return x

    work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    work = x.to(work_dtype)
    orig_dtype = x.dtype

    ndim = work.ndim
    axis = axis + ndim if axis < 0 else axis
    if axis < 0 or axis >= ndim:
        raise ValueError(f"Invalid axis={axis} for tensor ndim={ndim}")

    perm = list(range(ndim))
    if axis != ndim - 1:
        perm[axis], perm[-1] = perm[-1], perm[axis]
        work = work.permute(perm).contiguous()

    last_dim = work.shape[-1]
    block_size = min(block_size if block_size > 0 else last_dim, last_dim)
    n_blocks = math.ceil(last_dim / block_size)
    pad = n_blocks * block_size - last_dim
    if pad > 0:
        work = F.pad(work, (0, pad), mode="constant", value=0)

    flat = work.reshape(-1, n_blocks, block_size)
    shared = torch.max(flat.abs(), dim=-1, keepdim=True).values
    shared_exp = torch.floor(
        torch.log2(shared + _FP32_MIN_NORMAL * (shared == 0).to(shared.dtype))
    )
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


def two_compl(x, bits: int):
    return torch.where(x < 0, 2 ** bits + x, x)

# Pack the int tensor. Each uint8 stores two int4 value.
def pack_i4(q):
    assert torch.is_signed(q), 'The tensor to be packed should be signed int'
    minq, maxq = get_minq_maxq(4, True)
    assert torch.all(torch.logical_and(q >= minq, q <= maxq))

    q_i8 = two_compl(q.to(dtype=torch.int8), 4).to(torch.uint8)
    q_i4 = q_i8[:, 0::2] | (q_i8[:, 1::2] << 4)
    return q_i4


# Unpack the quantized int4 tensor (stored in uint8) into int32 tensor.
def unpack_i4(x: torch.Tensor):
    assert x.dtype == torch.uint8, 'The tensor to be unpacked should be stored in uint8'

    out_shape = list(x.shape)
    out_shape[-1] *= 2  # Each uint8 packs two numbers

    # Low 4 bits
    x0 = (x & 0x0f).to(torch.int8)
    x0[x0>=8] -= 16
    x0 = x0.view(-1, x0.shape[-1])

    # High 4 bits
    x1 = ((x & 0xf0) >> 4).to(torch.int8)
    x1[x1>=8] -= 16
    x1 = x1.view(-1, x1.shape[-1])

    out = torch.empty(out_shape, device=x.device, dtype=torch.int32)
    out = out.view(-1, out.shape[-1])
    # Interleaving
    out[:, 0::2] = x0
    out[:, 1::2] = x1

    return out.view(out_shape)

class ActQuantizer(torch.nn.Module):

    '''
        A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
        for the activations.
    '''

    def __init__(self):
        super(ActQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(1))
        self.register_buffer('zero', torch.zeros(1))
        self.bits = 16
        self.quant_format = "int"
        self.mx_block_size = 32
        self.mx_scale_bits = 8
        self.mx_shared_exp_method = "max"
        self.mx_round = "nearest"

    def free(self):
        self.zero = None
        self.scale = None

    def forward(self, x):
        x_dtype = x.dtype
        if self.bits == 16:
            return x
        if self.quant_format == "mxfp4":
            block_size = self.groupsize if self.groupsize and self.groupsize > 0 else self.mx_block_size
            return quantize_mxfp4(
                x,
                block_size=block_size,
                axis=-1,
                scale_bits=self.mx_scale_bits,
                shared_exp_method=self.mx_shared_exp_method,
                round_mode=self.mx_round,
            ).to(x_dtype)
        elif self.sym:
            return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
        return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)

    # Different from `forward`, this method returns quantized integers, scales (and zeros if asymmetric).
    def quantize(self, x):
        if self.sym:
            return sym_quant(x, self.scale, self.maxq)
        else:
            return asym_quant(x, self.scale, self.zero, self.maxq)

    def configure(
        self,
        bits,
        groupsize=-1,
        sym=False,
        clip_ratio=1.0,
        quant_format="int",
        mx_block_size=32,
        mx_scale_bits=8,
        mx_round="nearest",
    ):
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        self.quant_format = quant_format.lower()
        self.mx_block_size = mx_block_size
        self.mx_scale_bits = mx_scale_bits
        self.mx_round = mx_round
        assert self.clip_ratio <= 1 and self.clip_ratio > 0, 'Clip ratio should be in (0, 1]'
        if self.quant_format not in {"int", "mxfp4"}:
            raise ValueError(f"Unsupported quant_format={quant_format}")

    def find_params_per_token_groupwise(self, x):
        init_shape = x.shape
        reshaped_x = x.reshape(-1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize)

        xmax = torch.amax(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        xmin = torch.amin(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            self.scale[tmp] = 1
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x):
        if self.bits == 16:
            return
        if self.quant_format == "mxfp4":
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape

        if self.groupsize > 0:
            # group-wise per-token quantization
            self.find_params_per_token_groupwise(x)
            utils.cleanup_memory(verbos=False)
            return

        reshaped_x = x.reshape((-1, x.shape[-1]))

        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

            self.scale = self.scale.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            self.zero = self.zero.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)

class ActQuantWrapper(torch.nn.Module):
    '''
        This class is a wrapper for the activation quantization.
        We extract the FP features in the forward pass and quantize the rest using
        the self.quantizer object.
        If a rotation Q is provided, the weight matrix will be rotated,
        a pre-forward hook will be registerd to rotate the activation before quantization.
    '''

    def __init__(self, module:torch.nn.Linear):
        super(ActQuantWrapper, self).__init__()
        assert isinstance(module, torch.nn.Linear)
        self.module = module
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.register_buffer('had_K', torch.tensor(0))
        self._buffers['had_K'] = None
        self.K = 1
        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = 0
        self.fp32_had = False

    def extra_repr(self) -> str:
        str_ = f'Input Quantizer Bits: {self.quantizer.bits}'
        if self.quantizer.bits < 16:
            str_ += f' (Asymmetric Per-Token)' if not self.quantizer.sym else f' (Symmetric Per-Token)'

        str_ += f'\nOutput Quantizer Bits: {self.out_quantizer.bits}'
        if self.out_quantizer.bits < 16:
            str_ += f' (Asymmetric Per-Token)' if not self.out_quantizer.sym else f' (Symmetric Per-Token)'

        return str_

    def forward(self, x):
        x_dtype = x.dtype

        # Rotate, if needed
        if self.online_full_had:
            
            if self.fp32_had: # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(x_dtype)
            else: # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
            
        elif self.online_partial_had:
            # todo: implement this in QAttention to avoid reshaping!
            
            if self.fp32_had:
                x = x.float()
                
            init_shape = x.shape
            if self.K == 1:
                x = fast_hadamard_transform.hadamard_transform(x.reshape(-1, init_shape[-1]//self.had_dim, self.had_dim).transpose(1, 2),
                                                               scale=1/math.sqrt(init_shape[-1]//self.had_dim)).transpose(1, 2)
            else:
                x = (self.had_K.to(x.dtype) @ x.reshape(-1, init_shape[-1]//self.had_dim, self.had_dim)) / math.sqrt(init_shape[-1]//self.had_dim)
                
            if self.fp32_had:
                x = x.to(x_dtype)
            x = x.reshape(init_shape)

        if self.quantizer.bits < 16: #Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16: #Quantize the output, if needed
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x



class WeightQuantizer(torch.nn.Module):
    '''From GPTQ Repo'''

    def __init__(self, shape=1):
        super(WeightQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(shape))
        self.register_buffer('zero', torch.zeros(shape))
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
            self.maxq = torch.tensor(2**(bits-1)-1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def find_params(self, x):
        if self.bits == 16:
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

    # TODO: This should be better refactored into `forward`, which applies quantize and dequantize. A new method `quantize` should be added (if needed) to return the quantized integers and scales, like in ActQuantizer.
    def quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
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

    def enabled(self):
        if self.quant_format == "mxfp4":
            return True
        return self.maxq > 0

    def ready(self):
        if self.quant_format == "mxfp4":
            return True
        return torch.all(self.scale != 0)



def add_actquant(module, name='', layers=[torch.nn.Linear,
                                          ActQuantWrapper,
                                          transformers.models.falcon.modeling_falcon.FalconLinear]):
    if isinstance(module, ActQuantWrapper):
        return
    for attr in dir(module):
        tmp = getattr(module, attr)
        if type(tmp) in layers:
            setattr(module, attr, ActQuantWrapper(tmp))
        if type(tmp) == torch.nn.Sequential:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.Sequential(*replaced))
        if type(tmp) == torch.nn.ModuleList:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.ModuleList(replaced))
    for name1, child in module.named_children():
        add_actquant(child, name + '.' + name1 if name != '' else name1, layers)

def find_qlayers(module, layers=[torch.nn.Linear,
                                ActQuantWrapper], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_qlayers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res
