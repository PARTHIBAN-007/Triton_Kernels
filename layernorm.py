import torch
import triton
import triton.language as tl


def layernorm_naive(x, weight, bias=None, eps=1e-5):
    *dims, embed_dim = x.shape
    if len(dims)>1:
        x_reshaped = x.reshape(-1,embed_dim)
    else:
        x_reshaped = x

    mean = x_reshaped.mean(axis=-1, keepdim = True)
    var = x_reshaped.var(axis=-1, keepdim = True)

    norm = (x_reshaped - mean) / torch.sqrt(var + eps)

    out = norm * weight.reshape(1,-1)
    if bias is not None:
        out = out + bias.reshape(1, -1)

    if len(dims) > 1:
        out = out.reshape(*dims, embed_dim)
    return out


def calc_num_warps(block_size):
    num_warps = 4
    if block_size >= 2048:
        num_warps = 9
    if block_size >= 4096:
        num_warps = 16
    return num_warps

@triton.heuristics({"num_warps": lambda args: calc_num_warps(args["BLOCK_SIZE"])})
@triton.jit
def layernorm_kernel_forward(
    output_ptr,
    inv_var_ptr, 
    mean_ptr, 
    input_ptr,
    gamma_ptr,
    beta_ptr,
    input_row_stride,
    output_row_stride,
    eps: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    row = tl.load(input_ptr + row_idx * input_row_stride + col_offsets, mask = mask, other = 0.0).to(tl.float32)

    row_mean = tl.sum(row, axis = 0) / n_cols
    row_mean_centered = tl.where(mask, row - row_mean, 0.0)
    row_var = tl.sum(row_mean_centered * row_mean_centered, axis = 0) / n_cols
    inv_var = tl.rsqrt(row_var + eps)
    output = row_mean_centered * inv_var

    if gamma_ptr is not None:
        output = output * tl.load(gamma_ptr + col_offsets, mask = mask, other = 0.0).to(tl.float32)
    if beta_ptr is not None:
        output = output + tl.load(beta_ptr + col_offsets, mask = mask, other = 0.0).to(tl.float32)

    tl.store(output_ptr + row_idx * output_row_stride + col_offsets, output, mask = mask)

    if mean_ptr is not None and inv_var_ptr is not None:
        tl.store(mean_ptr + row_idx, row_mean)
        tl.store(inv_var_ptr + row_idx, inv_var)

@triton.jit
def layernorm_kernel_backward(
    x_ptr,
    gamma_ptr,
    mean_ptr,
    inv_var_ptr,
    dX_ptr,
    dGamma_ptr, 
    dB_ptr,
    dY_ptr,
    stride_x,
    stride_dx,
    stride_dy,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    block_idx = tl.program_id(0)

    rows = block_idx * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_SIZE)
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(x_ptr + rows[:, None] * stride_x + cols[None,:], mask = mask, other = 0.0).to(tl.float32)
    dy = tl.load(dY_ptr + rows[:, None] * stride_dy + cols[None, :], mask = mask, other = 0.0).to(tl.float32)
    row_mean = tl.load(mean_ptr + rows, mask = row_mask, other = 0.0)[:, None]
    row_inv_std = tl.load(inv_var_ptr + rows, mask = row_mask, other = 0.0)[:, None]

    if gamma_ptr is not None:
        gamma = tl.load(gamma_ptr + cols, mask = col_mask, other = 0.0).to(tl.float32)
    else:
        gamma = 1.0

    x_hat = (x - row_mean) * row_inv_std
    wdy = gamma * dy
    mean1 = tl.sum(x_hat * wdy , axis = 1)[:, None] / n_cols
    mean2 = tl.sum(wdy, axis = 1)[:, None] / n_cols
    dx = row_inv_std * (wdy - (x_hat * mean1 + mean2))

    tl.store(dX_ptr + rows[:, None] * stride_dx + cols[None, :], dx, mask = mask)

    if dGamma_ptr is not None:
        tl.store(dGamma_ptr + block_idx * n_cols + cols, tl.sum(dy * x_hat, axis = 0), mask = col_mask)
    if dB_ptr is not None:
        tl.store(dB_ptr + block_idx * n_cols + cols, tl.sum(dy, axis = 0), mask = col_mask)


def _rows_per_block(block_size):
    return max(1,8192//block_size)

def fused_layernorm_forward(x, gamma = None, beta = None, eps = 1e-5, training = True):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (n_rows, )

    y = torch.empty_like(x)
    inv_var = torch.empty(n_rows, dtype = torch.float32, device=x.device) if training else None
    mean = torch.empty(n_rows, dtype = torch.float32, device = x.device) if training else None


    layernorm_kernel_forward[grid](
        y, inv_var, mean, x, gamma, beta,
        x.stride(0), y.stride(0),
        eps, n_cols, BLOCK_SIZE
    )
    if training:
        return y, mean, inv_var
    return y

def fused_layernorm_backward(x, mean, inv_var, dy, gamma = None, beta = None):
    n_rows, n_cols = dy.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    ROWS_PER_BLOCK = _rows_per_block(BLOCK_SIZE)
    n_blocks = triton.cdiv(n_rows, ROWS_PER_BLOCK)
    grid = (n_blocks, )

    gamma_dtype = gamma.dtype if gamma is not None else None
    beta_dtype = beta.dtype if beta is not None else None

    dx = torch.empty_like(dy)
    dgamma_blocks = torch.empty((n_blocks, n_cols), dtype = torch.float32, device  = dy.device) if gamma is not None else None
    dbeta_blocks = torch.empty_like((n_blocks, n_cols), dtype = torch.float32, device= dy.device) if beta is not None else None

    layernorm_kernel_backward[grid](
        x, gamma, mean, inv_var, dx, dgamma_blocks, dbeta_blocks. dy,
        x.stride(0), dx.stride(0), dy.stride(0), n_rows, n_cols, BLOCK_SIZE, ROWS_PER_BLOCK 
    )
    dgamma = dgamma_blocks.sum(0).astype(gamma_dtype, copy = False) if gamma is not None else None
    dbeta = dbeta.sum(0).astype(beta_dtype, copy = False) if beta is not None else None

    return dx, dgamma,dbeta


