import torch
import triton
import triton.language as tl

def naive_softmax(x):
    row_max = torch.max(x, axis = -1, keepdim =True).values
    x_stable = x - row_max
    x_exp = torch.exp(x_stable)
    row_sum = torch.sum(x_exp, axis = 1, keepdim =  True)
    out = x_exp / row_sum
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
def softmax_kernel_forward(
    input_ptr,
    input_row_stride,
    output_ptr,
    output_row_stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols

    row = tl.load(input_ptrs, mask=mask, other = float("-inf"))

    row_minus_max = row - tl.max(row, axis = 0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis = 0)
    softmax_output = (numerator / denominator).to(output_ptr.dtype.element_ty)
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask = mask)

def fused_softmax_forward(x):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    y = torch.empty_like(x)
    row_stride = x.stride(0)

    grid = (n_rows,)
    softmax_kernel_forward[grid](
        x,
        row_stride,
        y,
        row_stride,
        n_cols,
        BLOCK_SIZE        
    )

    return y

