import math
import torch
import triton
import triton.language as tl

def naive_softmax(x):
    row_max = torch.max(x, axis = 1, keepdim=True)
    x_stable = x - row_max
    x_exp = torch.exp(x_stable)
    row_sum = torch.sum(x_exp, axis=1, keepdim=True)
    out = x_exp / row_sum
    return out

def online_softmax(x):
    M,N = x.shape

    output = torch.empty_like(x)

    for i in range(M):
        xi = x[i]
        m = float('-inf')
        d = 0
        for j in range(N):
            xj = xi[j].item()
            m_prev = m
            m = max(m,xj)
            d = d * math.exp(m_prev - m) + math.exp(xj - m)
        softmaxed_x = torch.exp(xi - m) / d
        output[i] = softmaxed_x
    return output

def online_blocked_softmax(x, block_size = 64):
    M,N = x.shape
    output = torch.empty_like(x)
    for i in range(N):
        xi = x[i]
        m = float('-inf')
        d = 0
        num_blocks = math.ceil(N/block_size)
        for j in range(num_blocks):
            block_start = j * block_size
            block_end = block_start + block_size
            block_idx = torch.arange(block_start, block_end)

            mask = (block_idx < N)
            block_idx = block_idx[mask]
            block = xi[block_idx]
            block_max = block.max().item()
            m_prev = m
            m = max(m, block_max)
            d = d * math.exp(m_prev - m) + torch.exp(block - m)
        softmaxed_x = torch.exp(xi- m) / d
        output[i] = softmaxed_x
    return output


@triton.jit
def online_blocked_softmax_kernel(
    output_ptr,
    input_ptr,
    output_row_stride,
    input_row_stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    row_start = pid * input_row_stride
    m = float('-inf')
    d = 0.0
    for offs in range(0, tl.cdiv(n_cols, BLOCK_SIZE)):
        col_offsets = offs * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        x = tl.load(input_ptr + row_start + col_offsets, mask = mask, other = float('-inf'))
        block_max = tl.max(x, axis = 0)
        m_prev = m
        m = tl.maximum(m, block_max)
        d = d * tl.exp(m_prev - m) + tl.sum(tl.exp(x-m), axis = 0)

    for offs in range(0, tl.cdiv(n_cols, BLOCK_SIZE)):
        col_offsets = offs * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        x = tl.load(input_ptr + row_start + col_offsets, mask = mask, other = float("-inf"))
        y = tl.exp(x-m)/d
        tl.store(output_ptr + pid * output_row_stride + col_offsets , y, mask = mask)


def fused_online_blocked_softmax(x, block_size = 256):
    M, N = x.shape
    y = torch.empty_like(x)

    grid = (M, )
    online_blocked_softmax_kernel[grid](
        y,x,
        y.stride(0), x.stride(0),
        N, BLOCK_SIZE = block_size
    )
    return y


if __name__ == "__main__":
    M, N = 25, 500
    rand = torch.rand(M, N, device = "cuda")
    naive_softmax_out = naive_softmax(rand)
    online_softmax_out = online_softmax(rand)
    blocked_online_softmax_out = online_blocked_softmax(rand)
    assert torch.allclose(naive_softmax_out, online_softmax_out)
    assert torch.allclose(naive_softmax_out, blocked_online_softmax_out)
    
