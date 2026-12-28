import os
import torch
import triton
import triton.language as tl

@triton.jit
def embedding_forward_kernel(
    embeddings_ptr,
    indices_ptr,
    output_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    start_m = pid_m * BLOCK_SIZE_M
    offsets_m = start_m + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offsets_m < n_elements
    indices = tl.load(indices_ptr + offsets_m, mask = mask_m, other = 0)

    start_n = pid_n * BLOCK_SIZE_N
    offsets_n = start_n + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offsets_n < embedding_dim

    combined_mask = mask_m[:, None] & mask_n[None,:]
    embedding_offsets = indices[:, None] * embedding_dim + offsets_n[None, :]
    embeddings = tl.load(embeddings_ptr + embedding_offsets, mask = combined_mask, other = 0.0)
    output_offsets = offsets_m[:, None] * embedding_dim + offsets_n[None,:]
    tl.store(output_ptr + output_offsets , embeddings, mask = combined_mask)

@triton.jit
def embedding_backward_kernel(
    grad_output_ptr,
    grad_weight_ptr,
    indices_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    start_m = pid_m * BLOCK_SIZE_M
    offsets_m = start_m + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offsets_m < n_elements
    indices = tl.load(indices_ptr + offsets_m, mask = mask_m, other = 0)

    start_n = pid_n * BLOCK_SIZE_N
    offsets_n = start_n + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offsets_n < embedding_dim

    grad_output = tl.load(
        grad_output_ptr + offsets_m[:,None] * embedding_dim + offsets_n[None,:],
        mask = mask_m[:, None] & mask_n[None,:],
        other = 0.0
    )
    grad_weight_offsets = indices[:, None] * embedding_dim + offsets_n[None,:]

    tl.atomic_add(
        grad_weight_ptr + grad_weight_offsets,
        grad_output,
        mask = mask_m[:, None] & mask_n[None,:],
    )

def fused_embedding_forward(embeddings, indices):
    original_indices_shape = indices.shape
    indices = indices.reshape(-1)
    embeddings = torch.utils.dlpack.from_dlpack(embeddings)
    indices = torch.utils.dlpack.from_dlpack(indices)

    if not embeddings.is_contiguous():
        embeddings = embeddings.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()


    output = torch.empty(indices.shape[0], embeddings.shape[0], device= indices.device, dtype = embeddings.dtype)

    n_elements = indices.shape[0]
    embed_dim = embeddings.shape[1]

    BLOCK_SIZE_M = triton.next_power_of_2(min(128,embed_dim))
    BLOCK_SIZE_N = triton.next_power_of_2(min(128,embed_dim))

    grid = (
        triton.cdiv(n_elements, BLOCK_SIZE_M),
        triton.cdiv(embed_dim, BLOCK_SIZE_N)
    )

    embedding_forward_kernel[grid](
        embeddings_ptr = embeddings,
        indices_ptr = indices,
        output_ptr = output,
        n_elements = n_elements,
        embeding_dim = embed_dim,
        BLOCK_SIZE_M = BLOCK_SIZE_M,
        BLOCK_SIZE_N = BLOCK_SIZE_N
    )

    output = output.contiguous()

    return output.reshape(*original_indices_shape,-1)

def fused_embedding_backward(grad_output, embeddings, indices):
    indices = indices.reshape(-1)

    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    if not embeddings.is_contiguous():
        embeddings = embeddings.is_contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()

    grad_weight =  torch.zeros_like(embeddings)

    n_elements = indices.shape[0]
    embed_dim = embeddings.shape[1]

    BLOCK_SIZE_M = triton.next_power_of_2(min(128,embed_dim))
    BLOCK_SIZE_N = triton.next_power_of_2(min(128, embed_dim))

    grid = (triton.cdiv(n_elements, BLOCK_SIZE_M), triton.cdiv(embed_dim, BLOCK_SIZE_N))

    embedding_backward_kernel[grid](
        grad_output,
        grad_weight,
        indices,
        n_elements,
        embedding_dim = embed_dim,
        BLOCK_SIZE_M = BLOCK_SIZE_M,
        BLOCK_SIZE_N = BLOCK_SIZE_N
    )

    return grad_weight