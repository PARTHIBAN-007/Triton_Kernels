import math

import torch
import triton
import triton.language as tl

def vector_add_pseudocode(a,b,output,grid):
    PIDS = torch.arange(grid[0])
    a_ptr = 0
    b_ptr = 0
    output_ptr = 0

    for pid in PIDS:
        a_ptr_offset = a_ptr + pid
        b_ptr_offset = b_ptr + pid
        output_ptr_offset = output_ptr + pid

        output[output_ptr_offset] = a[a_ptr_offset] + b[b_ptr_offset]


def vector_add_pseudocode_wrapper(a,b):
    n_elements = len(a)
    grid = (n_elements, )
    output = torch.empty_like(a)

    vector_add_pseudocode(a,b,output,grid)
    return output

@triton.jit
def vector_add(a_ptr,b_ptr,output_ptr):
    pid = tl.program_id(axis=0)

    a_ptr_offset = a_ptr + pid
    b_ptr_offset = b_ptr + pid
    output_ptr_offset = output_ptr + pid

    a = tl.load(a_ptr_offset)
    b = tl.load(b_ptr_offset)

    output = a + b

    tl.store(output_ptr_offset,output)

def vector_add_wrapper(a,b):
    output = torch.empty_like(a)
    n_elements = len(a)
    grid = (n_elements,)

    vector_add[grid](a,b,output)

    return output


def blocked_vector_add_pseudocode(a,b,output,grid, n_elements, BLOCK_SIZE):
    PIDS = torch.arange(grid[0])
    a_ptr = 0
    b_ptr = 0
    output_ptr = 0

    for pid in PIDS:
        block_start = pid * BLOCK_SIZE
        block_indexes = block_start + torch.arange(BLOCK_SIZE)
        mask = (block_indexes < n_elements)
        block_indexes = block_indexes[mask]
        a_ptr_offset = a_ptr + block_indexes
        b_ptr_offset = b_ptr + block_indexes
        output_ptr_offset = output_ptr + block_indexes

        output_ptr[output_ptr_offset] = a[a_ptr_offset] + b[b_ptr_offset]


def blocked_vector_add_pseudocode_wrapper(a,b):
    BLOCK_SIZE = 1024
    n_elements = len(a)
    grid = (math.ceil(n_elements/BLOCK_SIZE),)
    output = torch.empty_like(a)
    blocked_vector_add_pseudocode(a,b, output, grid, n_elements, BLOCK_SIZE)
    return output

@triton.jit
def blocked_vector_add(a_ptr, b_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis = 0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0,BLOCK_SIZE)
    mask = (offsets < n_elements)
    a = tl.load(a_ptr + offsets, mask = mask)
    b = tl.load(b_ptr + offsets, mask = mask)

    output = a + b
    tl.store(output_ptr + offsets , output, mask = mask)

def blocked_vector_add_wrapper(a,b):
    output = torch.empty_like(a)
    n_elements = len(a)
    grid = lambda args: (triton.cdiv(n_elements, args['BLOCK_SIZE']),)

    blocked_vector_add[grid](a, b, output, n_elements, BLOCK_SIZe = 1024)
    return output

if __name__ == "__main__":
    a = torch.randn(1000).to("cuda")
    b = torch.randn(1000).to("cuda")

    print("Vector Addition")
    pseudo_output = vector_add_pseudocode_wrapper(a,b)
    triton_output = vector_add_wrapper(a,b)

    torch_output = a + b

    assert torch.allclose(pseudo_output, triton_output)
    assert torch.allclose(triton_output,torch_output)
    print("Triton Matches Torch")


    print("Blocked Vector Addition")

    psuedo_output = blocked_vector_add_pseudocode_wrapper(a,b)
    triton_output = blocked_vector_add_wrapper(a,b)
    torch_output = a + b

    assert torch.allclose(psuedo_output, triton_output)
    assert torch.allclose(triton_output, torch_output)
    print("Triton Matches Torch")
