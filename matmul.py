import torch
import triton
import triton.language as tl

def naive_matmul_pseudo(A, B):
    M, K = A.shape
    K, N = B.shape
    C = torch.zeros(M,N)

    def dot(v1, v2):
        accum = 0
        for p,q in zip(v1,v2):
            accum += p*q
        return accum
    
    num_pids = list(range(M*N))
    for i in num_pids:
        m = i// M
        n = i % N
        c[m,n] = dot(A[m,:], B[:,n])
    return C

def blocked_matmul_pseudo(A, B, BLOCK_SIZE_M, BLOCK_SIZE_N):
    M, K = A.shape
    K, N = B.shape
    C = torch.zeros(M, N)

    assert M % BLOCK_SIZE_M == 0 
    assert N % BLOCK_SIZE_N == 0

    num_block_rows = M // BLOCK_SIZE_M
    num_block_cols = N // BLOCK_SIZE_N

    num_pids = list(range(num_block_rows * num_block_cols))
    for i in num_pids:
        block_m = i // num_block_cols
        block_n = i % num_block_cols

        m = block_m * BLOCK_SIZE_N
        n = block_n * BLOCK_SIZE_N

        block_A = A[m:m+BLOCK_SIZE_M, :]
        block_B = B[:, n:n+BLOCK_SIZE_N]

        C[m:m+BLOCK_SIZE_M, n:n+BLOCK_SIZE_N] = naive_matmul_pseudo(block_A, block_B)

    return C

def grouped_matmul_pseudo(A, B, BLOCK_SIZE_M, BlOCK_SIZE_N, GROUP_SIZE):
    M, K = A.shape
    K, N = B.shape
    C = torch.zeros(M,N)

    assert M % BLOCK_SIZE_M == 0
    assert N % BLOCK_SIZE_M == 0
    assert (BlOCK_SIZE_N % GROUP_SIZE == 0) and (BlOCK_SIZE_N % GROUP_SIZE == 0)

    num_block_rows = M // BLOCK_SIZE_M
    num_block_cols = N // BlOCK_SIZE_N

    num_pids = list(range(num_block_cols ( num_block_rows)))

    for i in num_pids:
        num_pid_in_group = GROUP_SIZE * num_block_cols
        group_id = i // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE
        group_size_m = min(num_block_rows - first_pid_m ,GROUP_SIZE)
        where_in_group = i % num_pid_in_group
        which_row = where_in_group % group_size_m
        pid_m = first_pid_m + which_row
        where_in_group = i % num_pid_in_group
        pid_n = where_in_group // group_size_m

        m = pid_m * BLOCK_SIZE_M
        n = pid_n * BLOCK_SIZE_M

        block_a = A[m:m+BLOCK_SIZE_M, :]
        block_b = B[:, n:n+BlOCK_SIZE_N] 

        C[m:m+BLOCK_SIZE_M,n:n+BlOCK_SIZE_N] = naive_matmul_pseudo(block_a, block_b)

    return C

@triton.jit
def naive_matmul_kernel(A_ptr, B_ptr, C_ptr,
                         M, N, K,
                        stride_am, stride_ak, stride_bk,
                        stride_bn, stride_cm, stride_cn):
    pid = tl.program_id(axis=0)

    m = pid // N
    n = pid % N

    if (m>=M) or (n>=N):
        return

    acc = 0.0
    for k in range(0,K):
        a_val = tl.load(A_ptr + m * stride_am + k * stride_ak )
        b_val = tl.load(B_ptr + k * stride_bk + n * stride_bn)
        acc += a_val + b_val

    tl.store(C_ptr + m * stride_cm + n * stride_cn, acc)

def naive_matmul(A,B):
    M, K = A.shape
    K, N = B.shape

    C = torch.zeros((M,N), device=A.device, dtype=A.dtype)

    grid = (M*N,)

    naive_matmul_kernel(A,B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(0), C.stride(0), C.stride(1))

    return C

@triton.jit
def blocked_matmul_kernel(A_ptr, B_ptr, C_ptr,
                         M, N, K,
                        stride_am, stride_ak, stride_bk,
                        stride_bn, stride_cm, stride_cn,
                        BLOCK_SIZE_M: tl.constexpr, 
                            BLOCK_SIZE_N: tl.constexpr, 
                            BLOCK_SIZE_K: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_block_cols = tl.cdiv(N, BLOCK_SIZE_N)
    block_m = pid // num_block_cols
    block_n = pid % num_block_cols

    offs_m = block_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = block_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)

        b_mask = (offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        accumulator += tl.dot(a, b)

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(A_ptr.dtype.element_ty)

    c_offsets = stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(C_ptr + c_offsets, c, mask=c_mask)


def blocked_matmul(a, b):
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']) * triton.cdiv(N, meta['BLOCK_SIZE_N']),)
    blocked_matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
        )
    return c


@triton.jit
def grouped_matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, 
    BLOCK_SIZE_N: tl.constexpr, 
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    DTYPE_FLAG: tl.constexpr 
):

    pid = tl.program_id(axis=0)
    
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b_mask = (offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk


    c = accumulator.to(A_ptr.dtype.element_ty)
    c_offsets = stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(C_ptr + c_offsets, c, mask=c_mask)
    


    
        
    
