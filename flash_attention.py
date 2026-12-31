import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner(
    O_block,
    l_i,
    m_i,
    Q_block,
    K_block_ptr,
    V_block_ptr,
    attn_mask_ptr,
    block_index_q,
    BLOCK_SIZE_Q,
    BLOCK_SIZE_KV,
    PASS_TYPE: tl.constexpr,
    offs_q: tl.constexpr,
    offs_kv: tl.constexpr,
    SEQ_LEN,
    USE_CUSTOM_MASK: tl.constexpr,
    BROADCAST_MASK_HEAD: tl.constexpr,
    stride_mask_batch,
    stride_mask_head,
    stride_mask_q,
    stride_mask_kv,
    index_batch,
    index_head
):
    if PASS_TYPE == 0:
        lo, hi = 0, block_index_q * BLOCK_SIZE_Q
    elif PASS_TYPE == 1:
        lo, hi = block_index_q * BLOCK_SIZE_Q, (block_index_q + 1) * BLOCK_SIZE_Q
        lo = tl.multiple_of(lo, BLOCK_SIZE_Q)
    else:
        lo, hi = 0, SEQ_LEN

    K_block_ptr = tl.advance(K_block_ptr, (0,lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    for start_kv in range(lo,hi, BLOCK_SIZE_KV):
        start_kv = tl.multiple_of(start_kv, BLOCK_SIZE_KV)
        kv_indices = start_kv + offs_kv
        kv_padding_mask = kv_indices < SEQ_LEN

        K_block = tl.load(K_block_ptr, boundary_check = (1,), padding_option = "zero")
        V_block = tl.load(V_block_ptr, boundary_check = (0,), padding_option = "zero")

        QK_block = tl.dot(Q_block, K_block)

        if PASS_TYPE == 1:
            causal_mask = offs_q[:, None] >= kv_indices[None, :]
            mask = causal_mask & kv_padding_mask[None, :]
            QK_block += tl.where(mask, 0, float("-inf"))
        else:
            QK_block += tl.where(kv_padding_mask[None, :], 0, float('-inf'))

        if USE_CUSTOM_MASK:
            mask_offset = (
                index_batch * stride_mask_batch +
                (0 if BROADCAST_MASK_HEAD else index_head) * stride_mask_head +
                offs_q[:, None] * stride_mask_q +
                kv_indices[None, :] * stride_mask_kv
            )

            custom_mask = tl.load(attn_mask_ptr + mask_offset, mask = (offs_q[:, None] < SEQ_LEN) & (kv_indices[None, :] < SEQ_LEN), other = False)
            QK_block += tl.where(custom_mask, 0, float('-inf'))

        m_ij = tl.maximum(m_i, tl.max(QK_block,1))
        QK_block -= m_ij[:, None]

        P_block = tl.math.exp2(QK_block)
        l_ij = tl.sum(P_block, 1)
        alpha = tl.math.exp2(m_i - m_ij)

        l_i = l_i * alpha + l_ij
        O_block = O_block * alpha[:, None]
        O_block = tl.dot(P_block, V_block, acc = O_block)

        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_SIZE_KV, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_SIZE_KV))

    return O_block, l_i, m_i


@triton.jit
def _attn_fwd(
    Q, K, V, 
    attn_mask,
    softmax_scale: tl.constexpr,
    M, O,
    stride_Q_batch, stride_Q_head, stride_Q_seq, stride_Q_dim,
    stride_K_batch, stride_K_head, stride_K_seq, stride_K_dim,
    stride_V_batch, stride_V_head, stride_V_seq, stride_V_dim,
    stride_O_batch, stride_O_head, stride_O_seq, stride_O_dim,
    stride_mask_batch, stride_mask_head, 
    stride_mask_q, stride_mask_kv,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    SEQ_LEN,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_KV: tl.constexpr,
    ATTN_MODE: tl.constexpr,
    USE_CUSTOM_MASK: tl.constexpr,
    BROADCAST_MASK_HEAD: tl.constexpr
):
    INV_L2: tl.constexpr = 1.442695040888
    block_index_q = tl.program_id(0)

    if USE_CUSTOM_MASK:
        attn_mask = tl.cast(attn_mask, tl.pointer_type(tl.int1))

    index_batch_head = tl.program_id(1)
    index_batch = index_batch_head // NUM_HEADS
    index_head = index_batch_head % NUM_HEADS

    group_size = NUM_HEADS // NUM_KV_HEADS
    index_kv_head = index_head // group_size

    q_offset = index_batch.to(tl.int64) * stride_Q_batch + index_head.to(tl.int64) * stride_Q_head
    kv_offset = index_batch.to(tl.int64) * stride_K_batch + index_kv_head.to(tl.int64) * stride_K_head
    v_offset = index_batch.to(tl.int64) * stride_V_batch + index_kv_head.to(tl.int64) * stride_V_head
    o_offset = index_batch.to(tl.int64) * stride_O_batch + index_head.to(tl.int64) * stride_O_head

    Q_block_ptr = tl.make_block_ptr(
        base = Q + q_offset,
        shape = (SEQ_LEN, HEAD_DIM), 
        strides = (stride_Q_seq, stride_Q_dim),
        offsets = (block_index_q *  BLOCK_SIZE_Q, 0),
        block_shape = (BLOCK_SIZE_Q, HEAD_DIM),
        order = (1,0)
    )

    V_block_ptr = tl.make_block_ptr(
        base = V + v_offset,
        shape = (SEQ_LEN, HEAD_DIM), 
        strides = (stride_V_seq, stride_V_dim),
        offsets = (0 , 0),
        block_shape = (BLOCK_SIZE_KV, HEAD_DIM),
        order = (1,0)
    )

    K_block_ptr = tl.make_block_ptr(
        base = K + kv_offset,
        shape = (HEAD_DIM, SEQ_LEN), 
        strides = (stride_K_dim, stride_K_seq),
        offsets = (0, 0),
        block_shape = (HEAD_DIM, BLOCK_SIZE_KV),
        order = (0, 1)
    )

    O_block_ptr = tl.make_block_ptr(
        base = O + o_offset,
        shape = (SEQ_LEN, HEAD_DIM), 
        strides = (stride_O_seq, stride_O_dim),
        offsets = (block_index_q *  BLOCK_SIZE_Q, 0),
        block_shape = (BLOCK_SIZE_Q, HEAD_DIM),
        order = (1,0)
    )

    offs_q = block_index_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    offs_kv = tl.arange(0, BLOCK_SIZE_KV)
    m_i = tl.full(shape = [BLOCK_SIZE_Q], value = float('-inf'), dtype = tl.float32)
    l_i = tl.full(shape = [BLOCK_SIZE_Q], value = 1.0, dtype = tl.float32)
    O_block = tl.zeros([BLOCK_SIZE_Q, HEAD_DIM], dtype = tl.float32)
    Q_block = tl.load(Q_block_ptr, boundary_check = (0, ) , padding_option = "zero")
    Q_block *= softmax_scale
    Q_block = Q_block.to(tl.float32)

    pass_type = 0 if ATTN_MODE==1 else 2
    O_block, l_i, m_i = _attn_fwd_inner(
        O_block,
        l_i,
        m_i,
        Q_block,
        K_block_ptr,
        V_block_ptr,
        attn_mask,
        block_index_q,
        BLOCK_SIZE_Q,
        BLOCK_SIZE_KV,
        pass_type,
        offs_q,
        offs_kv,
        SEQ_LEN,
        USE_CUSTOM_MASK,
        BROADCAST_MASK_HEAD,
        stride_mask_batch,
        stride_mask_head,
        stride_mask_q,
        stride_mask_kv,
        index_batch,
        index_head
    )

    if ATTN_MODE == 1:
        O_block, l_i, m_i = _attn_fwd_inner(
                O_block,
                l_i,
                m_i,
                Q_block,
                K_block_ptr,
                V_block_ptr,
                attn_mask,
                block_index_q,
                BLOCK_SIZE_Q,
                BLOCK_SIZE_KV,
                1,
                offs_q,
                offs_kv,
                SEQ_LEN,
                USE_CUSTOM_MASK,
                BROADCAST_MASK_HEAD,
                stride_mask_batch,
                stride_mask_head,
                stride_mask_q,
                stride_mask_kv,
                index_batch,
                index_head
            )

    m_i += tl.math.log2(l_i)
    O_block = O_block / (l_i[:, None] + 1e-6)
    m_ptrs = M + index_batch_head * SEQ_LEN + offs_q
    q_padding_mask = offs_q < SEQ_LEN
    tl.store(m_ptrs, m_i, mask = q_padding_mask)

    tl.store(O_block_ptr, O_block.to(O.type.element_ty), boundary_check = (0,))

@triton.git
def attn_backward_preprocess(
    O_ptr,
    dO_ptr,
    D_ptr,
    stride_O_batch, stride_O_heads, stride_O_len, stride_O_embed,
    stride_dO_batch, stride_dO_heads, stride_dO_len, stride_dO_embed,
    stride_D_head, NUM_HEADS, SEQ_LEN, EMBED_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    index_batch_head = tl.program_id(1)

    row_offsets = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_offsets = tl.arange(0, EMBED_DIM)
    mask = row_offsets < SEQ_LEN

    index_batch = index_batch_head // NUM_HEADS
    index_head = index_batch_head % NUM_HEADS
    O_ptr += index_batch * stride_O_batch + index_head * stride_O_heads
    O_offsets = row_offsets[:, None] * stride_O_len + col_offsets[None, :] * stride_O_embed
    O = tl.load(O_ptr + O_offsets, mask = mask[:, None], other = 0.0)
    dO_ptr += index_batch_head * stride_dO_heads
    dO_offsets = row_offsets[:, None] * stride_dO_len + col_offsets[None, :]
    dO = tl.load(dO_ptr + dO_offsets, mask = mask[:, None], other = 0.0)

    delta = tl.sum(dO.to(tl.float32) * O.to(tl.float32), axis = 1)
    D_ptr += index_batch_head * stride_D_head
    tl.store(D_ptr + row_offsets, delta, mask = mask)


@triton.jit
def _attn_bwd_dk_dv(
    K, V, dK, dV,
    Q_ptr, dO_ptr, M_ptr, D_ptr,
    stride_len, stride_embed, SEQ_LEN,
    HEAD_DIM: tl.constexpr, 
    BLOCK_SIZE_ROW: tl.constexpr, 
    BLOCK_SIZE_COL: tl.constexpr,
    start_row, start_col,
    num_steps,
    ln2,
    MASK: tl.constexpr
):
    offsets_row = start_row + tl.arange(0, BLOCK_SIZE_ROW)
    offsets_col = start_col + tl.arange(0, BLOCK_SIZE_COL)
    offsets_embed = tl.arange(0, HEAD_DIM)

    Q_T_offsets = offsets_embed[:, None] * stride_embed + offsets_row[None, :] * stride_len
    dO_offsets = offsets_row[:, None] * stride_len + offsets_embed[None, :] * stride_embed

    for _ in range(num_steps):
        mask_Q = offsets_row < SEQ_LEN
        Q_T_block = tl.load(Q_ptr + Q_T_offsets, mask = mask_Q[None, :], other = 0.0)
        M_block = tl.load(M_ptr + offsets_row, mask = mask_Q[:, None], other = 0.0)
        dO_block = tl.load(dO_ptr + dO_offsets, mask = mask_Q[:, None], other= 0.0)
        D_block = tl.load(D_ptr + offsets_row, mask = mask_Q, other = 0.0)

        S_T_block = tl.dot(K, Q_T_block)
        P_T_block = tl.math.exp2(S_T_block - M_block[None, :])

        if MASK:
            mask_block = (offsets_col[:, None] <= offsets_row[None, :])
            P_T_block = tl.where(mask_block, P_T_block, 0.0)

        dV = tl.dot(P_T_block, dO_block, acc= dV)
        dP_T_block = tl.dot(V, tl.trans(dO_block))
        dS_T_block = P_T_block * (dP_T_block - D_block[None, :]) * ln2
        dk = tl.dot(dS_T_block, tl.trans(Q_T_block), acc=dk)

        offsets_row += BLOCK_SIZE_ROW 
        Q_ptr += BLOCK_SIZE_ROW * stride_len
        dO_ptr += BLOCK_SIZE_ROW * stride_len
    return dk, dV

@triton.jit
def _attn_bwd_dq(
    dQ, Q, dO, M, K_ptr, V_ptr, D_ptr, stride_len, stride_embed, 
    SEQ_LEN,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE_ROW: tl.constexpr,
    BLOCK_SIZE_COL: tl.constexpr,
    start_row,
    start_col,
    num_steps,
    ln2: tl.constexpr,
    MASK: tl.constexpr,
):
    offsets_row = start_row + tl.arange(0, BLOCK_SIZE_ROW)
    offsets_col = start_col + tl.arange(0, BLOCK_SIZE_COL)
    offsets_embed = tl.arange(0, HEAD_DIM)
    K_V_T_offsets = offsets_embed[:, None] * stride_embed + offsets_col[None, :] * stride_len
    D_block = tl.load(D_ptr + offsets_row, mask = offsets_row < SEQ_LEN, other =0.0)

    for _ in range(num_steps):
        mask_kv = offsets_col < SEQ_LEN
        K_T_block = tl.load(K_ptr + K_V_T_offsets, mask = mask_kv[None, :], other = 0.0)
        V_T_block = tl.load(V_ptr + K_V_T_offsets, mask = mask_kv[None, :], other = 0.0)

        S = tl.dot(Q, K_T_block)
        P = tl.exp2(S - M)

        if MASK:
            mask = offsets_row[:, None] >= offsets_col[None, :]
            P = tl.where(mask, P, 0.0)

        dP = tl.dot(dO,V_T_block)
        dS = p * (dP - D_block[:, None]) * ln2
        dQ = tl.dot(dS, tl.trans(K_T_block), acc = dQ)

        offsets_col += BLOCK_SIZE_COL
        K_ptr += BLOCK_SIZE_COL * stride_len
        V_ptr += BLOCK_SIZE_COL * stride_len
    return dQ

@triton.jit
def _attn_bwd(
    Q_ptr, K_ptr, V_ptr,
    dO_ptr, dQ_ptr, dK_ptr, dV_ptr,
    M_ptr, D_ptr, softmax_scale,
    stride_batch, stride_head, stride_len, stride_embed,
    stride_k_batch, stride_k_head, stride_k_len, stride_k_embed,
    NUM_HEADS, SEQ_LEN,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE_MICRO: tl.constexpr,
    BLOCK_SIZE_MACRO: tl.constexpr,
    CAUSAL: tl.constexpr
):
    ln2: tl.constexpr = 0.693147182464
    rln2: tl.constexpr = 1.442695040888

    pid = tl.program_id(0)
    index_batch_head = tl.program_id(1)
    offsets_embed = tl.arange(0, HEAD_DIM)
    idx_batch = index_batch_head // NUM_HEADS
    idx_head = index_batch_head % NUM_HEADS

    offset_batch_head_4d = idx_batch * stride_batch + idx_head * stride_head
    offset_batch_head_4d_kv = idx_batch * stride_k_batch + idx_head * stride_k_head
    offset_batch_head_3d = index_batch_head * SEQ_LEN

    Q_ptr += offset_batch_head_4d
    K_ptr += offset_batch_head_4d_kv
    V_ptr += offset_batch_head_4d_kv
    dO_ptr += offset_batch_head_4d
    dQ_ptr += offset_batch_head_4d
    dK_ptr += offset_batch_head_4d_kv
    dV_ptr += offset_batch_head_4d_kv
    M_ptr += offset_batch_head_3d
    D_ptr += offset_batch_head_3d

    BLOCK_SIZE_ROW_1: tl.constexpr = BLOCK_SIZE_MICRO
    BLOCK_SIZE_COL_1: tl.constexpr = BLOCK_SIZE_MACRO

    if CAUSAL == 1:
        start_col = pid * BLOCK_SIZE_COL_1
        start_row = start_col
        num_steps = BLOCK_SIZE_COL_1 // BLOCK_SIZE_ROW_1
    else:
        start_row = 0
        start_col = pid * BLOCK_SIZE_COL_1
        num_steps = tl.cdiv(SEQ_LEN, BLOCK_SIZE_ROW_1)

    offsets_col_1 = start_col + tl.arange(0, BLOCK_SIZE_COL_1)
    KV_offsets = offsets_col_1[:, None] * stride_k_len + offsets_embed[None, :] * stride_k_embed
    KV_mask = (offsets_col_1 < SEQ_LEN)

    K = tl.load(K_ptr + KV_offsets, mask = KV_mask[:, None], other = 0.0)
    V = tl.load(V_ptr + KV_offsets, mask = KV_mask[:, None], other = 0.0)

    K *= softmax_scale * rln2
    dK_block = tl.zeros([BLOCK_SIZE_COL_1, HEAD_DIM], dtype = tl.float32)
    dV_block = tl.zeros([BLOCK_SIZE_COL_1, HEAD_DIM], dtype = tl.float32)

    dK_block, dV_block = _attn_bwd_dk_dv(
        K, V, dK_block, dV_block,
        Q_ptr, dO_ptr, M_ptr,D_ptr,
        stride_len, stride_embed,
        SEQ_LEN, HEAD_DIM,
        BLOCK_SIZE_ROW_1, BLOCK_SIZE_COL_1,
        start_row, start_col, num_steps,
        ln2, 
        MASK= (CAUSAL == 1)
    )

    if CAUSAL == 1:
        start_row += BLOCK_SIZE_COL_1
        N_adj = tl.cdiv(SEQ_LEN, BLOCK_SIZE_COL_1) * BLOCK_SIZE_COL_1
        num_steps = (N_adj - start_row) // BLOCK_SIZE_ROW_1
        dK_block, dV_block = _attn_bwd_dk_dv(
            K,V, dK_block, dV_block,
            Q_ptr, dO_ptr, M_ptr, D_ptr,
            stride_len, stride_embed,
            SEQ_LEN, HEAD_DIM,
            BLOCK_SIZE_ROW_1, BLOCK_SIZE_COL_1,
            start_row, start_col, num_steps,
            ln2, 
            MASK= False
        )

    dK_block *= softmax_scale * rln2
    tl.store(dK_ptr + KV_offsets, dK_block, mask = KV_mask[:, None])
    tl.store(dV_ptr + KV_offsets, dV_block, mask = KV_mask[:, None])


    BLOCK_SIZE_ROW_2: tl.constexpr = BLOCK_SIZE_MACRO
    BLOCK_SIZE_COL_2: tl.constexpr = BLOCK_SIZE_MICRO
    if CAUSAL == 1:
        start_row = pid * BLOCK_SIZE_ROW_2
        start_col = start_row
        num_steps = BLOCK_SIZE_ROW_2 // BLOCK_SIZE_COL_2
    else:
        start_col = 0
        start_row = pid * BLOCK_SIZE_ROW_2
        num_steps = tl.cdiv(SEQ_LEN, BLOCK_SIZE_COL_2)

    offsets_row = start_row + tl.arange(0, BLOCK_SIZE_ROW_2)
    Q_offsets = offsets_row[:, None] * stride_len + offsets_embed[None, :] * stride_embed
    mask_row = offsets_row < SEQ_LEN
    Q_block = tl.load(Q_ptr + Q_offsets, mask = mask_row[:, None], other = 0.0)
    Q_block *= softmax_scale * rln2
    dO_block = tl.load(dO_ptr + Q_offsets, mask = mask_row[:, None], other = 0.0)
    M_block = tl.load(M_ptr + offsets_row, mask = mask_row, other = 0.0)[:, None]
    dQ_block = tl.zeros([BLOCK_SIZE_ROW_2, HEAD_DIM], dtype = tl.float32)

    dQ_block = _attn_bwd_dq(
        dQ_block, Q_block, dQ_block, M_block,
        K_ptr, V_ptr, D_ptr,
        stride_k_len, stride_k_embed,
        SEQ_LEN, HEAD_DIM,
        BLOCK_SIZE_ROW_2, BLOCK_SIZE_COL_2,
        start_row, start_col, num_steps,
        ln2, 
        MASK = (CAUSAL==1),
    )

    if CAUSAL == 1:
        end_col = start_col
        start_col = 0
        num_steps = end_col // BLOCK_SIZE_COL_2
        dQ_block = _attn_bwd_dq(
            dQ_block, Q_block, dQ_block, M_block,
            K_ptr, V_ptr, D_ptr,
            stride_k_len, stride_k_embed,
            SEQ_LEN, HEAD_DIM,
            BLOCK_SIZE_ROW_2, BLOCK_SIZE_COL_2,
            start_row, start_col, num_steps,
            ln2, 
            MASK = False
        )
    dQ_block *= softmax_scale * rln2
    tl.store(dQ_ptr + Q_offsets, dQ_block, mask = mask_row[:, None])


def fused_sdpa_forward(Q, K, V, 
                       causal =False,
                       softmax_scale = None):
    BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, HEAD_DIM_Q = Q.shape
    if softmax_scale is None:
        softmax_scale = 1 / HEAD_DIM_Q**0.5

    if not Q.is_contiguous():
        Q = Q.contiguous()
    if not K.is_contiguous():
        K = K.contiguous()
    if not V.is_contiguous():
        V = V.contiguous

    O = torch.empty_like(Q)
    M = torch.empty(BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, dtype = torch.float32, device = Q.device)
    grid = lambda args: (triton.cdiv(SEQ_LEN_Q, args["BLOCK_SIZE_Q"]), BATCH_SIZE * NUM_HEADS, 1)

    _attn_fwd[grid](
        Q,
        K,
        V,
        softmax_scale,
        M , O,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        O.stride(2), O.stride(3), NUM_HEADS, SEQ_LEN_Q, HEAD_DIM_Q,
        HEAD_DIM_Q, ATTN_MODE = 1 if causal else 0 
    )

    return O, M

def fused_sdpa_backward(dO,
                        Q,K,V,
                        O, M,
                        causal = False,
                        softmax_scale = None):
    BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, HEAD_DIM_Q = Q.shape
    if softmax_scale is None:
        softmax_scale = 1 / HEAD_DIM_Q ** 0.5

    if not dO.is_contiguous():
        dO = dO.contiguous()

    if not dO.dtype == Q.dtype:
        dO = dO.to(Q.dtype)

    dQ = torch.zeros_like(Q, dtype = Q.dtype)
    dK = torch.zeros_like(K, dtype = K.dtype)
    dV = torch.zeros_like(V, dtype = V.dtype)
    D = torch.empty(BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, dtype = torch.float32, device = Q.device)

    preprocess_grid = lambda meta: (triton.cdiv(SEQ_LEN_Q, meta["BLOCK_SIZE"]), BATCH_SIZE * NUM_HEADS)

    attn_backward_preprocess[preprocess_grid](
        O, D, 
        O.stride(1), O.stride(2), O.stride(3),
        dO.stride(1), dO.stride(2), dO.stride(3),
        D.stride(1), SEQ_LEN = SEQ_LEN_Q,
        EMBED_DIM = HEAD_DIM_Q
    )

    grid = lambda meta: (triton.cdiv(SEQ_LEN_Q, meta["BLOCK_SIZE_MACRO"]), BATCH_SIZE * NUM_HEADS)

    _attn_bwd[grid](
        Q, K, V, dO, dQ, dK, dV, M, D,
        softmax_scale, Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3), 
        NUM_HEADS, SEQ_LEN_Q,HEAD_DIM_Q, 
        CAUSAL = 1 if causal else 0
    )
    return dQ, dK, dV
