import torch
import math

def flash_attention_forward(
        Q, K, V,
        softmax_scale = None,
        is_causal = False,
        BLOCK_SIZE_Q = 64,
        BLOCK_SIZE_KV = 64
):
    batch_size, num_heads, seq_len, head_dim = Q.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    INV_LN2 = 1.442695040888963
    softmax_scale = softmax_scale * INV_LN2

    Q = Q * softmax_scale

    M = torch.full((batch_size, num_heads, seq_len), float('-inf'), device=Q.device, dtype = torch.float32)
    L = torch.zeros((batch_size, num_heads, seq_len), device= Q.device, dtype= torch.float32)
    O = torch.zeros_like(Q)

    for b in range(batch_size):
        for h in range(num_heads):
            for q_start in range(0, seq_len, BLOCK_SIZE_Q):
                q_end = min(q_start + BLOCK_SIZE_Q, seq_len)
                q_indices = torch.arange(q_start , q_end, device = Q.device)
                Q_BLOCK = Q[b, h, q_start:q_end, :]
                m_i = torch.full((q_end - q_start,), float('-inf'), device= Q.device, dtype = torch.float32)
                l_i = torch.ones((q_end - q_start, ), device = Q.device, dtype = torch.float32)

                O_block = torch.zeros((q_end - q_start , head_dim), device=Q.device, dtype = torch.float32)

                if is_causal:
                    kv_start_prediag = 0
                    kv_end_prediag = q_start

                    kv_start_diag = q_start
                    kv_end_diag = q_end

                    kv_ranges = [
                        (kv_start_prediag, kv_end_prediag, "prediagonal"),
                        (kv_start_diag, kv_end_diag, "diag")
                    ]
                else:
                    kv_ranges = [(0, seq_len, "full")]

                for kv_start_range, kv_end_range, pass_type in kv_ranges:
                    for kv_start in range(kv_start_range, kv_end_range, BLOCK_SIZE_KV):
                        kv_end = min(kv_start + BLOCK_SIZE_KV, kv_end_range)
                        kv_indices = torch.arange(kv_start, kv_end, device = Q.device)
                        K_block = K[b, h, kv_start:kv_end, :]
                        V_block = V[b, h, kv_start:kv_end, :]

                        QK_block = Q_BLOCK @ K_block.T

                        if pass_type == "diag":
                            causal_mask = q_indices[:, None] >= kv_indices[None, :]
                            QK_block = QK_block.masked_fill(~causal_mask, float('-inf'))

                        kv_padding_mask = kv_indices < seq_len
                        QK_block = QK_block.masked_fill(
                            ~kv_padding_mask[None, :], float('-inf')
                        )

                        m_ij = torch.maximum(m_i, QK_block.max(dim=1).values)
                        QK_block = QK_block - m_ij[:, None]
                        P_block = torch.exp2(QK_block).to(QK_block.dtype)
                        l_ij = P_block.sum(dim=1)

                        alpha = torch.exp2(m_i - m_ij)

                        O_block = O_block * alpha[:, None]
                        O_block = O_block + P_block @ V_block
                        m_i = m_ij
                m_i_logsumexp = m_i + torch.log2(l_i)
                M[b, h, q_start:q_end] = m_i_logsumexp
                O_block = O_block / (l_i[:, None] + 1e-6)
                O[b, h, q_start:q_end, :] = O_block
    return O, M

def flash_attention_backward(
        Q, K, V, O, dO, M, 
        softmax_scale = None, is_causal = False, BLOCK_SIZE_Q = 64, BLOCK_SIZE_KV = 64
):
    batch_size, num_heads, seq_len, head_dim = Q.shape

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    INV_LN2 = 1.442695040888963
    LN2 = 0.693147182464

    softmax_scale = softmax_scale * INV_LN2

    Q = Q * softmax_scale

    dQ = torch.zeros_like(Q)
    dK = torch.zeros_like(K)
    dV = torch.zeros_like(V)

    D = torch.sum(dO * O, dim=-1)

    for b in range(batch_size):
        for h in range(num_heads):
            for kv_start in range(0, seq_len, BLOCK_SIZE_KV):
                kv_end = min(kv_start + BLOCK_SIZE_KV, seq_len)
                kv_indices = torch.arange(kv_start, kv_end, device=Q.device)
                K_block = K[b, h, kv_start:kv_end, :]
                V_block = V[b, h, kv_start:kv_end, :]

                dK_block = torch.zeros((kv_end - kv_start, head_dim), device = Q.device, dtype = torch.float32)
                dV_block = torch.zeros((kv_end - kv_start, head_dim), device = Q.device, dtype = torch.float32)

                if is_causal:
                    q_ranges_diagonal = [(kv_start, kv_end, "diagonal")]
                    q_ranges_post_diag = [(kv_end, seq_len, "post_diagonal")]
                    q_ranges = q_ranges_diagonal + q_ranges_post_diag
                else:
                    q_ranges = [(0, seq_len, "full")]

                for q_start_range, q_end_range, pass_type in q_ranges:
                    for q_start in range(q_start_range, q_end_range, BLOCK_SIZE_Q):
                        q_end = min(q_start + BLOCK_SIZE_Q, q_end_range)
                        q_indices = torch.arange(q_start, q_end, device = Q.device)

                        Q_block = Q[b, h, q_start:q_end, :]
                        dO_block = dO[b, h, q_start:q_end, :]
                        M_block = M[b, h, q_start:q_end]
                        D_block = D[b, h, q_start:q_end]

                        S_T_block = K_block @ Q_block.T
                        P_T_block = torch.exp2(S_T_block - M_block[None, :])

                        if pass_type == "diagonal":
                            causal_mask = kv_indices[:, None] <= q_indices[None, :]
                            P_T_block = P_T_block.masked_fill(~causal_mask, 0.0)
                        dV_block += P_T_block.to(Q_block.dtype) @ dO_block
                        dP_T_block = V_block @ dO_block.T
                        dS_T_block = P_T_block * (dP_T_block - D_block[None, :])
                        dS_T_block = dS_T_block * LN2
                        dK_block += dS_T_block.to(Q_block.dtype) @ Q_block
                dK[b, h, kv_start:kv_end, :] = dK_block
                dV[b, h, kv_start:kv_end, :] = dV_block

    for b in range(batch_size):
            for h in range(num_heads):
                for q_start in range(0, seq_len, BLOCK_SIZE_Q):
                    q_end = min(q_start + BLOCK_SIZE_KV, seq_len)
                    q_indices = torch.arange(q_start, q_end, device=Q.device)
                    Q_block = Q[b, h, q_start:q_end, :]
                    dO_block = dO[b, h, q_start:q_end, :]
                    M_block = M[b, h, q_start:q_end]
                    D_block = D[b, h, q_start:q_end]

                    dQ_block = torch.zeros((q_end - q_start, head_dim), device=Q.device, dtype=torch.float32)

                    if is_causal:
                        kv_ranges_pre_diag = [(0, q_start, "pre_diagonal")]
                        kv_ranges_diagonal = [(q_start, q_end, "diagonal")]
                        kv_ranges = kv_ranges_pre_diag + kv_ranges_diagonal
                    else:
                        kv_ranges = [(0, seq_len, "full")]

                    for kv_start_range, kv_end_range, pass_type in kv_ranges:
                        for kv_start in range(kv_start_range, kv_end_range, BLOCK_SIZE_KV):
                            kv_end = min(kv_start + BLOCK_SIZE_KV, kv_end_range)
                            kv_indices = torch.arange(kv_start, kv_end, device= Q.device)

                            K_block = K[b, h, kv_start:kv_end, :]
                            V_block = V[b, h, kv_start:kv_end, :]

                            S_block = Q_block @ K_block.T
                            P_block = torch.exp2(S_block - M_block[:, None])

                            if pass_type == "diagonal":
                                causal_mask = q_indices[:, None] >= kv_indices[None, :]
                                P_block = P_block.masked_fill(~causal_mask, 0.0)
                            dP_block =dO_block @ V_block.T
                            dS_block = P_block @ (dP_block - D_block[:, None])
                            dS_block = dS_block * LN2
                            dQ_block += dS_block.to(Q_block.dtype) @ K_block
                dQ_block = dQ_block * softmax_scale
                dQ[b, h, q_start:q_end, :] = dQ_block
    return dQ, dK, dV

if __name__ == "__main__":
    q = torch.randn(2,4,32,64, device = "cuda", requires_grad=True)
    k = torch.randn(2,4,32,64, device = "cuda", requires_grad=True)
    v = torch.randn(2,4,32,64, device = "cuda", requires_grad=True)
    dO = torch.randn(2,4,32,64, device = "cuda", requires_grad=True)

    O, M = flash_attention_forward(q, k, v, is_causal= True)

    dQ, dK, dV = flash_attention_backward(q, k, v, O, dO, M, is_causal=True)

    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True
    )
    output.backward(dO)

    print(torch.max(torch.abs(output - O)).detach().item())
    print(torch.max(torch.abs(q.grad - dQ)).detach().item())
    print(torch.max(torch.abs(k.grad - dK)).detach().item())
    print(torch.max(torch.abs(v.grad - dV)).detach().item())
    

    
                        