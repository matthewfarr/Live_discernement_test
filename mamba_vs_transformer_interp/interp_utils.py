"""
Interpretability utilities for extracting attention patterns
Implements "implicit attention" for Mamba based on Ali et al. (2024)
"""
import torch
import torch.nn.functional as F
import numpy as np


def get_transformer_attention(model, x, head_idx=0):
    """
    Extract attention patterns from Transformer

    Args:
        model: GPT model
        x: Input tensor (B, L)
        head_idx: Which attention head to extract

    Returns:
        attention: Attention matrix (B, L, L) - probability that position i attends to position j
    """
    model.eval()
    with torch.no_grad():
        _ = model(x)  # Forward pass stores attention in model.attention_patterns
        attn = model.attention_patterns  # (B, n_heads, L, L)

        # Extract specific head
        attn_head = attn[:, head_idx, :, :]  # (B, L, L)

    return attn_head


def get_mamba_implicit_attention(model, x):
    """
    Compute "implicit attention" for Mamba using the formulation from:
    "The Hidden Attention of Mamba Models" (Ali et al., 2024)

    The interaction between output position i and input position j is:
        Attn_{i,j} = C_i * (prod_{k=j+1}^{i} A_bar_k) * B_bar_j

    Where:
        - A_bar_k: Discretized state transition at position k (d_inner, d_state)
        - B_bar_k: Discretized input matrix at position k (d_inner, d_state)
        - C_k: Output matrix at position k (d_state,)

    Args:
        model: MambaLM model
        x: Input tensor (B, L)

    Returns:
        attention: Implicit attention matrix (B, L, L)
    """
    model.eval()
    with torch.no_grad():
        _ = model(x)  # Forward pass computes and stores A_bar, B_bar, C, h

        # Get the first (and only) Mamba layer
        mamba_layer = model.layers[0]

        # Retrieve stored values from the SSM
        # A_bar: (B, L, d_inner, d_state)
        # B_bar: (B, L, d_inner, d_state)
        # C: (B, L, d_state)
        A_bar = mamba_layer.last_A_bar  # (B, L, d_inner, d_state)
        B_bar = mamba_layer.last_B_bar  # (B, L, d_inner, d_state)
        C = mamba_layer.last_C          # (B, L, d_state)

        if A_bar is None:
            raise ValueError("Mamba layer has not been run yet. Call model(x) first.")

        B, L, d_inner, d_state = A_bar.shape

        # Compute implicit attention matrix
        # For each (i, j) pair, compute: C_i * (prod_{k=j+1}^{i} A_bar_k) * B_bar_j

        attention = torch.zeros(B, L, L, device=x.device)

        for i in range(L):
            for j in range(L):
                if j > i:
                    # Future positions don't influence past (causal)
                    attention[:, i, j] = 0
                elif j == i:
                    # Direct influence: C_i * B_bar_i
                    # C: (B, d_state), B_bar: (B, d_inner, d_state)
                    # Sum over d_inner and d_state
                    influence = (C[:, i].unsqueeze(1) * B_bar[:, i]).sum(dim=[1, 2])  # (B,)
                    attention[:, i, j] = influence
                else:
                    # j < i: Compute cumulative product A_bar_{j+1} * ... * A_bar_i
                    # Start with identity-like tensor
                    cumulative_A = torch.ones(B, d_inner, d_state, device=x.device)

                    # Multiply all A_bar matrices from j+1 to i
                    for k in range(j + 1, i + 1):
                        cumulative_A = cumulative_A * A_bar[:, k]  # Element-wise product

                    # Now compute: C_i * cumulative_A * B_bar_j
                    # C_i: (B, d_state)
                    # cumulative_A: (B, d_inner, d_state)
                    # B_bar_j: (B, d_inner, d_state)
                    influence = (C[:, i].unsqueeze(1) * cumulative_A * B_bar[:, j]).sum(dim=[1, 2])  # (B,)
                    attention[:, i, j] = influence

        # Normalize to [0, 1] for visualization (optional)
        # Apply softmax along the key dimension (j) for each query (i)
        # Or just normalize by max for visualization
        for b in range(B):
            for i in range(L):
                # Normalize row to sum to 1 (like attention)
                row_sum = attention[b, i, :i+1].sum()  # Sum over valid positions
                if row_sum > 0:
                    attention[b, i, :i+1] = attention[b, i, :i+1] / row_sum

    return attention


def get_embedding_fourier_spectrum(model, model_type='transformer'):
    """
    Compute DFT (FFT) of input embeddings to check for frequency structure

    Args:
        model: Model (GPT or MambaLM)
        model_type: 'transformer' or 'mamba'

    Returns:
        fourier_norm: L2 norm of Fourier components (sparsity indicator)
    """
    if model_type == 'transformer':
        embeddings = model.token_embed.weight.detach().cpu().numpy()  # (vocab_size, d_model)
    else:
        embeddings = model.token_embed.weight.detach().cpu().numpy()

    # Compute 2D FFT
    fourier = np.fft.fft2(embeddings)
    fourier_magnitude = np.abs(fourier)

    # Compute L2 norm of Fourier coefficients
    fourier_norm = np.linalg.norm(fourier_magnitude)

    # Sparsity metric: ratio of L1 to L2 norm (higher = sparser)
    l1_norm = np.sum(fourier_magnitude)
    l2_norm = fourier_norm
    sparsity = l1_norm / (l2_norm * np.sqrt(fourier_magnitude.size))

    return {
        'l2_norm': fourier_norm,
        'sparsity': sparsity,
        'fourier_magnitude': fourier_magnitude
    }


def compute_attention_correlation(attn1, attn2):
    """
    Compute correlation between two attention matrices

    Args:
        attn1: Attention matrix 1 (B, L, L)
        attn2: Attention matrix 2 (B, L, L)

    Returns:
        correlation: Pearson correlation coefficient
    """
    # Flatten and compute correlation
    attn1_flat = attn1.flatten().cpu().numpy()
    attn2_flat = attn2.flatten().cpu().numpy()

    correlation = np.corrcoef(attn1_flat, attn2_flat)[0, 1]

    return correlation
