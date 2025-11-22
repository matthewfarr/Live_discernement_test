"""
Model Definitions: Transformer and Mamba for Modular Addition
Pure PyTorch implementation - no external Mamba dependencies
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GPT(nn.Module):
    """Simple GPT-style Transformer: 1 Layer, 4 Heads, d_model=128, d_head=32"""

    def __init__(self, vocab_size, n_ctx=10, d_model=128, n_heads=4, d_head=32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.n_ctx = n_ctx

        # Embeddings
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(n_ctx, d_model)

        # Single transformer block
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, d_head, n_ctx)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

        # Output
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Storage for attention patterns (for analysis)
        self.attention_patterns = None

    def forward(self, x):
        B, T = x.shape

        # Embeddings
        tok_emb = self.token_embed(x)  # (B, T, d_model)
        pos_emb = self.pos_embed(torch.arange(T, device=x.device))  # (T, d_model)
        x = tok_emb + pos_emb

        # Transformer block
        attn_out, attn_pattern = self.attn(self.ln1(x))
        self.attention_patterns = attn_pattern  # Store for analysis
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))

        # Output
        x = self.ln_f(x)
        logits = self.head(x)

        return logits


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention"""

    def __init__(self, d_model, n_heads, d_head, n_ctx):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head

        self.q_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * d_head, d_model, bias=False)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(n_ctx, n_ctx)).view(1, 1, n_ctx, n_ctx)
        )

    def forward(self, x):
        B, T, C = x.shape

        # Compute Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        out = attn @ v  # (B, n_heads, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        out = self.o_proj(out)

        return out, attn


class MinimalMambaLayer(nn.Module):
    """
    Pure PyTorch implementation of Mamba SSM layer.
    Based on "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

    Key differences from standard SSMs:
    - B, C, and Delta are input-dependent (selective)
    - Uses discrete-time recurrence with Python loop (for interpretability)
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state  # SSM state dimension
        self.d_inner = d_model * expand  # Expanded dimension
        self.d_conv = d_conv

        # Input projections
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)  # x and z

        # Convolution (for local context)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1
        )

        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)  # For B, C, Delta

        # A matrix (fixed, complex initialization for stability)
        # Shape: (d_inner, d_state)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))  # Log for numerical stability

        # D skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Storage for intermediate values (for interpretability)
        self.last_A_bar = None
        self.last_B_bar = None
        self.last_C = None
        self.last_h = None

    def forward(self, x):
        """
        x: (B, L, D) input tensor
        Returns: (B, L, D) output tensor
        """
        B, L, D = x.shape

        # Input projection: split into x and z
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # Each: (B, L, d_inner)

        # Convolution (channel-first)
        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]  # Causal: trim to original length
        x = x.transpose(1, 2)  # (B, L, d_inner)

        # Activation
        x = F.silu(x)

        # SSM recurrence
        y = self.ssm(x)  # (B, L, d_inner)

        # Gating
        y = y * F.silu(z)

        # Output projection
        output = self.out_proj(y)

        return output

    def ssm(self, x):
        """
        Selective State Space Model recurrence
        x: (B, L, d_inner)
        """
        B, L, d_inner = x.shape
        B, L, d_inner = int(B), int(L), int(d_inner)  # Ensure they're integers
        d_state = self.d_state

        # Get A matrix (negative for stability)
        A = -torch.exp(self.A_log)  # (d_inner, d_state)

        # Project x to get B, C, Delta (SSM parameters)
        x_proj_out = self.x_proj(x)  # (batch, L, d_state*2 + 1)

        # Split into Delta, B_ssm, C_ssm (renamed to avoid collision with batch size)
        Delta, B_ssm, C_ssm = torch.split(
            x_proj_out,
            [1, d_state, d_state],
            dim=-1
        )

        # Delta: (batch, L, 1) -> (batch, L, d_inner)
        Delta = F.softplus(Delta)  # Ensure positive
        Delta = Delta.repeat(1, 1, d_inner)  # Broadcast to match d_inner

        # Discretize: A_bar and B_bar
        # A: (d_inner, d_state)
        # Delta: (batch, L, d_inner)
        # We need A_bar: (batch, L, d_inner, d_state)

        Delta_A = Delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)  # (batch, L, d_inner, d_state)
        A_bar = torch.exp(Delta_A)  # (batch, L, d_inner, d_state)

        # B_ssm: (batch, L, d_state) -> expand to (batch, L, d_inner, d_state)
        Delta_B_x = Delta.unsqueeze(-1) * B_ssm.unsqueeze(2) * x.unsqueeze(-1)  # (batch, L, d_inner, d_state)
        B_bar = Delta_B_x

        # Store for interpretability
        self.last_A_bar = A_bar.detach()
        self.last_B_bar = B_bar.detach()
        self.last_C = C_ssm.detach()

        # Recurrence: h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        # h: (batch, d_inner, d_state)
        h = torch.zeros(B, d_inner, d_state, device=x.device, dtype=x.dtype)
        ys = []
        hs = []

        for t in range(L):
            h = A_bar[:, t] * h + B_bar[:, t]  # (batch, d_inner, d_state)

            # Output: y_t = C_ssm_t * h_t
            # C_ssm: (batch, L, d_state) -> (batch, d_state) at time t
            # h: (batch, d_inner, d_state)
            # y: (batch, d_inner)
            y = (h * C_ssm[:, t].unsqueeze(1)).sum(dim=-1)  # (batch, d_inner)

            ys.append(y)
            hs.append(h.clone())

        y = torch.stack(ys, dim=1)  # (B, L, d_inner)
        self.last_h = torch.stack(hs, dim=1).detach()  # (B, L, d_inner, d_state)

        # Add skip connection
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        return y


class MambaLM(nn.Module):
    """Language model using Mamba layers"""

    def __init__(self, vocab_size, n_ctx=10, d_model=128, n_layers=1):
        super().__init__()
        self.d_model = d_model

        # Embeddings
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(n_ctx, d_model)

        # Mamba layers
        self.layers = nn.ModuleList([
            MinimalMambaLayer(d_model) for _ in range(n_layers)
        ])

        # Layer norms
        self.norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])

        # Output
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        B, T = x.shape

        # Embeddings
        tok_emb = self.token_embed(x)
        pos_emb = self.pos_embed(torch.arange(T, device=x.device))
        x = tok_emb + pos_emb

        # Mamba layers
        for layer, norm in zip(self.layers, self.norms):
            x = x + layer(norm(x))

        # Output
        x = self.ln_f(x)
        logits = self.head(x)

        return logits
