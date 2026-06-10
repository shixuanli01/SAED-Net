import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _count_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


class PhaseCentricPropagation(nn.Module):
    """Attention whose interaction field is computed from propagation states only."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_phase = nn.Linear(d_model, d_model)
        self.k_phase = nn.Linear(d_model, d_model)
        self.v_energy = nn.Linear(d_model, d_model)
        self.v_phase = nn.Linear(d_model, d_model)
        self.out_energy = nn.Linear(d_model, d_model)
        self.out_phase = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        batch, tokens, dim = x.shape
        x = x.view(batch, tokens, self.n_heads, self.head_dim)
        return x.transpose(1, 2)

    def _merge_heads(self, x):
        batch, heads, tokens, dim = x.shape
        return x.transpose(1, 2).contiguous().view(batch, tokens, heads * dim)

    def forward(self, energy_state, propagation_state):
        q = self._split_heads(self.q_phase(propagation_state))
        k = self._split_heads(self.k_phase(propagation_state))
        v_energy = self._split_heads(self.v_energy(energy_state))
        v_phase = self._split_heads(self.v_phase(propagation_state))

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))

        energy_update = self._merge_heads(torch.matmul(attn, v_energy))
        phase_update = self._merge_heads(torch.matmul(attn, v_phase))
        return self.out_energy(energy_update), self.out_phase(phase_update)


class ScaleConditionalProjection(nn.Module):
    """Adaptive Dynamics Arbiter from the methods text."""

    def __init__(self, d_model, scale_dim, d_ff, dropout):
        super().__init__()
        self.energy_projector = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.phase_projector = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model + scale_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.energy_norm = nn.LayerNorm(d_model)
        self.phase_norm = nn.LayerNorm(d_model)

    def forward(self, energy_state, propagation_state, scale_embedding):
        gate_input = torch.cat([energy_state, propagation_state, scale_embedding], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input))

        energy_out = self.energy_norm(
            energy_state + gate * self.energy_projector(energy_state)
        )
        phase_out = self.phase_norm(
            propagation_state + (1.0 - gate) * self.phase_projector(propagation_state)
        )
        return energy_out, phase_out


class SAEDFormerBlock(nn.Module):
    """One dual-state SAED-Former block."""

    def __init__(self, d_model, n_heads, d_ff, scale_dim, dropout):
        super().__init__()
        self.energy_attn_norm = nn.LayerNorm(d_model)
        self.phase_attn_norm = nn.LayerNorm(d_model)
        self.propagation = PhaseCentricPropagation(d_model, n_heads, dropout)
        self.ada = ScaleConditionalProjection(d_model, scale_dim, d_ff, dropout)

    def forward(self, energy_state, propagation_state, scale_embedding):
        energy_context, phase_context = self.propagation(
            self.energy_attn_norm(energy_state),
            self.phase_attn_norm(propagation_state),
        )
        energy_state = energy_state + energy_context
        propagation_state = propagation_state + phase_context
        return self.ada(energy_state, propagation_state, scale_embedding)


class SAEDFormer(nn.Module):
    """Scale-Aware Entangled Dynamics Transformer for weather forecasting."""

    def __init__(self, configs, device):
        super().__init__()
        self.input_timesteps = configs.input_timesteps
        self.height = configs.height
        self.width = configs.width
        self.d_model = configs.d_model
        self.n_heads = configs.n_heads
        self.d_ff = configs.d_ff
        self.num_blocks = getattr(configs, "num_blocks", configs.gpt_layers)
        self.num_scale_bands = configs.num_scale_bands
        self.scale_dim = configs.scale_dim
        self.dropout = configs.dropout

        self.scale_embedding = nn.Embedding(self.num_scale_bands, self.scale_dim)
        self.energy_input = nn.Linear(self.input_timesteps + self.scale_dim, self.d_model)
        self.phase_input = nn.Linear(2 * self.input_timesteps + self.scale_dim, self.d_model)

        self.blocks = nn.ModuleList(
            SAEDFormerBlock(
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                scale_dim=self.scale_dim,
                dropout=self.dropout,
            )
            for _ in range(self.num_blocks)
        )

        self.energy_head = nn.Linear(self.d_model, 1)
        self.phase_head = nn.Linear(self.d_model, 2)
        self.register_buffer(
            "frequency_bands",
            self._build_frequency_bands(self.height, self.width, self.num_scale_bands),
            persistent=False,
        )

        self.to(device)
        trainable, total = _count_trainable_parameters(self)
        print(f"SAED-Former parameters: trainable={trainable} total={total}")

    @staticmethod
    def _build_frequency_bands(height, width, num_bands):
        fy = torch.fft.fftfreq(height).view(height, 1)
        fx = torch.fft.fftfreq(width).view(1, width)
        radius = torch.sqrt(fy.pow(2) + fx.pow(2))
        max_radius = radius.max().clamp_min(1e-6)
        bands = torch.floor(radius / max_radius * num_bands).long()
        return bands.clamp(max=num_bands - 1).reshape(-1)

    def _make_tokens(self, x):
        batch, channels, steps, height, width = x.shape
        if height != self.height or width != self.width:
            raise ValueError(
                f"Expected spatial size {(self.height, self.width)}, got {(height, width)}"
            )

        x = x.reshape(batch * channels, steps, height, width)
        spectrum = torch.fft.fft2(x, dim=(-2, -1))
        amplitude = torch.log1p(torch.abs(spectrum)).reshape(batch * channels, steps, -1)
        amplitude = amplitude.transpose(1, 2)
        phase = torch.angle(spectrum).reshape(batch * channels, steps, -1)

        scale_ids = self.frequency_bands.to(x.device)
        scale = self.scale_embedding(scale_ids)
        scale = scale.view(1, height * width, self.scale_dim)
        scale = scale.expand(batch * channels, -1, -1)

        phase_features = torch.cat(
            [torch.sin(phase).transpose(1, 2), torch.cos(phase).transpose(1, 2)],
            dim=-1,
        )

        energy_features = torch.cat([amplitude, scale], dim=-1)
        phase_features = torch.cat([phase_features, scale], dim=-1)

        energy_state = self.energy_input(energy_features)
        propagation_state = self.phase_input(phase_features)
        return (
            energy_state,
            propagation_state,
            scale,
            batch,
            channels,
        )

    def _predict_next_spectrum(self, energy_state, propagation_state, batch, channels):
        amplitude = F.softplus(self.energy_head(energy_state)).squeeze(-1)
        phase_vector = F.normalize(self.phase_head(propagation_state), dim=-1)
        phase = torch.atan2(phase_vector[..., 0], phase_vector[..., 1])

        real = amplitude * torch.cos(phase)
        imag = amplitude * torch.sin(phase)
        spectrum = torch.complex(real, imag).view(
            batch * channels, self.height, self.width
        )
        prediction = torch.fft.ifft2(spectrum, dim=(-2, -1)).real
        return prediction.view(batch, channels, 1, self.height, self.width)

    def forward(self, x):
        batch, channels, steps, height, width = x.shape
        x_flat = x.reshape(batch * channels, steps, height * width)
        mean = x_flat.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(x_flat.var(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_norm = ((x_flat - mean) / std).view(batch, channels, steps, height, width)

        energy_state, propagation_state, scale_tokens, batch, channels = self._make_tokens(x_norm)
        for block in self.blocks:
            energy_state, propagation_state = block(
                energy_state, propagation_state, scale_tokens
            )

        prediction = self._predict_next_spectrum(
            energy_state, propagation_state, batch, channels
        )
        prediction = prediction.view(batch * channels, 1, height * width)
        prediction = prediction * std[:, -1:, :] + mean[:, -1:, :]
        return prediction.view(batch, channels, 1, height, width), torch.tensor(
            0.0, device=x.device
        )
