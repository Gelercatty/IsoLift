"""IsoLift H1, step 28,921. Inference graph for torch 2.8 and diffusers 0.42.1.

Run python isolift/model.py to inspect the full network on the meta device.
Load an exported checkpoint with IsoLift.from_pretrained(path), then call
model(rgba) with uint8 BCHW input or float RGBA in [0, 1] on the same device.
"""

import sys
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from diffusers import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import (
    AdaLayerNormContinuous, Flux2Attention, Flux2FeedForward, Flux2Modulation,
    Flux2PosEmbed, Flux2SingleTransformerBlock, Flux2TimestepGuidanceEmbeddings,
    apply_rotary_emb, dispatch_attention_fn,
)
from safetensors import safe_open
from safetensors.torch import load_file


def run_layer(layer, device, *args, dtype=None):
    """Copy one layer for this call, keeping the original mmap-backed CPU tensors."""
    param = next(layer.parameters(), None)
    if param is None or (param.device == device and (dtype is None or param.dtype == dtype)):
        return layer(*args)
    weights = {k: v.to(device=device, dtype=dtype) for k, v in layer.state_dict().items()}
    return torch.func.functional_call(layer, weights, args, strict=True)


class StaticPixelEncoder(nn.Module):
    """One RGBA feature per 16 x 16 source patch."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(4 * 16**2, 128), nn.SiLU(), nn.Linear(128, 128))

    def forward(self, rgba):
        patches = F.pixel_unshuffle(rgba, 16).flatten(2).transpose(1, 2)
        return self.patch(patches.contiguous())


class SpatialAdaLN(nn.Module):
    """Add local shifts and scales to the time modulation of each geometry field."""

    def __init__(self, width, norms):
        super().__init__()
        self.width, self.norms = width, norms
        self.roles = nn.ModuleList(nn.Linear(128, norms * 2 * width, bias=False)
                                   for _ in ("normal", "height"))
        for layer in self.roles:
            nn.init.zeros_(layer.weight)

    def forward(self, pixels, time_mod, *, include_rgb):
        offsets = []
        for layer in self.roles:
            affine = layer(pixels).unflatten(-1, (self.norms, 2, self.width))
            # Each norm uses (shift, scale, gate). Only time controls the gate.
            gate = torch.zeros_like(affine[..., :1, :])
            offsets.append(torch.cat((affine, gate), dim=-2).flatten(-3))
        offsets.append(torch.zeros_like(offsets[0][:, :1]))  # scale query
        if include_rgb:
            offsets.append(torch.zeros_like(offsets[0]))
        return torch.cat(offsets, dim=1) + time_mod[:, None]


class ImageBranch(nn.Module):
    """One of two independent parameter sets in a dual-stream block."""

    def __init__(self, width, heads, head_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.attn = Flux2Attention(query_dim=width, heads=heads, dim_head=head_dim,
                                   out_dim=width, bias=False, out_bias=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ff = Flux2FeedForward(dim=width, dim_out=width, mult=3., bias=False)

    def project(self, x, modulation):
        (shift, scale, gate), ff_mod = Flux2Modulation.split(modulation, 2)
        h = self.norm1(x) * (1 + scale) + shift
        shape = (-1, self.attn.head_dim)
        q = self.attn.norm_q(self.attn.to_q(h).unflatten(-1, shape))
        k = self.attn.norm_k(self.attn.to_k(h).unflatten(-1, shape))
        v = self.attn.to_v(h).unflatten(-1, shape)
        return q, k, v, gate, ff_mod

    def forward(self, x, attended, gate, ff_mod):
        projection, dropout = self.attn.to_out
        x = x + gate * dropout(projection(attended))
        shift, scale, gate = ff_mod
        return x + gate * self.ff(self.norm2(x) * (1 + scale) + shift)


class DualStreamBlock(nn.Module):
    """Geometry and RGB both supply queries, keys and values for joint attention."""

    def __init__(self, width, heads, head_dim):
        super().__init__()
        self.branches = nn.ModuleList(ImageBranch(width, heads, head_dim) for _ in range(2))

    def forward(self, streams, modulations, rotary):
        geometry, rgb = streams
        geo_branch, rgb_branch = self.branches
        gq, gk, gv, g_gate, g_ff = geo_branch.project(geometry, modulations[0])
        rq, rk, rv, r_gate, r_ff = rgb_branch.project(rgb, modulations[1])
        q = apply_rotary_emb(torch.cat((gq, rq), 1), rotary, sequence_dim=1)
        k = apply_rotary_emb(torch.cat((gk, rk), 1), rotary, sequence_dim=1)
        v = torch.cat((gv, rv), 1)
        attended = dispatch_attention_fn(q, k, v).flatten(2, 3).to(q.dtype)
        g, r = attended.split((geometry.size(1), rgb.size(1)), dim=1)
        return geo_branch(geometry, g, g_gate, g_ff), rgb_branch(rgb, r, r_gate, r_ff)


class ScaleToken(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, state):
        return F.softplus(self.readout(state).squeeze(-1).float())


class LatentHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm_out = AdaLayerNormContinuous(width, width, elementwise_affine=False,
                                                eps=1e-6, bias=False)
        self.proj_out = nn.Linear(width, 128, bias=False)

    def forward(self, states, time):
        return self.proj_out(self.norm_out(states, time))


def position_ids(h, w, device):
    """Four RoPE axes in sequence order [normal, height, scale, RGB]."""
    i, j = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                          indexing="ij")
    zero = torch.zeros_like(i)

    def grid(role):
        return torch.stack((zero + role, i, j, zero), dim=-1).reshape(-1, 4)

    scale = zero.new_tensor([[0, 0, 0, 1]])
    return torch.cat((grid(0), grid(1), scale, grid(10)))


class GeometryTransformer(nn.Module):
    """FLUX.2 Klein Base 4B adapted for one-step geometry regression."""

    def __init__(self, heads=24, head_dim=128, dual_layers=5, single_layers=20):
        super().__init__()
        width = heads * head_dim
        self.x_embedder = nn.Linear(128, width, bias=False)
        self.aligned_rgb = nn.ModuleList(nn.Linear(128, width, bias=False) for _ in range(2))
        for layer in self.aligned_rgb:
            nn.init.zeros_(layer.weight)
        self.condition_embedder = nn.Linear(128, width, bias=False)
        self.scale_token = ScaleToken(width)
        self.pos_embed = Flux2PosEmbed(theta=2000, axes_dim=(head_dim // 4,) * 4)
        self.time_guidance_embed = Flux2TimestepGuidanceEmbeddings(
            in_channels=256, embedding_dim=width, bias=False, guidance_embeds=False)
        self.double_stream_modulation_img = Flux2Modulation(width, 2, bias=False)
        self.extra_stream_modulations = nn.ModuleList([Flux2Modulation(width, 2, bias=False)])
        self.single_stream_modulation = Flux2Modulation(width, 1, bias=False)
        self.static_pixel_encoder = StaticPixelEncoder()
        self.double_spatial = SpatialAdaLN(width, norms=2)
        self.single_spatial = SpatialAdaLN(width, norms=1)
        self.transformer_blocks = nn.ModuleList(
            DualStreamBlock(width, heads, head_dim) for _ in range(dual_layers))
        self.single_transformer_blocks = nn.ModuleList(
            Flux2SingleTransformerBlock(dim=width, num_attention_heads=heads,
                                        attention_head_dim=head_dim, mlp_ratio=3., eps=1e-6, bias=False)
            for _ in range(single_layers))
        # The original checkpoint stores the normal head at the root.
        normal_head = LatentHead(width)
        self.norm_out, self.proj_out = normal_head.norm_out, normal_head.proj_out
        self.height_velocity_head = LatentHead(width)

    def forward(self, rgb_features: Tensor, rgba: Tensor):
        b, _, h, w = rgb_features.shape
        n = h * w
        rgb = rgb_features.flatten(2).transpose(1, 2)
        time = self.time_guidance_embed(rgb.new_full((b,), 0.5 * 1000), None)
        rotary = self.pos_embed(position_ids(h, w, rgb.device))

        # At 512² the geometry stream has 2,049 tokens and RGB has 1,024.
        shared = self.x_embedder(torch.cat((rgb, rgb), dim=1))
        geometry = shared + torch.cat([project(rgb) for project in self.aligned_rgb], dim=1)
        scale = self.scale_token.query.to(geometry.dtype).expand(b, -1, -1)
        streams = (torch.cat((geometry, scale), dim=1), self.condition_embedder(rgb))

        def modulate(layer):
            return run_layer(layer, rgb.device, time, dtype=time.dtype)

        pixels = self.static_pixel_encoder(rgba)
        geo_mod = self.double_spatial(pixels, modulate(self.double_stream_modulation_img), include_rgb=False)
        rgb_mod = modulate(self.extra_stream_modulations[0])
        for block in self.transformer_blocks:
            streams = run_layer(block, rgb.device, streams, (geo_mod, rgb_mod), rotary, dtype=time.dtype)
        states = torch.cat(streams, dim=1)
        del geo_mod, rgb_mod, streams, shared, geometry
        joint_mod = self.single_spatial(pixels, modulate(self.single_stream_modulation), include_rgb=True)
        for block in self.single_transformer_blocks:
            states = run_layer(block, rgb.device, states, None, joint_mod, rotary, dtype=time.dtype)

        # Keep the original BF16 projection shapes, then select each field's tokens.
        targets = states[:, :2 * n]
        normal = self.proj_out(self.norm_out(targets, time))[:, :n]
        height = self.height_velocity_head(targets, time)[:, n:]
        ratio = self.scale_token(states[:, 2 * n])

        def unpack(x):
            return x.transpose(1, 2).reshape(b, 128, h, w)

        return unpack(normal), unpack(height), ratio


def alpha_long_side(alpha: Tensor) -> Tensor:
    """Inclusive bounding-box extent for byte alpha [B,H,W]. Empty sprites give 0."""
    mask = alpha >= 128

    def extent(line):
        idx = torch.arange(line.shape[1], device=line.device)
        start = torch.where(line, idx, line.shape[1]).amin(1)
        end = (line * (idx + 1)).amax(1)
        return (end - start).clamp_min(0)

    return torch.maximum(extent(mask.any(1)), extent(mask.any(2))).float()


class LatentStats(nn.Module):
    """Frozen per-channel statistics of a packed VAE latent."""

    def __init__(self, bn):
        super().__init__()
        self.register_buffer("mean", bn.running_mean.view(1, -1, 1, 1))
        self.register_buffer("std", (bn.running_var + bn.eps).sqrt().view(1, -1, 1, 1))


class IsoLift(nn.Module):
    """The deployed network keeps one encoder and two field-specific decoders."""

    def __init__(self, dit, rgb_vae, normal_vae, height_vae):
        super().__init__()
        self.dit = dit
        self.encoder = rgb_vae.encoder
        self.quant_conv = rgb_vae.quant_conv or nn.Identity()
        self.stats = nn.ModuleDict({"rgb": LatentStats(rgb_vae.bn)})
        self.decoders = nn.ModuleDict()
        for role, vae in (("normal", normal_vae), ("height", height_vae)):
            self.stats[role] = LatentStats(vae.bn)
            self.decoders[role] = nn.ModuleDict({
                "post_quant_conv": vae.post_quant_conv or nn.Identity(),
                "decoder": vae.decoder,
            })

    @classmethod
    def empty(cls):
        """Create the full architecture on meta without allocating weight storage."""
        with torch.device("meta"):
            return cls(GeometryTransformer(), AutoencoderKLFlux2(), AutoencoderKLFlux2(),
                       AutoencoderKLFlux2(in_channels=1, out_channels=1))

    @classmethod
    def from_pretrained(cls, path, *, device="cpu", low_vram=True):
        """Load the single H1 safetensors file. Stream blocks by default on CUDA."""
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU or CUDA device")
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("architecture") != "IsoLift-H1" or meta.get("step") != "28921":
                raise ValueError("Expected IsoLift-H1 step 28921")
        model = cls.empty()
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True, assign=True)
        model.requires_grad_(False).eval()
        # On macOS, FP32 uses Accelerate while BF16 may use a slow software kernel.
        if device.type == "cuda" or sys.platform == "darwin":
            dtype = torch.float32
            # Older NVIDIA GPUs lack native BF16. Preserve exponent range in FP32.
            if device.type == "cuda":
                with torch.cuda.device(device):
                    if torch.cuda.is_bf16_supported(including_emulation=False):
                        dtype = torch.bfloat16
            if low_vram:
                # Keep the largest weights mapped on CPU. Cast only the active layer.
                streamed = {"transformer_blocks", "single_transformer_blocks",
                            "double_stream_modulation_img", "extra_stream_modulations",
                            "single_stream_modulation"}
                for name, child in model.dit.named_children():
                    if name not in streamed:
                        child.to(device=device, dtype=dtype)
                model.stats.to(device)
            else:
                model.dit.to(device=device, dtype=dtype)
                model.to(device)
        return model

    def encode_rgb(self, rgb):
        encoded = run_layer(self.encoder, rgb.device, rgb * 2 - 1)
        moments = run_layer(self.quant_conv, rgb.device, encoded)
        mean, _ = moments.chunk(2, dim=1)
        # The final replay rounds the posterior mode to the RGB cache precision.
        packed = F.pixel_unshuffle(mean.half().float(), 2)
        stats = self.stats["rgb"]
        return (packed - stats.mean) / stats.std

    def decode(self, role, z):
        stats = self.stats[role]
        latent = F.pixel_shuffle(z.float() * stats.std + stats.mean, 2)
        layers = self.decoders[role]
        latent = run_layer(layers["post_quant_conv"], z.device, latent)
        return run_layer(layers["decoder"], z.device, latent).float()

    @torch.inference_mode()
    def forward(self, rgba: Tensor) -> dict[str, Tensor]:
        """Return normal [B,3,H,W], height and elevation_px [B,1,H,W],
        scale_ratio and span_px [B]. Heights are relative to the visible minimum.
        """
        if rgba.ndim != 4 or rgba.size(1) != 4 or any(s == 0 or s % 16 for s in rgba.shape[-2:]):
            raise ValueError("Expected BCHW RGBA with height and width divisible by 16")
        rgba = rgba.to(self.dit.x_embedder.weight.device)
        if rgba.dtype == torch.uint8:
            alpha, rgba = rgba[:, 3], rgba.float() / 255
        elif rgba.is_floating_point():
            rgba = rgba.float()
            alpha = (rgba[:, 3] * 255).round().clamp(0, 255).byte()
        else:
            raise TypeError("Expected uint8 or floating-point RGBA")

        rgb = self.encode_rgb(rgba[:, :3])
        bf16 = self.dit.x_embedder.weight.dtype == torch.bfloat16
        with torch.autocast(rgba.device.type, dtype=torch.bfloat16) if bf16 else nullcontext():
            normal_z, height_z, ratio = self.dit(rgb, rgba)
            normal = self.decode("normal", normal_z)
            raw = self.decode("height", height_z)

        # H1 reserves code 0 for background. Match the signed intermediate in evaluation.
        signed = 2 * (((raw + 1) * 0.5 - 0.02) / 0.96) - 1
        height = (signed + 1) * 0.5
        span = ratio * alpha_long_side(alpha)
        return {
            "normal": F.normalize(normal, dim=1, eps=1e-6),
            "height": height,
            "scale_ratio": ratio,
            "span_px": span,
            "elevation_px": height * span[:, None, None, None],
        }


if __name__ == "__main__":
    network = IsoLift.empty()
    print(network)
    print(f"Total parameters: {sum(p.numel() for p in network.parameters()):,}")
