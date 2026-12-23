"""Local inference for the released MotionFix TMED checkpoint (see THIRD_PARTY.md)."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tmed_pose import decode, encode

ROOT = Path(__file__).resolve().parents[1] / "data/tmed"


def available():
    return all(
        (ROOT / name).is_file() for name in ("model.safetensors", "tokenizer.json")
    )


@lru_cache(maxsize=1)
def load_model():
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizerFast

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = load_file(ROOT / "model.safetensors", device=device)

    def bind(module, prefix):
        state = {
            k.removeprefix(prefix): v
            for k, v in weights.items()
            if k.startswith(prefix)
        }
        module.load_state_dict(state, assign=True)
        return module.eval()

    tokenizer = CLIPTokenizerFast(tokenizer_file=str(ROOT / "tokenizer.json"))
    text = bind(
        CLIPTextModel(
            CLIPTextConfig(
                hidden_size=768,
                intermediate_size=3072,
                num_hidden_layers=12,
                num_attention_heads=12,
            )
        ),
        "text_encoder.text_model.",
    )
    encoder = bind(
        nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                512, 4, 1024, activation="gelu", batch_first=True
            ),
            8,
            enable_nested_tensor=False,
        ),
        "denoiser.encoder.",
    )
    time = bind(
        nn.Sequential(nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512)),
        "denoiser.embed_timestep.time_embed.",
    )
    freq = torch.exp(torch.arange(0, 512, 2, device=device) * (-math.log(10000) / 512))
    phase = torch.arange(1024, device=device)[:, None] * freq
    positions = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)

    def project(name, x):
        key = "denoiser." + name
        return nn.functional.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    @torch.inference_mode()
    def predict(features, prompt, seed):
        tokens = tokenizer(
            ["", "", prompt], padding="max_length", max_length=77, truncation=False
        )
        if len(tokens.input_ids[-1]) > 77:
            raise ValueError("Shorten the MotionFix prompt to 75 CLIP tokens.")
        tokens.convert_to_tensors("pt")
        context = project(
            "emb_proj", text(tokens.input_ids.to(device)).last_hidden_state
        )
        mean, scale = weights["mean"], 2 * (weights["std"] + 1e-5)
        source = (
            torch.as_tensor(features, dtype=torch.float32, device=device) - mean
        ) / scale
        frames = len(source)
        # Batch unconditional, motion-only and joint text plus motion conditions.
        motion = project("pose_proj_in_source", source)
        condition = torch.cat(
            [
                context,
                torch.stack([torch.zeros_like(motion), motion, motion]),
                weights["denoiser.sep_token"].expand(3, 1, -1),
            ],
            dim=1,
        )
        mask = torch.zeros(
            3, 1 + condition.size(1) + frames, dtype=torch.bool, device=device
        )
        mask[:, 1:78] = ~tokens.attention_mask.to(device).bool()
        rng = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(source.shape, device=device, generator=rng)

        # Source-initialized spaced diffusion on the 300-step squared cosine schedule.
        t = np.linspace(0, 1, 301)
        curve = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
        alpha = np.r_[1, np.cumprod(np.maximum(curve[1:] / curve[:-1], 0.001))]
        schedule = np.linspace(110, 1, 16).round().astype(int)
        noise = (
            math.sqrt(alpha[schedule[0]]) * source
            + math.sqrt(1 - alpha[schedule[0]]) * noise
        )
        for step, nxt in zip(schedule, [*schedule[1:], 0]):
            tick = time(positions[step - 1]).expand(3, 1, -1)
            target = project("pose_proj_in_target", noise).expand(3, -1, -1)
            seq = torch.cat([tick, condition, target], dim=1)
            hidden = encoder(seq + positions[: seq.size(1)], src_key_padding_mask=mask)
            empty, walking, full = project("pose_proj_out", hidden[:, -frames:])
            # Keep some of the source at each step to reduce gait collapse.
            clean = torch.lerp(
                source, empty + 2 * (walking - empty) + 4 * (full - walking), 0.72
            )
            residual = (noise - math.sqrt(alpha[step]) * clean) / math.sqrt(
                1 - alpha[step]
            )
            variance = (
                (1 - alpha[nxt]) / (1 - alpha[step]) * (1 - alpha[step] / alpha[nxt])
            )
            noise = (
                math.sqrt(alpha[nxt]) * clean
                + math.sqrt(max(0, 1 - alpha[nxt] - variance)) * residual
                + math.sqrt(variance)
                * torch.randn(source.shape, device=device, generator=rng)
            )
        return (noise * scale + mean).cpu().numpy()

    return predict


def edit(poses, parents, prompt, seed):
    return decode(load_model()(encode(poses), prompt, seed), poses, parents)
