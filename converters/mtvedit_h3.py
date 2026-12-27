"""MTVEdit-H3 LoRA (diffusers / PEFT keys) -> ComfyUI MiniMax H3 LoRA keys.

to_q / to_k / to_v are fused into qkv_proj (lora_A stacked, lora_B block-diagonal), to_out.0 -> out_proj,
ff.net.2 -> mlp.fc2, `diffusion_model.` prefix, bf16. rank 32 / alpha 32, so no alpha key is written (scale 1).
CPU only.
"""
import os

REPO_ID = "lovartai/MTVEdit-H3"
REVISION = "836dccb13797d4f71bae36b868ca2d4d78371178"
FILES = ["mtvedit_h3_ref2va_v1.0.safetensors"]
OUTPUT = "mtvedit_h3_ref2va_v1.0_comfy_bf16.safetensors"
BYTES = 361_305_048


def convert(src_file: str, dst: str, progress=None) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    sd = load_file(src_file)
    out, used = {}, set()
    blocks = 1 + max(int(k.split(".")[2]) for k in sd)
    for n in range(blocks):
        p = f"transformer.transformer_blocks.{n}.attn."
        a = [sd[p + f"to_{x}.lora_A.weight"] for x in "qkv"]
        b = [sd[p + f"to_{x}.lora_B.weight"] for x in "qkv"]
        used.update(p + f"to_{x}.lora_{y}.weight" for x in "qkv" for y in "AB")
        out[f"diffusion_model.blocks.{n}.attn.qkv_proj.lora_A.weight"] = torch.cat(a, 0)
        out[f"diffusion_model.blocks.{n}.attn.qkv_proj.lora_B.weight"] = torch.block_diag(*b)
        for ab in "AB":
            k = p + f"to_out.0.lora_{ab}.weight"
            out[f"diffusion_model.blocks.{n}.attn.out_proj.lora_{ab}.weight"] = sd[k]
            used.add(k)
            k = f"transformer.transformer_blocks.{n}.ff.net.2.lora_{ab}.weight"
            out[f"diffusion_model.blocks.{n}.mlp.fc2.lora_{ab}.weight"] = sd[k]
            used.add(k)
        if progress:
            progress(1, blocks)
    left = set(sd) - used
    if left:
        raise RuntimeError(f"unconverted keys (layout changed?): {sorted(left)[:5]}")
    out = {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}
    tmp = dst + ".tmp"
    save_file(out, tmp, metadata={
        "conversion": "qkv block-diag fused; to_out.0->out_proj; ff.net.2->mlp.fc2; diffusion_model prefix; bf16; no alpha (rank32/alpha32 -> scale 1)",
        "source": REPO_ID})
    os.replace(tmp, dst)
    return {"blocks": blocks, "source_keys": len(sd), "output_keys": len(out), "bytes": os.path.getsize(dst)}
