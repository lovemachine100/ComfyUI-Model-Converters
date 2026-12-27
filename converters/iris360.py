"""iris-360 (diffusers Flux2Transformer2DModel, 4 shards) -> one BFL-layout safetensors that UNETLoader reads.

Key mapping: ComfyUI core `comfy.utils.flux_to_diffusers` (qkv concatenation order, norm_out scale/shift swap),
plus the five time_in / modulation keys and the `.scale` norm names that the core table does not cover
(taken from the inverse of diffusers' convert_flux2_transformer_checkpoint_to_diffusers table).
Tensors are written one at a time, so RAM use stays small. CPU only.
"""
import glob
import json
import os
import struct

REPO_ID = "speridlabs/iris-360"
REVISION = "062d32569f5299e904003916be7141e9cce19244"
VARIANTS = {
    "Iris-360-fast": {
        "files": [f"Iris-360-fast/diffusion_pytorch_model-0000{i}-of-00004.safetensors" for i in range(1, 5)],
        "output": "iris360_fast_bf16.safetensors",
        "bytes": 18_157_185_512,
    },
}
ARCH = {"depth": 8, "depth_single_blocks": 24, "hidden_size": 4096}


def convert(src_dir: str, dst: str, variant: str = "Iris-360-fast", progress=None) -> dict:
    import torch
    import comfy.utils
    from safetensors import safe_open

    shards = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
    if not shards:
        raise RuntimeError(f"no .safetensors in {src_dir}")
    handles = [safe_open(p, framework="pt", device="cpu") for p in shards]
    where = {}
    for h in handles:
        for k in h.keys():
            if k in where:
                raise RuntimeError(f"duplicate key across shards: {k}")
            where[k] = h

    key_map = comfy.utils.flux_to_diffusers(dict(ARCH))
    for i, n in (("linear_1", "in_layer"), ("linear_2", "out_layer")):
        key_map[f"time_guidance_embed.timestep_embedder.{i}.weight"] = f"time_in.{n}.weight"
    for n in ("double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation"):
        key_map[f"{n}.linear.weight"] = f"{n}.lin.weight"

    plan = {}  # output key -> [(offset, source key, transform)]
    for src in where:
        if src not in key_map:
            raise RuntimeError(f"unknown key in source (layout changed?): {src}")
        t = key_map[src]
        if isinstance(t, str):
            out_key, offset, fun = t, None, None
        else:
            out_key, offset, fun = t[0], t[1], (t[2] if len(t) > 2 else None)
        out_key = out_key.replace("_norm.weight", "_norm.scale")
        plan.setdefault(out_key, []).append((offset, src, fun))

    header, pos = {}, 0
    for out_key in sorted(plan):
        parts = sorted(plan[out_key], key=lambda p: p[0][1] if p[0] else 0)
        plan[out_key] = parts
        slices = [where[s].get_slice(s) for _, s, _ in parts]
        if not all(s.get_dtype() == "BF16" for s in slices):
            raise RuntimeError(f"expected BF16 source for {out_key}")
        shape = list(slices[0].get_shape())
        if parts[0][0] is not None:
            cursor = 0
            for (off, _, _), s in zip(parts, slices):
                sh = s.get_shape()
                if not (off[0] == 0 and off[1] == cursor and sh[0] == off[2] and sh[1:] == shape[1:]):
                    raise RuntimeError(f"unexpected slice layout for {out_key}: {off} {sh}")
                cursor += sh[0]
            shape[0] = cursor
        elif len(parts) != 1:
            raise RuntimeError(f"several sources map to {out_key}")
        n = 2
        for d in shape:
            n *= d
        header[out_key] = {"dtype": "BF16", "shape": shape, "data_offsets": [pos, pos + n]}
        pos += n

    header["__metadata__"] = {
        "format": "pt",
        "source": f"{REPO_ID} {variant} @ {REVISION}",
        "license": "Iris 360 DEV Noncommercial Open Weights License + FLUX Non-Commercial License v2.1 (weights: noncommercial)",
        "modification": "diffusers to BFL key layout conversion; qkv concatenated; norm_out scale/shift swapped",
    }
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    tmp = dst + ".tmp"
    keys = sorted(plan)
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for out_key in keys:
            ts = []
            for _, src, fun in plan[out_key]:
                x = where[src].get_tensor(src)
                ts.append(fun(x) if fun else x)
            x = torch.cat(ts, 0) if len(ts) > 1 else ts[0]
            if list(x.shape) != header[out_key]["shape"] or x.dtype != torch.bfloat16:
                raise RuntimeError(f"shape/dtype mismatch while writing {out_key}")
            f.write(memoryview(x.contiguous().reshape(-1).view(torch.uint8).numpy()))
            if progress:
                progress(1, len(keys))
        if f.tell() != 8 + len(blob) + pos:
            raise RuntimeError("written size does not match the header")
        f.flush()
        os.fsync(f.fileno())
    del handles, where
    os.replace(tmp, dst)
    return {"shards": len(shards), "source_keys": sum(len(p) for p in plan.values()), "output_keys": len(plan),
            "bytes": os.path.getsize(dst)}
