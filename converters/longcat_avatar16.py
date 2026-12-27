"""LongCat-Video-Avatar 1.6 official weights -> the key names ComfyUI (core and WanVideoWrapper) reads.

DiT: 6 shards with fused qkv / kv_linear -> one bf16 safetensors with split q, k, v (pure byte copy, small RAM).
LoRA: official `lora___lorahyphen___...` keys with fused down weights -> standard lora_down / lora_up / alpha keys.
CPU only.
"""
import json
import os
import re
import struct

REPO_ID = "meituan-longcat/LongCat-Video-Avatar-1.6"
REVISION = "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"
DIT_FILES = ["base_model/diffusion_pytorch_model.safetensors.index.json"] + [
    f"base_model/diffusion_pytorch_model-0000{i}-of-00006.safetensors" for i in range(1, 7)
]
TARGETS = {
    "DiT": {"files": DIT_FILES, "kind": "diffusion_models", "output": "LongCat-Avatar-16_bf16.safetensors",
            "bytes": 31_706_036_856},
    "LoRA A (DMD)": {"files": ["loraA/lora.safetensors"], "kind": "loras",
                     "output": "LongCat-Avatar-16_loraA_bf16.safetensors", "bytes": 1_261_613_608},
    "LoRA B (OPSD)": {"files": ["loraB/lora.safetensors"], "kind": "loras",
                      "output": "LongCat-Avatar-16_loraB_bf16.safetensors", "bytes": 1_261_613_608},
}
SEP = "___lorahyphen___"


def map_name(n: str):
    """official key -> [(new key, part index, number of parts)]; parts > 1 means split dim 0 equally."""
    if n.startswith("audio_proj."):
        return [("multitalk_audio_proj." + n[len("audio_proj."):], 0, 1)]
    m = re.match(r"blocks\.(\d+)\.(.*)$", n)
    if m:
        i, r = m.groups()
        p = f"blocks.{i}."
        if r.startswith("adaLN_modulation."):
            return [(p + "modulation." + r[len("adaLN_modulation."):], 0, 1)]
        if r.startswith("audio_adaLN_modulation."):
            return [(p + "audio_modulation." + r[len("audio_adaLN_modulation."):], 0, 1)]
        if r.startswith("audio_cross_attn.") or r.startswith("ffn."):
            return [(p + r, 0, 1)]
        m2 = re.match(r"attn\.qkv\.(weight|bias)$", r)
        if m2:
            return [(p + f"self_attn.{x}.{m2.group(1)}", j, 3) for j, x in enumerate("qkv")]
        m2 = re.match(r"attn\.proj\.(weight|bias)$", r)
        if m2:
            return [(p + f"self_attn.o.{m2.group(1)}", 0, 1)]
        m2 = re.match(r"attn\.(q|k)_norm\.weight$", r)
        if m2:
            return [(p + f"self_attn.norm_{m2.group(1)}.weight", 0, 1)]
        m2 = re.match(r"cross_attn\.q_linear\.(weight|bias)$", r)
        if m2:
            return [(p + f"cross_attn.q.{m2.group(1)}", 0, 1)]
        m2 = re.match(r"cross_attn\.kv_linear\.(weight|bias)$", r)
        if m2:
            return [(p + f"cross_attn.{x}.{m2.group(1)}", j, 2) for j, x in enumerate("kv")]
        m2 = re.match(r"cross_attn\.proj\.(weight|bias)$", r)
        if m2:
            return [(p + f"cross_attn.o.{m2.group(1)}", 0, 1)]
        m2 = re.match(r"cross_attn\.(q|k)_norm\.weight$", r)
        if m2:
            return [(p + f"cross_attn.norm_{m2.group(1)}.weight", 0, 1)]
        m2 = re.match(r"pre_video_crs_attn_norm\.(weight|bias)$", r)
        if m2:
            return [(p + f"norm_x.{m2.group(1)}", 0, 1)]
        m2 = re.match(r"pre_crs_attn_norm\.(weight|bias)$", r)
        if m2:
            return [(p + f"norm3.{m2.group(1)}", 0, 1)]
        raise KeyError(n)
    if n.startswith("final_layer.adaLN_modulation."):
        return [("head.modulation." + n[len("final_layer.adaLN_modulation."):], 0, 1)]
    if n.startswith("final_layer.linear."):
        return [("head.head." + n[len("final_layer.linear."):], 0, 1)]
    if n.startswith("t_embedder.mlp."):
        return [("time_embedding.mlp." + n[len("t_embedder.mlp."):], 0, 1)]
    if n.startswith("x_embedder.proj."):
        return [("patch_embedding." + n[len("x_embedder.proj."):], 0, 1)]
    m = re.match(r"y_embedder\.y_proj\.(\d+)\.(weight|bias)$", n)
    if m:
        return [(f"text_embedding.{m.group(1)}.{m.group(2)}", 0, 1)]
    raise KeyError(n)


def convert_dit(src_dir: str, dst: str, progress=None) -> dict:
    """src_dir = the folder that holds diffusion_pytorch_model.safetensors.index.json and the 6 shards."""
    idx = json.load(open(os.path.join(src_dir, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    hdrs = {}
    for f in sorted(set(idx.values())):
        with open(os.path.join(src_dir, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            hdrs[f] = (h, 8 + n)
    plan = []  # (new name, shape, file, absolute start, byte length)
    for name, f in idx.items():
        h, base = hdrs[f]
        v = h[name]
        if v["dtype"] != "BF16":
            raise RuntimeError(f"expected BF16 for {name}, got {v['dtype']}")
        s, e = v["data_offsets"]
        length = e - s
        for new_name, j, parts in map_name(name):
            if v["shape"][0] % parts or length % parts:
                raise RuntimeError(f"cannot split {name} into {parts}")
            shape = list(v["shape"])
            shape[0] //= parts
            plan.append((new_name, shape, f, base + s + j * (length // parts), length // parts))
    if len({p[0] for p in plan}) != len(plan):
        raise RuntimeError("duplicate output names")
    plan.sort(key=lambda p: p[0])
    header, off = {}, 0
    for new_name, shape, f, a, length in plan:
        header[new_name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + length]}
        off += length
    header["__metadata__"] = {"format": "pt", "source": f"{REPO_ID} base_model",
                              "modification": "fused qkv / kv_linear split into q, k, v; keys renamed"}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    tmp = dst + ".tmp"
    done = 0
    with open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        cur = None
        for new_name, shape, f, a, length in plan:
            if cur is None or cur[0] != f:
                if cur:
                    cur[1].close()
                cur = (f, open(os.path.join(src_dir, f), "rb"))
            cur[1].seek(a)
            rem = length
            while rem:
                b = cur[1].read(min(rem, 64 << 20))
                if not b:
                    raise RuntimeError(f"unexpected end of file in {f}")
                out.write(b)
                rem -= len(b)
            done += 1
            if progress:
                progress(1, len(plan))
        if cur:
            cur[1].close()
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dst)
    return {"tensors": len(plan), "bytes": os.path.getsize(dst)}


def _lora_groups(keys):
    g = {}
    for k in keys:
        m = re.match(r"lora" + SEP + r"(.+)\.(alpha_scale|lora_down\.weight|lora_up\.weight|lora_up\.blocks\.(\d+)\.weight)$", k)
        if not m:
            raise KeyError(k)
        mod = m.group(1).replace(SEP, ".")
        kind = m.group(2)
        d = g.setdefault(mod, {"ups": {}})
        if kind == "alpha_scale":
            d["alpha"] = k
        elif kind == "lora_down.weight":
            d["down"] = k
        elif kind == "lora_up.weight":
            d["ups"][0] = k
        else:
            d["ups"][int(m.group(3))] = k
    return g


def convert_lora(src_file: str, dst: str, progress=None) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    res = {}
    with safe_open(src_file, "pt", device="cpu") as f:
        groups = _lora_groups(list(f.keys()))
        for mod, d in groups.items():
            outs = [(n[: -len(".weight")], j, parts) for n, j, parts in map_name(mod + ".weight")]
            down = f.get_tensor(d["down"])
            alpha = f.get_tensor(d["alpha"])
            if down.shape[0] % len(outs):
                raise RuntimeError(f"cannot split lora_down of {mod}")
            r = down.shape[0] // len(outs)
            if len(d["ups"]) != len(outs):
                raise RuntimeError(f"unexpected number of lora_up tensors for {mod}")
            for name, j, parts in outs:
                up = f.get_tensor(d["ups"][j] if len(outs) > 1 else d["ups"][0])
                if up.shape[1] != r:
                    raise RuntimeError(f"rank mismatch in {mod}")
                k = f"diffusion_model.{name}"
                res[k + ".lora_down.weight"] = down[j * r:(j + 1) * r].to(torch.bfloat16).contiguous()
                res[k + ".lora_up.weight"] = up.to(torch.bfloat16).contiguous()
                res[k + ".alpha"] = (alpha * r).reshape(()).to(torch.bfloat16).contiguous()
            if progress:
                progress(1, len(groups))
    tmp = dst + ".tmp"
    save_file(res, tmp, metadata={"format": "pt", "source": f"{REPO_ID} {os.path.basename(os.path.dirname(src_file))}/lora.safetensors",
                                  "modification": "fused lora_down split per q/k/v; keys renamed; alpha = alpha_scale * rank; bf16"})
    os.replace(tmp, dst)
    return {"tensors": len(res), "bytes": os.path.getsize(dst)}
