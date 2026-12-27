"""Drama 3 fine-tunes published as Hugging Face shards -> one file that ComfyUI-Drama3 loads.

This module does not contain any conversion logic. It runs `tools/convert.py` of the installed
ComfyUI-Drama3 node pack (https://github.com/PedroMarinhoDev/ComfyUI-Drama3, GPL-3.0) as a separate process and only
passes file paths and options to it. Install that pack first. The expert weights stay FP8 and the dense
weights stay BF16, so nothing is re-quantized. CPU only; needs about 40 GB of free RAM.
"""
import os
import subprocess
import sys

VARIANTS = {
    "Drama-3-Japanese-v2": {
        "repo_id": "Aratako/Drama-3-Japanese-v2",
        "revision": "32612a380cceede02ef940b89c48e32336ac5d40",
        "files": [f"model-0000{i}-of-00008.safetensors" for i in range(1, 9)] + ["config.json", "model.safetensors.index.json"],
        "output": "drama3_japanese_v2_fp8_bf16.safetensors",
        "bytes": 39_000_000_000,
    },
}
PACK_DIRNAMES = ("ComfyUI-Drama3", "drama3")  # git clone name / Comfy registry id


def find_pack_script() -> str:
    import folder_paths

    for root in folder_paths.get_folder_paths("custom_nodes"):
        for name in PACK_DIRNAMES:
            script = os.path.join(root, name, "tools", "convert.py")
            if os.path.isfile(script):
                return script
    raise RuntimeError(
        "[Model Converters] ComfyUI-Drama3 is not installed (custom_nodes/ComfyUI-Drama3/tools/convert.py not found). "
        "Install that node pack first: this converter runs its convert.py."
    )


def _remove(*paths) -> None:
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def convert(src_dir: str, dst: str, progress=None) -> dict:
    import folder_paths

    script = find_pack_script()
    tmp = dst + ".tmp"
    leftovers = (tmp, tmp + ".part")  # the pack writes to "<out>.part" first
    _remove(*leftovers)
    # The pack imports `comfy`, so the child process must find the ComfyUI folder (the portable build has it in
    # its ._pth file; a venv install does not).
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.abspath(folder_paths.__file__)), env.get("PYTHONPATH")]))
    cmd = [sys.executable, script, "model", src_dir, tmp, "--format", "fp8", "--dense", "bf16", "--device", "cpu"]
    print("[Model Converters] running:", " ".join(cmd))
    ok = False
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 or not os.path.isfile(tmp):
            raise RuntimeError(f"[Model Converters] ComfyUI-Drama3 convert.py failed ({result.returncode}): {result.stderr[-1500:]}")
        os.replace(tmp, dst)
        ok = True
    finally:
        if not ok:
            _remove(*leftovers)
    if progress:
        progress(1, 1)
    return {"bytes": os.path.getsize(dst), "tool": "ComfyUI-Drama3 tools/convert.py (fp8 experts, bf16 dense)"}
