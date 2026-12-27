"""One node per model family. Each node downloads the original weights (optional), converts them on CPU,
and writes the result into the standard ComfyUI models folder. If the output already exists it does nothing."""
import os

import comfy.utils

from . import common
from .converters import drama3, iris360, longcat_avatar16, mtvedit_h3

CATEGORY = "model converters"
COMMON_INPUTS = {
    "download": ("BOOLEAN", {"default": True, "tooltip": "Download the original files from Hugging Face when they are missing."}),
    "overwrite": ("BOOLEAN", {"default": False, "tooltip": "Convert again even if the output file already exists."}),
    "delete_source": ("BOOLEAN", {"default": False, "tooltip": "Delete the original files this conversion used after it succeeds. Other files in the folder are kept."}),
}


def _bar():
    state = {"bar": None}

    def step(n, total):
        if state["bar"] is None:
            state["bar"] = comfy.utils.ProgressBar(total)
        state["bar"].update(n)

    return step


class _Base:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def _run(self, *, name, repo_id, revision, files, src_arg, kind, output, need_bytes, fn, download, overwrite, delete_source):
        dst = os.path.join(common.model_dir(kind), output)
        if os.path.isfile(dst) and not overwrite:
            msg = f"already exists, nothing to do: models/{kind}/{output}"
            print(f"[Model Converters] {msg}")
            return (msg,)
        src_root = common.source_dir(name)
        common.ensure_source(repo_id, files, src_root, download, revision)
        common.check_free_space(dst, need_bytes)
        info = fn(os.path.join(src_root, src_arg), dst, progress=_bar())
        if delete_source:
            common.cleanup_source(src_root, files)
        msg = f"wrote models/{kind}/{output} ({info['bytes'] / 2**30:.2f} GiB) {info}"
        print(f"[Model Converters] {msg}")
        return (msg,)


class ConvertIris360(_Base):
    DESCRIPTION = "speridlabs/iris-360 (diffusers, 4 shards) -> one safetensors for Load Diffusion Model. Noncommercial weights."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"variant": (list(iris360.VARIANTS),), **COMMON_INPUTS}}

    def run(self, variant, download, overwrite, delete_source):
        v = iris360.VARIANTS[variant]
        return self._run(name="iris-360", repo_id=iris360.REPO_ID, revision=iris360.REVISION, files=v["files"],
                         src_arg=variant, kind="diffusion_models", output=v["output"], need_bytes=v["bytes"],
                         fn=lambda s, d, progress: iris360.convert(s, d, variant, progress),
                         download=download, overwrite=overwrite, delete_source=delete_source)


class ConvertLongCatAvatar16(_Base):
    DESCRIPTION = "meituan-longcat/LongCat-Video-Avatar-1.6 official DiT / LoRA -> key names ComfyUI reads."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"target": (list(longcat_avatar16.TARGETS),), **COMMON_INPUTS}}

    def run(self, target, download, overwrite, delete_source):
        t = longcat_avatar16.TARGETS[target]
        is_dit = target == "DiT"
        return self._run(name="LongCat-Video-Avatar-1.6", repo_id=longcat_avatar16.REPO_ID, revision=longcat_avatar16.REVISION, files=t["files"],
                         src_arg="base_model" if is_dit else t["files"][0], kind=t["kind"], output=t["output"],
                         need_bytes=t["bytes"],
                         fn=longcat_avatar16.convert_dit if is_dit else longcat_avatar16.convert_lora,
                         download=download, overwrite=overwrite, delete_source=delete_source)


class ConvertMTVEditH3(_Base):
    DESCRIPTION = "lovartai/MTVEdit-H3 LoRA (diffusers keys) -> ComfyUI MiniMax H3 LoRA."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(COMMON_INPUTS)}

    def run(self, download, overwrite, delete_source):
        return self._run(name="MTVEdit-H3", repo_id=mtvedit_h3.REPO_ID, revision=mtvedit_h3.REVISION, files=mtvedit_h3.FILES,
                         src_arg=mtvedit_h3.FILES[0], kind="loras", output=mtvedit_h3.OUTPUT, need_bytes=mtvedit_h3.BYTES,
                         fn=mtvedit_h3.convert, download=download, overwrite=overwrite, delete_source=delete_source)


class ConvertDrama3(_Base):
    DESCRIPTION = ("Drama 3 fine-tune shards (Hugging Face) -> one file for ComfyUI-Drama3. Runs the convert.py of the installed "
                   "ComfyUI-Drama3 pack as a separate process. About 40 GB download, 40 GB output, 40 GB RAM.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"variant": (list(drama3.VARIANTS),), **COMMON_INPUTS}}

    def run(self, variant, download, overwrite, delete_source):
        v = drama3.VARIANTS[variant]
        return self._run(name=variant, repo_id=v["repo_id"], revision=v["revision"], files=v["files"],
                         src_arg="", kind="diffusion_models", output=v["output"], need_bytes=v["bytes"],
                         fn=drama3.convert, download=download, overwrite=overwrite, delete_source=delete_source)


NODE_CLASS_MAPPINGS = {
    "ModelConvertDrama3": ConvertDrama3,
    "ModelConvertIris360": ConvertIris360,
    "ModelConvertLongCatAvatar16": ConvertLongCatAvatar16,
    "ModelConvertMTVEditH3": ConvertMTVEditH3,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ModelConvertDrama3": "Convert Drama 3 fine-tune (HF shards -> ComfyUI-Drama3)",
    "ModelConvertIris360": "Convert iris-360 (diffusers -> ComfyUI)",
    "ModelConvertLongCatAvatar16": "Convert LongCat-Video-Avatar 1.6 (official -> ComfyUI)",
    "ModelConvertMTVEditH3": "Convert MTVEdit-H3 LoRA (diffusers -> ComfyUI)",
}
