# Third-party notices

Nothing below is bundled in this repository. These are the projects the code calls at run time or whose
key names it follows.

| Project | License | How it is used |
|---|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | GPL-3.0 | `comfy.utils.flux_to_diffusers`, `comfy.utils.ProgressBar` and `folder_paths` are called at run time. No ComfyUI code is included. |
| [huggingface/diffusers](https://github.com/huggingface/diffusers) | Apache-2.0, Copyright 2025 The HuggingFace Inc. team | `converters/iris360.py` follows, in reverse, part of the table in `convert_flux2_transformer_checkpoint_to_diffusers` (see NOTICE). |
| [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) | MIT, Copyright (c) 2025 Meituan | Source key format read by `converters/longcat_avatar16.py`. No code is copied. |
| [kijai/ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) | Apache-2.0 | Output key names of `converters/longcat_avatar16.py`. No code is copied. |
| [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | GPL-3.0 | `converters/drama3.py` runs its `tools/convert.py` as a separate process and passes only file paths and options. No code or constants from it are included. It must be installed separately. |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 | Used to download the original files. Not bundled. |
