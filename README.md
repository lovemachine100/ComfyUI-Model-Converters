# ComfyUI-Model-Converters

Nodes that turn original model weights into files ComfyUI can load. Each node downloads the original files
(optional), converts them on CPU, and writes the result into the standard `ComfyUI/models/...` folder.
No extra pip packages.

## Install

```
cd ComfyUI\custom_nodes
git clone https://github.com/lovemachine100/ComfyUI-Model-Converters.git
```

## Nodes (category `model converters`)

| Node | Source | Output |
|---|---|---|
| Convert iris-360 | `speridlabs/iris-360` Iris-360-fast (diffusers, 4 shards, 18 GB) | `models/diffusion_models/iris360_fast_bf16.safetensors` |
| Convert LongCat-Video-Avatar 1.6 | `meituan-longcat/LongCat-Video-Avatar-1.6` DiT (6 shards, 32 GB) / LoRA A (DMD) / LoRA B (OPSD) | `models/diffusion_models/LongCat-Avatar-16_bf16.safetensors`, `models/loras/LongCat-Avatar-16_loraA_bf16.safetensors`, `..._loraB_bf16.safetensors` |
| Convert MTVEdit-H3 LoRA | `lovartai/MTVEdit-H3` (447 MB) | `models/loras/mtvedit_h3_ref2va_v1.0_comfy_bf16.safetensors` |
| Convert Drama 3 fine-tune | `Aratako/Drama-3-Japanese-v2` (8 shards, 40 GB). Needs the [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) pack (install it with `git clone`): this node runs its `tools/convert.py` as a separate process | `models/diffusion_models/drama3_japanese_v2_fp8_bf16.safetensors` |

Inputs shared by all nodes:

- `download`: fetch missing original files from Hugging Face into `ComfyUI/models/convert_sources/<name>/`
- `overwrite`: convert again even if the output exists (otherwise the node returns at once)
- `delete_source`: remove the original files this conversion used after it succeeds (other files in the folder are kept)

Workflows are in `workflows/` (one per node). Run once, then press R so loaders list the new file.

## Notes

- Disk: the original and the converted file exist side by side until you delete the source.
- A node stops with an error when the source layout is not what it expects (unknown key, dtype, shard count).

## License

The code in this repository is Apache-2.0. That does **not** extend to the model
weights the nodes download or to the converted files. Downloading a model through
a node means you accept that model's license.

| Node | Model license | Notes |
|---|---|---|
| [iris-360](https://huggingface.co/speridlabs/iris-360) | Iris 360 DEV Noncommercial Open Weights License + FLUX Non-Commercial License v2.1 | Noncommercial, non-production use only, regardless of revenue. No hosted service or API, even free. Outputs may be used commercially, but not if you generate them for sale or client work. |
| [LongCat-Video-Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6) | MIT | Keep the Meituan copyright and MIT notice if you redistribute. |
| [MTVEdit-H3](https://huggingface.co/lovartai/MTVEdit-H3) | MiniMax H3 Community License | Not licensed in the EU, UK, South Korea or the USA (running it and using outputs included). Separate authorization above USD 20M yearly revenue. Acceptable Use Policy applies. Do not use outputs to improve other AI models. |
| [Drama-3-Japanese-v2](https://huggingface.co/Aratako/Drama-3-Japanese-v2) | Fish Audio Community License v1.0 | Commercial use only under USD 500K yearly revenue. No hosted speech synthesis or cloning service. Show "Built with Fish Audio". Cloning a voice needs that person's consent. Do not use outputs to create, train, distill or improve speech or other generative AI models. The converted file is a modified copy: keep the LICENSE and Notice if you pass it on. |

A converted file is a modified copy of the original weights. If you redistribute it,
follow the original license: pass on the license text and notices and state that
you modified the file. For iris-360 that is noncommercial distribution only, with the
FLUX attribution notice. For MTVEdit-H3 include the H3 agreement and its NOTICE file,
and distribute only inside the licensed territory.

This project is not affiliated with or endorsed by Sperid Labs, Black Forest Labs,
Meituan, MiniMax, Lovart, Fish Audio, Aratako or Comfy Org.
