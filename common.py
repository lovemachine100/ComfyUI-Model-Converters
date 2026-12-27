"""Shared helpers: where files go, downloading the original weights, and safe writing."""
import os
import shutil

import folder_paths

SOURCES_DIRNAME = "convert_sources"


def model_dir(kind: str) -> str:
    """ComfyUI/models/<kind> (the standard folder, not an extra_model_paths entry)."""
    d = os.path.join(folder_paths.models_dir, kind)
    os.makedirs(d, exist_ok=True)
    return d


def source_dir(name: str) -> str:
    """ComfyUI/models/convert_sources/<name>: where the original (unconverted) files are kept."""
    d = os.path.join(folder_paths.models_dir, SOURCES_DIRNAME, name)
    os.makedirs(d, exist_ok=True)
    return d


def missing(local_dir: str, files) -> list:
    return [f for f in files if not os.path.isfile(os.path.join(local_dir, f))]


def ensure_source(repo_id: str, files, local_dir: str, download: bool, revision=None) -> None:
    """Make sure `files` (paths inside the repo) exist under local_dir. Downloads only what is missing."""
    need = missing(local_dir, files)
    if not need:
        return
    if not download:
        raise RuntimeError(
            f"[Model Converters] {len(need)} source file(s) are missing in {local_dir}: {need[:3]}... "
            f"Turn on 'download' or place the files from https://huggingface.co/{repo_id} there."
        )
    from huggingface_hub import hf_hub_download

    for f in need:
        print(f"[Model Converters] downloading {repo_id}/{f}")
        hf_hub_download(repo_id=repo_id, filename=f, revision=revision, local_dir=local_dir)
    still = missing(local_dir, files)
    if still:
        raise RuntimeError(f"[Model Converters] download finished but files are still missing: {still}")


def check_free_space(path: str, need_bytes: int) -> None:
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if free < need_bytes:
        raise RuntimeError(
            f"[Model Converters] not enough free space for {os.path.basename(path)}: "
            f"need {need_bytes / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB"
        )


def _is_link(d: str) -> bool:
    """True for a symlink or a Windows junction."""
    parent = os.path.realpath(os.path.dirname(d))
    return os.path.normcase(os.path.realpath(d)) != os.path.normcase(os.path.join(parent, os.path.basename(d)))


def cleanup_source(local_dir: str, files) -> None:
    """Delete the original files of one conversion (`files`, relative to local_dir) and any folder left empty.

    Only touches paths under models/convert_sources. Other files in the same folder are kept, so a folder
    shared by several conversions, or files you placed yourself, are not removed. Folders that are symlinks
    or junctions are never removed. The Hugging Face download cache (`.cache`) goes once nothing else is left.
    """
    root = os.path.abspath(os.path.join(folder_paths.models_dir, SOURCES_DIRNAME))
    base = os.path.abspath(local_dir)
    if os.path.commonpath([root, base]) != root or base == root:
        return
    for f in files:
        target = os.path.abspath(os.path.join(base, f))
        if os.path.commonpath([base, target]) != base or not os.path.isfile(target):
            continue
        os.remove(target)
        d = os.path.dirname(target)
        while d != base and os.path.commonpath([base, d]) == base:
            if _is_link(d):
                break
            try:
                os.rmdir(d)  # only succeeds when empty
            except OSError:
                break
            d = os.path.dirname(d)
    if _is_link(base) or not os.path.isdir(base):
        return
    cache = os.path.join(base, ".cache")
    if os.listdir(base) == [".cache"] and os.path.isdir(cache) and not _is_link(cache):
        shutil.rmtree(cache, ignore_errors=True)
    try:
        os.rmdir(base)
    except OSError:
        pass
