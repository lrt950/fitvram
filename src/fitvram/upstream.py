"""Pinned llama.cpp release used by the Windows setup script.

The inference engine, CUDA kernels, GGUF memory mapping, and the flags we
pass (`-ngl`, `--load-mode`, `--cpu-moe`, `--fit`) come from llama.cpp.
fitvram does not vendor that source. scripts/setup.ps1 downloads the
official Windows x64 CUDA zip named here. Keep the tag and asset names in
that script identical to these constants; tests check both.
"""

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_TAG = "b13007"
LLAMA_CPP_LICENSE = "MIT"

# CUDA runtime bundled inside the official Windows zip. This is not a full
# CUDA Toolkit install. The driver only has to be new enough for that runtime.
CUDA_BUILDS = {
    "12.4": f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip",
    "13.5": f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-13.5-x64.zip",
}


def release_url(cuda: str) -> str:
    try:
        asset = CUDA_BUILDS[cuda]
    except KeyError as exc:
        known = ", ".join(sorted(CUDA_BUILDS))
        raise KeyError(f"unknown CUDA build {cuda!r}; expected one of {known}") from exc
    return f"{LLAMA_CPP_REPO}/releases/download/{LLAMA_CPP_TAG}/{asset}"
