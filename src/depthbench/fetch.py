"""Download model weights from the Hugging Face Hub into its cache, with retries.

    python -m depthbench.fetch must            # the keys in MUST
    python -m depthbench.fetch should          # the keys in SHOULD
    python -m depthbench.fetch KEY [KEY ...]   # single entries of WANT

Files already in the cache are skipped. The stored token is used (needed for gated repositories such
as facebook/VGGT-Omega) and never printed. Every repository is pinned to
the commit that the post's runs used.
"""

from __future__ import annotations

import sys
import time

from depthbench import common

from huggingface_hub import hf_hub_download, HfApi

# key -> list of (repo, filename, revision)
WANT: dict[str, list[tuple[str, str, str | None]]] = {
    # must
    "dav2-l": [("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth", "cbbb86a30c")],
    "da3-mono-l": [("depth-anything/DA3MONO-LARGE", f, "f465978e61") for f in ("config.json", "model.safetensors")],
    "depthpro": [("apple/DepthPro", "depth_pro.pt", "ccd1350a77")],
    "unidepth-v2-l": [("lpiccinelli/unidepth-v2-vitl14", f, "52b349b514") for f in ("config.json", "model.safetensors")],
    "moge2-l": [("Ruicheng/moge-2-vitl-normal", "model.pt", "cb0e8bbd6b")],
    "moge3-l": [("Ruicheng/moge-3-vitl", "model.pt", "184008f877")],
    "da3-metric-l": [("depth-anything/DA3METRIC-LARGE", f, "4010e39f36") for f in ("config.json", "model.safetensors")],
    "dp2-l": [("apple/DepthPro2-L", f, "849dc54612") for f in ("config.json", "model.safetensors")]
    + [("apple/DepthPro2-focal", f, "622659d44a") for f in ("config.json", "model.safetensors")],
    "marigold": [
        ("prs-eth/marigold-depth-v1-1", f, "9571e7123e")
        for f in (
            "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
            "text_encoder/model.safetensors", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json", "tokenizer/merges.txt", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        )
    ],
    "vda-l": [("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth", "7aafbcb5c6")],
    "da3-l": [("depth-anything/DA3-LARGE-1.1", f, "0e109ae307") for f in ("config.json", "model.safetensors")],
    "vggt": [("facebook/VGGT-1B", f, "860abec793") for f in ("config.json", "model.safetensors")],
    "vggt-omega": [("facebook/VGGT-Omega", f, "1041e80fc0") for f in ("vggt_omega_1b_512.pt", "vggt_omega_1b_416_reproduce.pt")],
}
MUST = list(WANT)
WANT.update({
    "dp2-s": [("apple/DepthPro2-S", f, "903a1c1ade") for f in ("config.json", "model.safetensors")],
    "dp2-b": [("apple/DepthPro2-B", f, "85e67fdfb7") for f in ("config.json", "model.safetensors")],
    "dp2-h": [("apple/DepthPro2-H", f, "68426c789f") for f in ("config.json", "model.safetensors")],
    "da3-g": [("depth-anything/DA3-GIANT-1.1", f, "72ee9f89ce") for f in ("config.json", "model.safetensors")],
    "pi3x": [("yyfz233/Pi3X", f, "bb1deea4d7") for f in ("config.json", "model.safetensors")],
    "dav2-s": [("depth-anything/Depth-Anything-V2-Small", "depth_anything_v2_vits.pth", "03876f8651")],
    "dpt-large": [("Intel/dpt-large", f, "bc15f29aa3a80d532f2ed650b5e16ac48d8958f9") for f in ("config.json", "preprocessor_config.json", "model.safetensors")],
    "distill-any-depth-l": [("xingyang1/Distill-Any-Depth-Large-hf", f, "22c685bb9cd0d99520f2438644d2a9ad2cea41dc") for f in ("config.json", "preprocessor_config.json", "model.safetensors")],
    "ppd": [("gangweix/Pixel-Perfect-Depth", "ppd.pth", "be33763bc1")],
})
SHOULD = ["dp2-s", "dp2-b", "dav2-s", "dpt-large", "distill-any-depth-l", "ppd", "pi3x", "da3-g", "dp2-h"]


def fetch(key: str) -> None:
    api = HfApi(token=common.hf_token())
    for repo, filename, revision in WANT[key]:
        for attempt in range(1, 40):
            try:
                t = time.time()
                path = hf_hub_download(repo, filename, revision=revision, token=common.hf_token())
                print(f"{common.stamp()} {key}: {repo}/{filename} -> {path} ({time.time() - t:.0f} s)", flush=True)
                break
            except Exception as error:  # network drops: wait and retry
                print(f"{common.stamp()} {key}: {repo}/{filename} attempt {attempt} failed: {type(error).__name__}: "
                      f"{str(error)[:200]}", flush=True)
                if "404" in str(error) or "EntryNotFound" in type(error).__name__:
                    break
                if type(error).__name__ == "GatedRepoError" or any(code in str(error) for code in ("401 Client", "403 Client")):
                    print(f"{repo} is gated: accept its license on the Hub, log in with `hf auth login`, run again; "
                          "skipped", flush=True)
                    break
                time.sleep(min(300, 10 * attempt))
        else:
            raise SystemExit(f"giving up on {repo}/{filename}")
    if revision is None:
        print(key, "head commit", api.model_info(repo).sha, flush=True)


if __name__ == "__main__":
    keys = []
    for arg in sys.argv[1:] or ["must"]:
        keys += MUST if arg == "must" else SHOULD if arg == "should" else [arg]
    for key in keys:
        fetch(key)
    print(common.stamp(), "done", " ".join(keys), flush=True)
