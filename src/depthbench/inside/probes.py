"""Per-layer linear probes of the depth models' encoders, with the probe pipeline of the vision
repository (vfm.probes.bank, vfm.probes.fit), imported and used unchanged.

    python -m depthbench.inside.probes setup                 # vfm-compat/: links to the vision repository's probe data
    python -m depthbench.inside.probes KEY [--keep]          # bank, fit, delete the bank; results in probes/results

Paths are in the lab folder. The vfm modules take their folders from VFM_LAB at import. Here VFM_LAB
points at vfm-compat/, whose probes/{ade,nyu,spair} and datasets link to the vision repository's prepared
data (common.VFM_LAB, read only) and whose probes/results and probes/bank are this repository's own:
nothing is written under the vision repository's lab folder, and its stored DINOv2/DINOv3 probe curves
are only read (as the reference). The depth encoders are registered at run time in the imported
registries (vfm.encoders.ENCODERS, vfm.layers.tap._SPEC).

Encoders (each from its depth model's own weights, as the adapter loads them):
  dav2-l         Depth Anything V2 L: model.pretrained (DINOv2 code), class token only, final norm "norm"
  moge2-l        MoGe-2 L: model.encoder.backbone (DINOv2 code), "norm"
  unidepth-v2-l  UniDepth V2 L: model.pixel_encoder (its own DINOv2 code; forward gives every layer), "norm"
  dp2-l          Depth Pro 2 L: model.encoder blocks applied to a batch of single frames (with one frame a
                 cross-frame layer is a plain layer), 5 prefix tokens, no final norm (the taps are raw)
  da3-mono-l     DA3 Mono L: model.model.backbone.pretrained (DA3's DINOv2 code), "norm"
  dinov2-l       DINOv2 ViT-L/14 without registers (facebook/dinov2-large): the checkpoint the DINOv2-based
                 depth encoders start from (depthbench.inside.drift); the vision repository's stored
                 "dinov2" curve has registers
"""

from __future__ import annotations

import os
import sys

from depthbench import common

LAB = common.LAB
COMPAT = LAB / "vfm-compat"


def _link(link, target) -> None:
    if link.is_symlink() and common.Path(link.readlink()) != target:
        link.unlink()  # made before VFM_LAB pointed at the vision repository's lab folder
    if not link.exists() and not link.is_symlink():
        link.symlink_to(target)


def setup():
    missing = [name for name in ("ade", "nyu", "spair") if not (common.VFM_LAB / "probes" / name).exists()]
    if missing:
        raise SystemExit(f"{common.VFM_LAB / 'probes'} has no {', '.join(missing)}: run `python -m vfm.probes.data ade nyu "
                         "spair` in the vision repository and set VFM_LAB to its lab folder")
    (COMPAT / "probes").mkdir(parents=True, exist_ok=True)
    for name in ("ade", "nyu", "spair"):
        _link(COMPAT / "probes" / name, common.VFM_LAB / "probes" / name)
    _link(COMPAT / "datasets", common.VFM_LAB / "datasets")
    for name in ("results", "bank"):
        target = LAB / "probes" / name
        target.mkdir(parents=True, exist_ok=True)
        _link(COMPAT / "probes" / name, target)
    print("vfm-compat ready:", sorted(p.name for p in (COMPAT / "probes").iterdir()))


def register(key):
    os.environ["VFM_LAB"] = str(COMPAT)
    from vfm import encoders
    from vfm.layers import tap as layers
    import torch

    from depthbench.adapters import adapter_class

    def build(device):
        a = adapter_class(key)()
        a.load()
        if key == "dav2-l":
            enc, patch = a.model.pretrained, 14

            def run(x):
                out = enc.forward_features(encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD))
                return encoders._grid(out["x_norm_patchtokens"], x, patch)
        elif key == "moge2-l":
            enc, patch = a.model.encoder.backbone, 14

            def run(x):
                out = enc.forward_features(encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD))
                return encoders._grid(out["x_norm_patchtokens"], x, patch)
        elif key == "unidepth-v2-l":
            # UniDepth's own DINOv2 code: forward returns every layer's patch tokens as (B, h, w, C) grids,
            # after the final norm (use_norm in its config); no register tokens
            enc, patch = a.model.pixel_encoder, 14
            assert len(enc.blocks) == 24 and enc.num_register_tokens == 0 and enc.use_norm

            def run(x):
                outputs, _ = enc(encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD))
                return outputs[-1]
        elif key == "dp2-l":
            enc, patch = a.model.encoder, 16

            def run(x):
                with torch.autocast("cuda", dtype=torch.float16):
                    xn = encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD)
                    grid = (xn.shape[-2] // patch, xn.shape[-1] // patch)
                    rope = enc.rope.get_embed(shape=grid)
                    tokens = enc.embed(xn)
                    for block in enc.blocks:
                        tokens = block(tokens, rope=rope)
                return encoders._grid(tokens[:, enc.num_prefix_tokens :], x, patch)
        elif key == "da3-mono-l":
            # DA3's own DINOv2 code (single view: no cross-view layers, no camera token); the same token
            # flow as its _get_intermediate_layers_not_chunked for one view, then its final norm
            enc, patch = a.model.model.backbone.pretrained, 14
            assert enc.alt_start == -1, enc.alt_start
            skip_tokens = 1 + (enc.register_tokens.shape[1] if enc.register_tokens is not None else 0)

            def run(x):
                xn = encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD)[:, None]
                B, S, _, H, W = xn.shape
                tokens = enc.prepare_tokens_with_masks(xn)
                pos, _ = enc._prepare_rope(B, S, H, W, xn.device)
                for i, blk in enumerate(enc.blocks):
                    use = None if (i < enc.rope_start or enc.rope is None) else pos
                    tokens = enc.process_attention(tokens, blk, "local", pos=use)
                return encoders._grid(enc.norm(tokens[:, 0, skip_tokens:]), x, patch)
        else:
            raise KeyError(key)
        return run, enc

    if key == "dinov2-l":  # the checkpoint the DINOv2-based depth encoders start from (inside.drift): no registers
        def build_plain(device):
            from transformers import AutoModel

            model = AutoModel.from_pretrained("facebook/dinov2-large").to(device).eval()
            assert model.config.num_register_tokens == 0 if hasattr(model.config, "num_register_tokens") else True

            def run(x):
                out = model(pixel_values=encoders._normalise(x, encoders.IMAGENET_MEAN, encoders.IMAGENET_STD)).last_hidden_state
                return encoders._grid(out[:, 1:], x, 14)

            return run, model

        encoders.ENCODERS[key] = encoders.Encoder(key=key, name="DINOv2 ViT-L/14", org="Meta", year=2023, family="ssl",
                                                  supervision="self-supervised", patch=14, source="facebook/dinov2-large",
                                                  licence="Apache-2.0", build=build_plain, amp=True)
        layers._SPEC[key] = ("encoder.layer", 1, "layernorm")
        return layers
    encoders.ENCODERS[key] = encoders.Encoder(key=key, name=key, org="", year=2026, family="depth", supervision="depth",
                                              patch={"dp2-l": 16}.get(key, 14), source="depthbench adapter", licence="",
                                              build=build, amp=True)
    skip = {"dp2-l": 5}.get(key, 1)  # da3-mono-l: checked against its register tokens in build (none in DA3 Mono)
    layers._SPEC[key] = ("blocks", skip, None if key == "dp2-l" else "norm")
    return layers


def run(key, keep=False):
    register(key)
    from vfm.probes import bank as probe_bank
    from vfm.probes import fit as probe_fit
    if (LAB / "probes" / "results" / f"{key}.json").exists():
        print(key, "already probed")
        return
    try:
        if not (LAB / "probes" / "bank" / key / "spair.json").exists():
            probe_bank.run(key, ["ade", "noise", "nyu", "spair"])
        probe_fit.run(key, False)
    finally:
        if not keep:
            for path in (LAB / "probes" / "bank" / key).glob("*.npy"):
                path.unlink()


def check(key):
    """The vfm layers check: the last tap through the final norm equals the encoder's output."""
    layers = register(key)
    layers.check([key])


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    elif sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        run(sys.argv[1], "--keep" in sys.argv)
