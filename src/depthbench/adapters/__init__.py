"""Registry of the rows' models: key -> (module, class or factory, interpreter).

The interpreter is the running one unless a model's dependencies conflict with the main environment;
then it names another environment's python and depthbench.run re-executes itself there.
"""

from __future__ import annotations

import importlib
import os
import sys

DEFAULT_PYTHON = sys.executable
# MoGe-3: FlexGEMM needs Triton 3.7.1. Point DEPTH_PYTHON_TRITON371 at the python of an environment that
# has it (README, "Setup").
TRITON371_PYTHON = os.environ.get("DEPTH_PYTHON_TRITON371", sys.executable)

# key: (module, attribute, extra args, python)
REGISTRY: dict[str, tuple[str, str, tuple, str]] = {
    "dp2-s": ("dp2", "sized", ("S",), DEFAULT_PYTHON),
    "dp2-b": ("dp2", "sized", ("B",), DEFAULT_PYTHON),
    "dp2-l": ("dp2", "sized", ("L",), DEFAULT_PYTHON),
    "dp2-h": ("dp2", "sized", ("H",), DEFAULT_PYTHON),
}


def adapter_class(key: str):
    module, attribute, args, _ = REGISTRY[key]
    obj = getattr(importlib.import_module(f"{__name__}.{module}"), attribute)
    cls = obj(*args) if args else obj
    cls.key = key
    return cls


def python_for(key: str) -> str:
    return REGISTRY[key][3]

REGISTRY.update({
    "dav2-l": ("dav2", "sized", ("l",), DEFAULT_PYTHON),
    "dav2-s": ("dav2", "sized", ("s",), DEFAULT_PYTHON),
    "da3-mono-l": ("da3", "make", ("da3-mono-l",), DEFAULT_PYTHON),
    "da3-metric-l": ("da3", "make", ("da3-metric-l",), DEFAULT_PYTHON),
    "da3-l": ("da3", "make", ("da3-l",), DEFAULT_PYTHON),
    "da3-g": ("da3", "make", ("da3-g",), DEFAULT_PYTHON),
})
REGISTRY.update({
    "moge2-l": ("moge", "make", ("moge2-l",), DEFAULT_PYTHON),
    "moge3-l": ("moge", "make", ("moge3-l",), TRITON371_PYTHON),
    "moge3-g": ("moge", "make", ("moge3-g",), TRITON371_PYTHON),
})
REGISTRY.update({
    "depthpro": ("apple_unidepth", "DepthProAdapter", (), DEFAULT_PYTHON),
    "unidepth-v2-l": ("apple_unidepth", "UniDepthAdapter", (), DEFAULT_PYTHON),
    "vda-l": ("vda", "make", ("vda-l",), DEFAULT_PYTHON),
    "vda-s": ("vda", "make", ("vda-s",), DEFAULT_PYTHON),
    "vggt": ("vggt", "VGGTAdapter", (), DEFAULT_PYTHON),
    "vggt-omega": ("vggt", "VGGTOmegaAdapter", (), DEFAULT_PYTHON),
    "marigold": ("marigold", "MarigoldAdapter", (), DEFAULT_PYTHON),
})
REGISTRY.update({
    "vggt-omega-416": ("vggt", "VGGTOmega416Adapter", (), DEFAULT_PYTHON),
})
REGISTRY.update({
    "dpt-large": ("hf_simple", "make", ("dpt-large",), DEFAULT_PYTHON),
    "distill-any-depth-l": ("hf_simple", "make", ("distill-any-depth-l",), DEFAULT_PYTHON),
})
REGISTRY.update({
    "pi3x": ("pi3x", "Pi3XAdapter", (), DEFAULT_PYTHON),
})
REGISTRY.update({
    "ppd": ("ppd", "PPDAdapter", (), DEFAULT_PYTHON),
})
REGISTRY.update({
    "lotus": ("lotus", "LotusAdapter", (), DEFAULT_PYTHON),
})
