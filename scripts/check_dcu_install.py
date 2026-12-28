# SPDX-License-Identifier: Apache-2.0
"""Check the installed S7 DCU pair with python -I, outside the source tree."""
from importlib import import_module, metadata, util
from pathlib import Path
import sys

from packaging.requirements import Requirement
import torch


def main():
    if not torch.version.hip:
        raise RuntimeError("DCU wheels require a HIP Torch build")
    for module, name, version in (
        ("nvalchemiops", "nvalchemi-toolkit-ops", "0.6.0+dcu"),
        ("nvalchemi", "nvalchemi-toolkit", "0.4.0+dcu"),
    ):
        package = import_module(module)
        assert Path(package.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        assert package.__version__ == metadata.version(name) == version
        reqs = [Requirement(r) for r in metadata.requires(name)]
        base = {r.name: r for r in reqs if not r.marker or r.marker.evaluate()}
        assert not {"warp-lang", "nvidia-physicsnemo"}.intersection(base)
        assert str(base["torch"].specifier) == ">=2.10"
        if module == "nvalchemi":
            assert str(base["nvalchemi-toolkit-ops"].specifier) == "==0.6.0+dcu"
        print(name, version, package.__file__)
    for module in ("warp", "physicsnemo"):
        assert util.find_spec(module) is None, f"Expected a clean environment without {module}"


if __name__ == "__main__":
    main()
