# SPDX-License-Identifier: Apache-2.0
"""Build the isolated Hygon variant without changing upstream package defaults."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

PACKAGES = Path(__file__).resolve().parents[1] / "packages"


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Review DCU build profile after upstream change: {path}: {old}")
    path.write_text(text.replace(old, new))


def build(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        for project, module, version_line, changes in (
            ("ops", "nvalchemiops", '__version__ = "0.6.0"', (
                ('"warp-lang >= 1.16.0"', '"torch>=2.10"'),
            )),
            ("framework", "nvalchemi", 'version = "0.4.0"', (
                ('"nvalchemi-toolkit-ops>=0.6.0,<0.7.0"', '"nvalchemi-toolkit-ops==0.6.0+dcu"'),
                ('"torch>=2.8"', '"torch>=2.10"'),
                ('    "nvidia-physicsnemo>=2.2.0",', ''),
            )),
        ):
            src = PACKAGES / project
            stage = Path(temp) / project
            shutil.copytree(src / module, stage / module,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"))
            for name in ("LICENSE", "README.md", "pyproject.toml"):
                shutil.copy2(src / name, stage / name)
            for old, new in changes:
                replace_once(stage / "pyproject.toml", old, new)
            replace_once(stage / module / "__init__.py", version_line,
                         version_line[:-1] + '+dcu"')
            subprocess.run(
                [sys.executable, "-m", "build", "--wheel", "--no-isolation",
                 "--outdir", str(output), str(stage)], check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
