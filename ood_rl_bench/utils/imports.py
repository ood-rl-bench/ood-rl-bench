from __future__ import annotations
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Union


def load_attr_from_file(module_name: str, path: Union[str, Path], attr_name: str) -> Any:
    """Load one attribute from a Python file under an unambiguous module name."""
    path = Path(path)
    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {attr_name!r} from {path}")

    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, attr_name)
