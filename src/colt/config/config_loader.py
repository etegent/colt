# MIT License
#
# Copyright (c) 2026 ETEGENT TECHNOLOGIES, LTD.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject
# to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import importlib
import runpy
from urllib.parse import urlparse

import typing_extensions as tp

if tp.TYPE_CHECKING:
    from rich.console import Console


def _handle_uri(path_or_url: str) -> dict[str, tp.Any]:
    """Parse input paths or URIs into a module dictionary."""
    parsed = urlparse(path_or_url)

    if parsed.scheme == "colt":
        p = str(parsed.path)
        p = p.removesuffix(".py").replace("/", ".")
        m = importlib.import_module(p, "colt.config")
        return vars(m)

    if parsed.scheme:
        # The _only_ scheme we should see is `colt:`. If we get anything else, it's an error.
        msg = f"Unsupported input path. Must be a filesystem path or `colt:<path>` URI. Got {path_or_url}."
        raise ValueError(msg)

    return runpy.run_path(parsed.path)


def load_colt_cfg(path_or_url: str | None, console: Console):
    """Load DataConfig and FilterConfig from a Python config file.

    Args:
        path_or_url: Path to a config file on disk, or a URI of the form `colt:<path>.py` to refer to an "internal"
            example config.
        console: rich.console.Console used for displaying messages.
    """
    from colt.config import DataConfig, FilterConfig

    if path_or_url is None:
        # TODO: Replace with logging call.
        console.print("No config file provided, using default DataConfig and Filter config.")
        path_or_url = "colt:default_config.py"

    config_data = _handle_uri(path_or_url)

    filter_cfg = None
    data_cfg = None

    for name, obj in config_data.items():  # This attempts to find DataConfigs inside user passed Config file
        if name.startswith("_"):
            continue

        if isinstance(obj, DataConfig):
            data_cfg = obj
        elif isinstance(obj, FilterConfig):
            filter_cfg = obj

    if filter_cfg is None and data_cfg is None:
        msg = f"Config file <{path_or_url}> did not contain a DataConfig or FilterConfig."
        raise ValueError(msg)

    if data_cfg is None:  # missing only data config
        msg = f"Config file <{path_or_url}> did not contain a DataConfig."
        raise ValueError(msg)

    if filter_cfg is None:  # missing only filter config
        msg = f"Config file <{path_or_url}> did not contain a FilterConfig."
        raise ValueError(msg)

    return data_cfg, filter_cfg
