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
"""Miscellaneous helper fnctions for the `colt.data` module."""

import io
import itertools
import operator
import os
from pathlib import Path

import typing_extensions as tp

__all__ = (
    "PathLike",
    "FileOrPath",
    "is_sequence_truthy",
    "first_invalid_path_segment",
)

TSized = tp.TypeVar("TSized", bound=tp.Sized)
PathLike = str | os.PathLike[str]
FileOrPath = PathLike | io.IOBase


def is_sequence_truthy(seq: TSized | None) -> tp.TypeGuard[TSized]:
    """Return if a sequence has non-zero length."""
    return seq is not None and len(seq) > 0


def first_invalid_path_segment(pth: PathLike) -> Path | None:
    """Get the first invalid path segment in a file-path.

    This is defined to be the first prefix of the file path which does not exist.

    Example::

        >>> pth = "/a/bad/c"
        >>> first_invalid_path_segment(pth)
        Path("/a/bad")
        >>> pth = "/a/good/c"
        >>> first_invalid_path_segment(pth) is None
        True

    Args:
        pth (PathLike): Input file path to parse.

    Returns:
        Optional[Path]: First invalid prefix of the input ``pth``. If the entirety of
            the input path is valid, then `None` is returned.
    """
    pth = Path(pth)
    if pth.exists():
        return None

    # e.g., for the path "/a/b/c/d/"...
    # pth.parts == ["/", "a", "b", "c", d"]
    # map(Path, pth.parts) == [Path("/"), Path("a"), ...]
    # accumulate(...) == [Path("/"), Path("/a"), Path("/a/b"), ...]
    return next(i for i in itertools.accumulate(map(Path, pth.parts), operator.truediv) if not i.exists())
