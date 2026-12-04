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
"""Namespace for common type aliases throughout COLT."""

import numpy as np
import typing_extensions as tp

T = tp.TypeVar("T")
TType = tp.TypeVar("TType", bound=np.generic, default=np.generic)
TShape = tp.TypeVar("TShape", bound=tuple, default=tuple[tp.Any, ...])

Array1D: tp.TypeAlias = np.ndarray[tuple[int], np.dtype[TType]]
Array2D: tp.TypeAlias = np.ndarray[tuple[int, int], np.dtype[TType]]

BoolArray: tp.TypeAlias = np.ndarray[TShape, np.dtype[np.bool]]
BoolArray1D: tp.TypeAlias = Array1D[np.bool]
BoolArray2D: tp.TypeAlias = Array2D[np.bool]

IntArray: tp.TypeAlias = np.ndarray[TShape, np.dtype[np.signedinteger]]
IntArray1D: tp.TypeAlias = Array1D[np.signedinteger]
IntArray2D: tp.TypeAlias = Array2D[np.signedinteger]

FloatArray: tp.TypeAlias = np.ndarray[TShape, np.dtype[np.floating]]
FloatArray1D: tp.TypeAlias = Array1D[np.floating]
FloatArray2D: tp.TypeAlias = Array2D[np.floating]

OneOrMore: tp.TypeAlias = T | tp.Sequence[T]
