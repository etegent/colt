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
from colt.association import associate_euclidian_meters
from colt.combiners import max_probs
from colt.config import DataConfig, FilterConfig
from colt.embedding import get_clip_embedder, pil_chip_dataloader
from colt.filters import BaselineSimilarityFilter, GroupedFAFilter

data_config = DataConfig(
    association_threshold=10,
    association_criteria=associate_euclidian_meters,
    default_gsd=(1.0, 1.0),
    association_direction="min",
)

filters = [
    BaselineSimilarityFilter(
        model=get_clip_embedder(),
        get_dataloader=pil_chip_dataloader,
        # Dataloader settings.
        batch_size=256,
        num_workers=8,
        pad_amount=10,
        square_chip=False,
    ),
    GroupedFAFilter(None, 0.9),
]


filter_config = FilterConfig(filters, max_probs)
