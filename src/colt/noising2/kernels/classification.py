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
"""Noisers for classification.

Assumes category/ontology for annotations is
determined by category_id. This only noises the category_id field for annotations.
"""

import copy
import logging
import random

import typing_extensions as tp

from ._base import NoiseKernel

logger = logging.getLogger(__name__)


class RollupNoiser(NoiseKernel):
    """Rollup categories to supercategoires."""

    @tp.override
    def _do_noise(self, ds, anns, rng: random.Random | None):
        """Rollup categories into their corresponding supercategories."""
        # Get category to supercategory mapping and get rid of loop ontologies
        supercategories_map = {}
        for c in ds.truth.categories:
            if c.supercategory == c.name or c.supercategory is None:
                supercategories_map[c.id] = None
            else:
                supercategories_map[c.id] = ds.truth.get_category(c.supercategory).id

        # Apply noise
        anns_to_drop = []
        anns_to_add = []
        for ann in anns:
            supercategory_id = supercategories_map.get(ann.category_id)
            if supercategory_id is None:
                continue
            new_ann = copy.deepcopy(ann)
            new_ann.category_id = supercategory_id
            anns_to_drop.append(ann.id)
            anns_to_add.append(new_ann)

        return anns_to_drop, anns_to_add

    @tp.override
    def get_noise_type(self):
        return "rollup categories to supercategory"

    @tp.override
    def get_intensity(self):
        return 1


class OntologicalNoiser(NoiseKernel):
    """Switch categories within same ontology."""

    def __init__(self, flat_ontology: bool = False):
        """Initializes the noiser with the given categories.

        Args:
            flat_ontology: If true, this flattens the ontology by assigning all categories the same supercategory.
            frequency:  Determines percentage of annotations noise will be applied to. Value in range [0, 1],
                        where 0 is none and 1 is all.
            seed: Randomization factor.

        """
        super().__init__()
        self.flat_ontology = flat_ontology

    @tp.override
    def _do_noise(self, ds, anns, rng):
        """Changes category to a different category within the same ontology."""
        if rng is None:
            rng = random.Random()

        # Get category to supercategory mapping and get rid of loop ontologies
        supercategories_map = {
            c.id: (None if c.supercategory == c.name else c.supercategory) for c in ds.truth.categories
        }

        # Lookup tables to get supercategory from category and vice versa. Loops have supercategory of None
        categories_map = {}
        if self.flat_ontology:
            category_ids = set(supercategories_map.keys())
            categories_map = {s: category_ids for s in supercategories_map.values()}
        else:
            for c, s in supercategories_map.items():
                categories_map.setdefault(s, set()).add(c)

        swap_candidates = {c: list(categories_map.get(s) - {c}) for c, s in supercategories_map.items()}

        # Apply noise
        anns_to_drop = []
        anns_to_add = []
        for ann in anns:
            choices = swap_candidates.get(ann.category_id)
            if choices:
                new_ann = copy.deepcopy(ann)
                new_ann.category_id = rng.choice(choices)
                anns_to_drop.append(ann.id)
                anns_to_add.append(new_ann)

        return anns_to_drop, anns_to_add

    @tp.override
    def get_noise_type(self):
        return "switch categories within ontology"

    @tp.override
    def get_intensity(self):
        return 1
