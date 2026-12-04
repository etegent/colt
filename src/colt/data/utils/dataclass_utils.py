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
"""Utilities/mixins for working with dataclasses."""

from __future__ import annotations

import copy
import functools
import sys
import types
import warnings
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum, auto
from json import JSONEncoder

import typing_extensions as tp

from .misc import FileOrPath

try:
    import simdjson as json
except ImportError:
    import json

__all__ = [
    "DataclassIOMixin",
    "HydrationSetting",
    "IsDataclass",
    "convert_to_list_of_dataclasses",
    "create_dataclass_from_dict",
    "hydrate_dataclass",
]

_EXTRA_FIELD_KEY = "_METADATA"
TDataclass = tp.TypeVar("TDataclass", bound="IsDataclass")
HydrationSpec: tp.TypeAlias = tp.Union[
    "HydrationSetting", tp.Literal["exclude", "exclude_warn", "capture", "capture_warn", "strict"]
]


class IsDataclass(tp.Protocol):
    """Protocol class for dataclasses."""

    __dataclass_fields__: tp.ClassVar[dict]


class HydrationSetting(Enum):
    """Settings for how handle extra data when hydrating dataclasses."""

    @classmethod
    def from_string_or_enum(cls, spec: HydrationSpec):
        """Create a HydrationSetting object from a string or instance."""
        if isinstance(spec, HydrationSetting):
            return spec
        return cls[spec.upper()]

    EXCLUDE = auto()
    """Exclude extraneous fields silently"""

    EXCLUDE_WARN = auto()
    """Exclude extraneous fields, but issue a warning for each one"""

    CAPTURE = auto()
    """Capture the extraneous fields into an extra `metadata` field silently"""

    CAPTURE_WARN = auto()
    """Capture the extraneous fields into an extra `metadata` field, but issue a warning for each one"""

    STRICT = auto()
    """Raise an exception when encountering an extraneous field"""


class NumpyEncoder(JSONEncoder):
    """Custom JSON Encoder that supports Numpy and Tensor objects."""

    def default(self, o: tp.Any) -> tp.Any:
        try:
            return o.tolist()
        except AttributeError:
            pass

        try:
            return o.item()
        except AttributeError:
            return super().default(o)


class DataclassIOMixin(IsDataclass):
    """A Mixin containing functions to create and export dataclasses to various structures/files.

    The mixin also adds some functions/properties to handle extra fields contained in said structures.

    The mixin behavior can be customized somewhat by overriding a few protocol methods:
        - self.__pre_to_dict__: To hook in before conversion to a dictionary.
        - self.__post_to_dict__: To modify the dictionary yielded by `to_dict` before returning.
        - self.__post_from_dict__: To run side effects after `from_dict`.
        - cls.__default_key_remapping__: To specify 'default' key remappings for `from_dict()`.
    """

    @property
    def has_extra_fields(self):
        """True if the current dataclass has extra field data stored in it."""
        return hasattr(self, _EXTRA_FIELD_KEY)

    def get_extra_fields(self):
        """Get extra data stored in this dataclass; If there is none, an empty dictionary is returned."""
        return getattr(self, _EXTRA_FIELD_KEY, {})

    def set_extra_field(self, key: str, val):
        """Add an extra key-value pair to this dataclass that should be persisted."""
        if self.has_extra_fields:
            self.get_extra_fields()[key] = val
            return

        setattr(self, _EXTRA_FIELD_KEY, {key: val})

    def update_extra_fields(self, mapping: Mapping):
        """Update the extra field data with multiple key-value pairs at once.

        This uses a shallow-copy.

        Args:
            mapping: Mapping of key-value data to set on this instance.
        """
        if self.has_extra_fields:
            self.get_extra_fields().update(mapping)
            return

        setattr(self, _EXTRA_FIELD_KEY, copy.copy(mapping))

    @classmethod
    def __default_key_remapping__(cls) -> dict[str, str] | None:
        """Protocol to provide a default key-remapping for the various from_* methods."""
        return None

    def __pre_to_dict__(self: tp.Self, **kwargs) -> tp.Self:
        """Hook to modify the dataclass instance before `to_dict` is invoked.

        It shouldn't modify the dataclass instance (create a copy).
        The hook receives the arguments/kwargs passed to `to_dict`.
        """
        return self

    def __post_to_dict__(self, dikt: dict, **kwargs) -> dict:
        """Hook to modify the dataclass instance after `to_dict` is invoked but before it's returned.

        It shouldn't modify the dataclass instance. The hook receives the arguments/kwargs passed to `to_dict`.
        """
        return dikt

    def __post_from_dict__(self, dikt):
        """Hook to call side effects upon creating a dataclass instance from a dictionary.

        The hook _may_ modify the dataclass instance. It should not return anything.
        The hook receives the input dictionary as an argument.
        """
        return

    def to_dict(
        self,
        none_fields_stripped=False,
        key_remappings: Mapping[str, str] | None = None,
        include_extra_data=True,
        skip_hooks=False,
    ):
        """Output this dataclass to a nested dictionary representation.

        Inheritors of `DataclassIOMixin` _may_ provide hooks to process the produced dictionary, such as to
        keep metadata consistent.

        Args:
            none_fields_stripped: If True, the returned dictionary will not have any entries with a value
                of ``None`` or which are containers with zero length (e.g. empty strings or lists).
                This will not remove empty/NoneType entries if it corresponds to a required dataclass field, however.
            key_remappings: A Mapping of dictionary keys that should be renamed in the output object.
                This is applied *after* stripping out unpopulated Optional fields (if requested).
                Same semantics as ``from_dict``.
            include_extra_data: If True (the default), include extra field data from *this dataclass only* in the
                export.
            skip_hooks: Flags to bypass any hooks. Not recommended to turn off, but you can :)
        """
        # noinspection PyDataclass
        target = (
            self.__pre_to_dict__(
                none_fields_stripped=none_fields_stripped,
                key_remappings=key_remappings,
                include_extra_data=include_extra_data,
            )
            if not skip_hooks
            else self
        )

        dikt = _obj_to_dict(
            target,
            include_extra=include_extra_data,
            include_none=not none_fields_stripped,
        )

        if key_remappings is not None:
            DataclassIOMixin._remap_dict_keys(key_remappings, dikt)

        return (
            target.__post_to_dict__(
                dikt,
                none_fields_stripped=none_fields_stripped,
                key_remappings=key_remappings,
                include_extra_data=include_extra_data,
            )
            if not skip_hooks
            else dikt
        )

    def to_json_file(
        self,
        file_or_path: FileOrPath,
        none_fields_stripped=True,
        pretty=True,
        key_remappings: Mapping[str, str] | None = None,
        include_extra_data=True,
    ):
        """Write this dataclass to a JSON file.

        Args:
            file_or_path: The path to where the JSON file will be written to.
                If a directory, the file will be named "dataclass.json" in the provided directory.
                This path can contain environment variables and the ``~`` user shortcut.
                Alternatively, a file-like object opened for writing text can be used.
            none_fields_stripped: If True, the JSON file will not have any entries with a value
                of ``None`` or which are containers with zero length (e.g. empty strings or lists).
                This will not remove empty/NoneType entries if it corresponds to a required dataclass field, however.
            pretty: If True, print the JSON file with indenting (2 spaces per level)
            key_remappings: A list of keys to rename in the output JSON file. Same semantics as ``from_dict``. This
                is applied after ``none_fields_stripped``
            include_extra_data: If True (the default), include extra data *from this dataclass only* in the export.
                Extra data from nested dataclasses is currently not automatically exportable
        """
        clean_dict = self.to_dict(
            none_fields_stripped=none_fields_stripped,
            key_remappings=key_remappings,
            include_extra_data=include_extra_data,
        )

        with open(file_or_path, mode="w") as fp:
            json.dump(clean_dict, fp, indent=2 if pretty else None, cls=NumpyEncoder)

    def to_xml_file(
        self,
        path_or_file: FileOrPath,
        root_name="ROOT",
        none_fields_stripped=True,
        pretty=True,
        key_remappings: Mapping[str, str] | None = None,
        include_extra_data=True,
    ):
        """Writes the dataclass to an XML file. (This requires the ``xmltodict`` package).

        Args:
            path_or_file: Path to the destination XML file.
                If a directory, the file will be named "dataclass.xml".
                Can contain environment variables and the HOME (``~``) shortcut.
                Can also be an opened file-like object that is writable in text mode.
            root_name: The name for the root element required by XML.
            none_fields_stripped: If True, the JSON file will not have any entries with a value
                of ``None`` or which are containers with zero length (e.g. empty strings or lists).
                This will not remove empty/NoneType entries if it corresponds to a required dataclass field, however.
            pretty: If True, pretty print the file
            key_remappings: A mapping of key-remappings to apply before export. Same semantics as ``from_dict``
            include_extra_data: If True, include extra data *from this dataclass only* in the export.
                Extra data from nested dataclasses is currently not automatically exportable.
        """
        try:
            import xmltodict
        except ModuleNotFoundError as e:
            if sys.version_info[:3] > (3, 11):
                e.add_note("The package `xmltodict` is required for `to_xml_file`. Please update your environment.")

            raise

        clean_dict = self.to_dict(
            none_fields_stripped=none_fields_stripped,
            key_remappings=key_remappings,
            include_extra_data=include_extra_data,
        )

        # XMLs need to have a single root element
        clean_dict = {root_name: clean_dict}

        with open(path_or_file, mode="w") as fp:
            xmltodict.unparse(clean_dict, fp, pretty=pretty)

    @classmethod
    def from_dict(
        cls: type[tp.Self],
        dikt: MutableMapping[str, tp.Any],
        key_remappings: Mapping[str, str] | None = None,
        default_extra_key_strategy: HydrationSpec = "capture",
    ) -> tp.Self:
        """Create an instance of this class from a nested dictionary or JSON object.

        Args:
            dikt: A dictionary representation of this object
            key_remappings: A dictionary of keys to remap in the data before creating a dataclass. Keys
                are represented with '.' characters separating different levels of the object.

                For instance::

                    {
                        'images.acquisitionData': 'acquisition_data',
                        'images.acquisitionData.acquisitionTimeEarliest': 'acquisition_time_earliest',
                        'annotations.score': 'confidence'
                    }

                will first convert any `acquisitionTimeEarliest` keys in the images.acquisitionData object(s)
                to the new value, followed by higher level keys. All keys should be specified in the way they are
                expected to appear in the document. It is currently not possible to remap a key to a higher-
                or lower- level in the hierarchy.

                Concrete implementations of the mixin _may_ provide their own defaults which are used if the
                user does not provide their own key remapping.
            default_extra_key_strategy:
                The default strategy for dealing with extra fields in the file which do not map to fields of
                the dataclass. By default, the extra settings are captured in the object and warnings are issued.
                Any extra fields can be retrieved by calling ``get_extra_fields()``. Additionally, if there
                were extra fields added, ``has_extra_fields`` will be True.

        Returns:
            A hydrated instance
        """
        if not isinstance(dikt, Mapping):
            msg = (
                f"Received data which is not a dictionary-like format. It's type was {type(dikt)}."
                " If trying to load a COCO instances prediction file, it's suggested to use different tooling."
            )
            raise TypeError(msg)

        key_remappings = key_remappings or cls.__default_key_remapping__()
        if key_remappings:
            cls._remap_dict_keys(key_remappings, dikt)

        inst = create_dataclass_from_dict(cls, dikt, extra_field_strategy=default_extra_key_strategy)
        inst.__post_from_dict__(dikt)
        return inst

    @classmethod
    def from_json_string(
        cls: type[tp.Self],
        json_as_str: str | bytes,
        key_remappings: Mapping[str, str] | None = None,
        default_extra_key_strategy: HydrationSpec = "capture",
    ) -> tp.Self:
        """Create an instance of this dataclass from a JSON object encoded as a string.

        Args:
            json_as_str: A string-like object containing a JSON object
            key_remappings: A dictionary of keys to remap in the data before creating a dataclass. Keys
                are represented with '.' characters separating different levels of the object.

                For instance::

                    {
                        'images.acquisitionData': 'acquisition_data',
                        'images.acquisitionData.acquisitionTimeEarliest': 'acquisition_time_earliest',
                        'annotations.score': 'confidence'
                    }

                will first convert any `acquisitionTimeEarliest` keys in the images.acquisitionData object(s)
                to the new value, followed by higher level keys. All keys should be specified in the way they are
                expected to appear in the document. It is currently not possible to remap a key to a higher-
                or lower- level in the hierarchy.

                Concrete implementations of the mixin _may_ provide their own defaults which are used if the
                user does not provide their own key remapping.
            default_extra_key_strategy:
                The strategy for handling extra keys in the JSON which are not dataclass fields.

        Returns:
            A hydrated instance of this dataclass
        """
        dikt = json.loads(json_as_str)
        return cls.from_dict(dikt, key_remappings, default_extra_key_strategy)

    @classmethod
    def from_json_file(
        cls: type[tp.Self],
        json_path_or_file: FileOrPath,
        key_remappings: Mapping[str, str] | None = None,
        default_extra_key_strategy: HydrationSpec = "capture",
    ) -> tp.Self:
        """Create an instance of this dataclass from a json file.

        Args:
            json_path_or_file: A Pathlike object pointing to a JSON file representation of this dataclass.
                Can contain environment variables and the HOME (``~``) shortcut.
                Altenatively, an opened file for reading. It can be either in text or binary mode. Binary
                mode should be preferred.
            key_remappings: A dictionary of keys to remap in the data before creating a dataclass. Keys
                are represented with '.' characters separating different levels of the object.

                For instance::

                    {
                        'images.acquisitionData': 'acquisition_data',
                        'images.acquisitionData.acquisitionTimeEarliest': 'acquisition_time_earliest',
                        'annotations.score': 'confidence'
                    }

                will first convert any `acquisitionTimeEarliest` keys in the images.acquisitionData object(s)
                to the new value, followed by higher level keys. All keys should be specified in the way they are
                expected to appear in the document. It is currently not possible to remap a key to a higher-
                or lower- level in the hierarchy.

                Concrete implementations of the mixin _may_ provide their own defaults which are used if the
                user does not provide their own key remapping.
            default_extra_key_strategy:
                The strategy for handling extra keys in the JSON which are *not* fields of the dataclass.

        Returns:
            A hydrated instance of this dataclass
        """
        with open(json_path_or_file) as fp:
            # Allow the path to be opened in text mode, but default to binary mode.
            return cls.from_dict(json.load(fp), key_remappings, default_extra_key_strategy)

    @classmethod
    def from_xml_file(
        cls: type[tp.Self],
        xml_path_or_file: FileOrPath,
        unwrap=True,
        key_remappings: Mapping[str, str] | None = None,
        default_extra_key_strategy: HydrationSpec = "capture",
    ) -> tp.Self:
        """Create a dataclass from an XML file. (This requires the ``xmltodict`` package).

        Args:
            xml_path_or_file: Path to an XML file. Can contain environment variables and the home (``~``) shortcut.
                Alternatively, a file opened in text reading mode.
            unwrap: If True, remove the root element of the XML file before further parsing
            key_remappings:
                Key-remappings to apply to the object before creating the Dataclass. This is done after unwrapping.
                Same semantics as ``from_dict``
            default_extra_key_strategy:
                The default strategy for dealing with extra fields in the file which do not map to fields of
                the dataclass. By default, the extra settings are captured in the object and warnings are issued.
                Any extra fields can be retrieved by calling ``get_extra_fields()``. Additionally, if there
                were extra fields added, ``has_extra_fields`` will be True.

        Returns:
            A hydrated instance of the dataclass
        """
        try:
            import xmltodict
        except ImportError as e:
            msg = "The package `xmltodict` is required for `from_xml_file`."
            raise RuntimeError(msg) from e

        with open(xml_path_or_file) as fp:
            dikt = xmltodict.parse(fp.read())

        if unwrap and len(dikt) == 1:
            _, val = dikt.popitem()
            dikt = val

        return cls.from_dict(dikt, key_remappings, default_extra_key_strategy=default_extra_key_strategy)

    @staticmethod
    def _apply_remap(old_key_list: list[str], new_key: str, d: MutableMapping[str, tp.Any]) -> bool:
        """Apply a key-remapping. Returns a flag indicating if anything was renamed."""
        if not old_key_list or old_key_list[0] not in d:
            return False
            # If the key is empty or the top-level-key is not in this element we are done
        if len(old_key_list) == 1:
            d[new_key] = d.pop(old_key_list[0])
            return True

        # Otherwise, we have to do a traverse a layer.
        #  The next_layer is either a dictionary, which is easy, or it's a collection of dictionaries.
        #  The first cas is simple, the latter is a bit trickier.
        next_layer: list[dict] | dict = d[old_key_list[0]]

        if isinstance(next_layer, dict):
            return DataclassIOMixin._apply_remap(old_key_list[1:], new_key, next_layer)

        # Harder case, this is a list/tuple of Dicts
        #  The list might have hundreds or thousands of elements, all with the same schema.
        #  To avoid needlessly checking all of them, only recurse into all list elements if
        #  the first element has a subkey which gets replaced

        replaced = DataclassIOMixin._apply_remap(old_key_list[1:], new_key, next_layer[0])
        if replaced:
            for sub_dict in next_layer[1:]:
                DataclassIOMixin._apply_remap(old_key_list[1:], new_key, sub_dict)
        return replaced

    @staticmethod
    def _remap_dict_keys(remappings: Mapping[str, str], dikt: MutableMapping[str, tp.Any]):
        """Apply a series of key re-mappings to a dictionary.

        Each key is a dot-separated string of referring to a traversal of the nested dictionary, and each value
        is the new desired name for the leaf key. For example, the mapping "a.b.c": "d" will do
        `dikt[a][b][d] = dikt[a][b].pop(c)` if `dikt[a][b][c]` exists.

        If a value in `dikt` is a list of dictionaries, every child dictionary will get re-mapped, as well.
        """
        # Sort the remappings from most nested to highest-level.
        sorted_remaps = sorted(
            ((k.split("."), v) for k, v in remappings.items()),
            key=lambda tup: len(tup[0]),
            reverse=True,
        )

        for key_list, replacement_key_name in sorted_remaps:
            DataclassIOMixin._apply_remap(key_list, replacement_key_name, dikt)


## Functions for Dataclass -> dict
def _obj_to_dict(obj, include_extra=True, include_none=True):
    if is_dataclass(obj):
        return _dataclass_to_dict(obj, include_extra=include_extra, include_none=include_none)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        # obj is a NamedTuple
        return type(obj)(*[_obj_to_dict(v, include_extra, include_none) for v in obj])
    if isinstance(obj, list | tuple):
        return type(obj)(_obj_to_dict(v, include_extra, include_none) for v in obj)
    if isinstance(obj, dict):
        return type(obj)(
            (
                k,
                _obj_to_dict(v, include_extra, include_none),
            )
            for k, v in obj.items()
        )
    return copy.deepcopy(obj)


def _dataclass_to_dict(dataklass, include_extra=True, include_none=True):
    res = {}
    dataklass_type = type(dataklass)
    required_fields = _get_required_fields(dataklass_type)
    optional_fields = _get_optional_fields(dataklass_type)

    if include_none:
        required_fields = (*required_fields, *optional_fields)
        optional_fields = ()

    for fname in required_fields:
        res[fname] = _obj_to_dict(
            getattr(dataklass, fname),
            include_extra=include_extra,
            include_none=include_none,
        )
    for fname in optional_fields:
        raw_v = getattr(dataklass, fname)
        if _empty_object_or_none(raw_v):
            continue
        res[fname] = _obj_to_dict(raw_v, include_extra=include_extra, include_none=include_none)

    if include_extra and isinstance(dataklass, DataclassIOMixin) and dataklass.has_extra_fields:
        res.update(dataklass.get_extra_fields())

    return res


def _empty_object_or_none(obj):
    try:
        return len(obj) == 0
    except (TypeError, AttributeError, NotImplementedError):
        return obj is None


def create_dataclass_from_dict(
    data_klass: type[TDataclass],
    dikt: Mapping,
    extra_field_strategy: HydrationSpec = "capture_warn",
) -> TDataclass:
    """Create a dataclass from a dictionary with extra fields shoved into metadata.

    This function is the workhorse of the whole module.

    Args:
        data_klass: A Dataclass type to create
        dikt: A dictionary object to convert
        extra_field_strategy: How to handle fields in ``dikt`` which are not fields of ``data_klass``.
            The default is to capture them into a special field and issue a warning.

    Returns:
        A Dataclass of type ``klass``
    """
    if not isinstance(dikt, Mapping) or not is_dataclass(data_klass):
        # We are only interested in dictionaries which are supposed to become dataclasses
        return dikt

    extra_field_strategy = HydrationSetting.from_string_or_enum(extra_field_strategy)
    field_names = _get_field_names(data_klass)

    # Create the dataclass.
    # We'll do a top-down strategy here, where we first create the dataclass, THEN convert their children
    #  into dataclasses if needed.
    data_klass_dict = {k: v for k, v in dikt.items() if k in field_names}
    try:
        data_class_instance = data_klass(**data_klass_dict)
    except Exception as e:
        messages = [f"Failed to instantiate `{data_klass.__name__}` from dictionary `{dikt}`."]
        missing_reqd_fields = list(frozenset(_get_required_fields(data_klass)).difference(dikt))
        if missing_reqd_fields:
            messages.append(f" The following required fields were not provided: {missing_reqd_fields}.")

        msg = "".join(messages)
        raise ValueError(msg) from e

    # Hydrate this dataclass' children using the correct default strategy to handle extra fields.
    #  If the dataclass needs a different strategy for particular children, they need
    #  to be declared in data_klass.__post_init__()
    hydrate_dataclass(data_class_instance, extra_field_strategy=extra_field_strategy)

    if extra_field_strategy == HydrationSetting.EXCLUDE:
        # Just return the "included" data silently
        return data_class_instance

    # Otherwise, we need to do something with or at least know about extra data.
    extra_data = {k: v for k, v in dikt.items() if k not in field_names}

    # If one of the keys of `extra_data` is _EXTRA_FIELD_KEY, the user is importing a dictionary
    #  which was previously exported with extra data. Instead of nesting it, include it at the top level
    #  but overwritten by any other "new" data
    if _EXTRA_FIELD_KEY in extra_data:
        old_extra_data = extra_data.pop(_EXTRA_FIELD_KEY)
        extra_data = {**old_extra_data, **extra_data}

    if not extra_data:
        # No extra data, no problem
        return data_class_instance

    # Raise an error or issue a warning as appropriate
    if extra_field_strategy == HydrationSetting.STRICT:
        cls_name = data_klass.__name__
        msg = (
            f"Provided dictionary of data contains fields that are not in the dataclass {cls_name}:\t{list(extra_data)}"
        )
        raise ValueError(msg)

    if extra_field_strategy in (
        HydrationSetting.EXCLUDE_WARN,
        HydrationSetting.CAPTURE_WARN,
    ):
        cls_name = data_klass.__name__
        msg = f"Extra field(s): {list(extra_data)} in {cls_name}"
        warnings.warn(msg, stacklevel=2)

    # Capture the extra data in `_EXTRA_FIELD_KEY` on the instance, if appropriate
    if extra_field_strategy in (
        HydrationSetting.CAPTURE,
        HydrationSetting.CAPTURE_WARN,
    ):
        setattr(data_class_instance, _EXTRA_FIELD_KEY, extra_data)

    return data_class_instance


def convert_to_list_of_dataclasses(
    klass: type[TDataclass],
    list_of_dicts: list,
    extra_field_strategy: HydrationSpec = "capture_warn",
) -> list[TDataclass]:
    """Convert a List[Dict] into a List[klass].

    For argument explanations, see ``create_dataclass_from_dict``
    """
    if not any(isinstance(d, dict) for d in list_of_dicts) or not is_dataclass(klass):
        # Short-circuit if none of the list elements are dictionaries, or if we aren't creating dataclasses
        return list_of_dicts

    extra_field_strategy = HydrationSetting.from_string_or_enum(extra_field_strategy)
    return [create_dataclass_from_dict(klass, d, extra_field_strategy) for d in list_of_dicts]


def hydrate_dataclass(
    dataclass_instance: IsDataclass,
    field_names: Iterable[str] | None = None,
    extra_field_strategy: HydrationSpec = "capture_warn",
):
    """Hydrate fields on a dataclass that are currently dictionaries or lists of dictionaries.

    Args:
        dataclass_instance:
            An instance of a dataclass
        field_names:
            If provided, the specific fields to hydrate. If not provided, all fields with dataclass types or are lists
            of a dataclass will be hydrated.
        extra_field_strategy:
            How to handle extra data that is in sub-dataclasses of the current one. See ``HydrationSetting``
            for available options. The default is to store the extra data in a special key and to issue a warning
            if such extra data exists.
    """
    extra_field_strategy = HydrationSetting.from_string_or_enum(extra_field_strategy)

    # 1. Get a mapping of field_names to their types
    # Filter out ClassVars and InitVars by cross-referencing with field_names
    #  This call also strips away any "Optional" wrappers around the types
    dataclass_type = type(dataclass_instance)
    resolved_field_types = _get_resolved_field_types(dataclass_type)
    if field_names is not None:
        resolved_field_types = {k: v for k, v in resolved_field_types.items() if k in field_names}

    # 2. Iterate our field_names and only operate on those
    for field_name, field_type in resolved_field_types.items():
        attribute = getattr(dataclass_instance, field_name)
        if isinstance(attribute, dict) and is_dataclass(field_type):
            setattr(
                dataclass_instance,
                field_name,
                create_dataclass_from_dict(field_type, attribute, extra_field_strategy),
            )
        elif isinstance(attribute, list):
            # We need to get the type the list is supposed to be
            arg_type, is_dc_type = _get_contained_arg_type_and_dataclass_status(field_type)
            if not is_dc_type:
                continue

            list_of_dcs = convert_to_list_of_dataclasses(arg_type, attribute, extra_field_strategy)
            setattr(dataclass_instance, field_name, list_of_dcs)


## Conversion Helpers


@functools.cache
def _get_field_names(dataclass_type: type[IsDataclass]):
    return tuple(field.name for field in fields(dataclass_type))


@functools.cache
def _get_required_fields(dataclass_type: type[IsDataclass]):
    return tuple(
        field.name
        for field in fields(dataclass_type)
        if (field.default is MISSING and field.default_factory is MISSING)
    )


@functools.cache
def _get_optional_fields(dataclass_type: type[IsDataclass]):
    req_fields = _get_required_fields(dataclass_type)
    return tuple(field.name for field in fields(dataclass_type) if field.name not in req_fields)


@functools.cache
def _get_resolved_field_types(dataclass_type: type[TDataclass]):
    resolved_types = tp.get_type_hints(dataclass_type)
    return {fname: _strip_optional(resolved_types[fname]) for fname in _get_field_names(dataclass_type)}


@functools.cache
def _get_contained_arg_type_and_dataclass_status(mystery_type: type):
    arg_type, *_ = (*tp.get_args(mystery_type), tp.Any)
    return arg_type, is_dataclass(arg_type)


def _strip_optional(t: type):
    """Strip off any "optional" type annotations. e.g. Optional[int] -> int."""
    # Check both types of optional parameter
    # tp.get_origin(tp.Optional[str]) = typing.Union
    # tp.get_origin(str | None) = 'types.UnionType'
    if tp.get_origin(t) in (tp.Union, types.UnionType) and (args := tp.get_args(t))[-1] is type(None):
        return args[0]
    return t
