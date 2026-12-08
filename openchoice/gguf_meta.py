"""Minimal dependency-free GGUF metadata reader/writer (header only).

Reads the key/value table and tensor directory of a GGUF v2/v3 file, and
rewrites a file with an edited key/value table while copying tensor data
verbatim (tensor offsets are relative to the aligned data section, so they
never change).
"""

from dataclasses import dataclass
import hashlib
import struct
from pathlib import Path

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
# GGUF value types
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_SCALARS = {
    UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i",
    FLOAT32: "<f", BOOL: "<?", UINT64: "<Q", INT64: "<q", FLOAT64: "<d",
}


@dataclass
class GGUFValue:
    type: int
    value: object
    item_type: int | None = None   # arrays only


@dataclass
class GGUFHeader:
    version: int
    metadata: dict            # key -> GGUFValue, in file order
    tensors: list             # raw tensor-info bytes, one entry per tensor
    alignment: int
    data_offset: int          # absolute offset of the aligned tensor data section

    def get(self, key, default=None):
        entry = self.metadata.get(key)
        return default if entry is None else entry.value

    @property
    def architecture(self):
        return self.get("general.architecture")


class _Reader:
    def __init__(self, stream):
        self.stream = stream

    def read(self, size):
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated GGUF file")
        return data

    def scalar(self, kind):
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        size = self.scalar(UINT64)
        if size > 1 << 30:
            raise ValueError("Implausible GGUF string length")
        return self.read(size).decode("utf-8")

    def value(self, kind):
        if kind == STRING:
            return GGUFValue(kind, self.string())
        if kind == ARRAY:
            item_type, count = self.scalar(UINT32), self.scalar(UINT64)
            if count > 1 << 28:
                raise ValueError("Implausible GGUF array length")
            if item_type == STRING:
                items = [self.string() for _ in range(count)]
            elif item_type in _SCALARS:
                fmt = _SCALARS[item_type]
                width = struct.calcsize(fmt)
                raw = self.read(width * count)
                items = [struct.unpack_from(fmt, raw, i * width)[0] for i in range(count)]
            else:
                raise ValueError("Nested GGUF arrays are not supported")
            return GGUFValue(kind, items, item_type)
        if kind not in _SCALARS:
            raise ValueError(f"Unknown GGUF value type {kind}")
        return GGUFValue(kind, self.scalar(kind))


def read_header(path) -> GGUFHeader:
    with Path(path).open("rb") as stream:
        reader = _Reader(stream)
        if reader.read(4) != MAGIC:
            raise ValueError("Not a GGUF file")
        version = reader.scalar(UINT32)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        n_tensors, n_kv = reader.scalar(UINT64), reader.scalar(UINT64)
        metadata = {}
        for _ in range(n_kv):
            key = reader.string()
            if key in metadata:
                raise ValueError(f"Duplicate GGUF key {key}")
            metadata[key] = reader.value(reader.scalar(UINT32))
        tensors = []
        for _ in range(n_tensors):
            start = stream.tell()
            reader.string()
            n_dims = reader.scalar(UINT32)
            reader.read(8 * n_dims + 4 + 8)
            end = stream.tell()
            stream.seek(start)
            tensors.append(stream.read(end - start))
        alignment = metadata.get("general.alignment", GGUFValue(UINT32, DEFAULT_ALIGNMENT)).value
        if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Invalid general.alignment")
        position = stream.tell()
        data_offset = (position + alignment - 1) // alignment * alignment
    return GGUFHeader(version, metadata, tensors, alignment, data_offset)


def _encode_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_value(entry: GGUFValue):
    if entry.type == STRING:
        return _encode_string(entry.value)
    if entry.type == ARRAY:
        out = struct.pack("<IQ", entry.item_type, len(entry.value))
        if entry.item_type == STRING:
            return out + b"".join(_encode_string(item) for item in entry.value)
        return out + b"".join(struct.pack(_SCALARS[entry.item_type], item) for item in entry.value)
    return struct.pack(_SCALARS[entry.type], entry.value)


def encode_header(version, metadata, tensors, alignment) -> bytes:
    out = bytearray(MAGIC + struct.pack("<IQQ", version, len(tensors), len(metadata)))
    for key, entry in metadata.items():
        out += _encode_string(key) + struct.pack("<I", entry.type) + _encode_value(entry)
    for info in tensors:
        out += info
    out += b"\0" * (-len(out) % alignment)
    return bytes(out)


def data_sha256(path, header: GGUFHeader | None = None) -> str:
    """SHA-256 of the tensor data section only (invariant under metadata edits)."""
    header = header or read_header(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        stream.seek(header.data_offset)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rewrite(source, destination, updates: dict, *, remove=()) -> GGUFHeader:
    """Copy ``source`` to ``destination`` with metadata ``updates`` (key -> GGUFValue)."""
    header = read_header(source)
    metadata = {key: value for key, value in header.metadata.items() if key not in set(remove)}
    metadata.update(updates)
    alignment = metadata.get("general.alignment", GGUFValue(UINT32, DEFAULT_ALIGNMENT)).value
    encoded = encode_header(header.version, metadata, header.tensors, alignment)
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    with Path(source).open("rb") as reader, temporary.open("wb") as writer:
        writer.write(encoded)
        reader.seek(header.data_offset)
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            writer.write(chunk)
    temporary.replace(destination)
    return read_header(destination)
