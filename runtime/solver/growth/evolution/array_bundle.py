"""Drop-in aligned array bundles with NumPy-safe metadata and commit-last JSON.

Binary layout, schema and censored-cache codecs match the original writer.
Legacy json allow_nan semantics are retained; this repair does not add a new
numerical acceptance gate. The recovered72896 package has finite metadata.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError('Not JSON serializable: ' + type(value).__name__)


def write_bundle(stem, arrays, metadata):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    binary, schema = stem.with_suffix('.bin'), stem.with_suffix('.json')
    binary_tmp, schema_tmp = stem.with_suffix('.bin.tmp'), stem.with_suffix('.json.tmp')
    if binary.exists() or schema.exists():
        raise FileExistsError(stem)
    # Validate/normalize metadata before creating a payload. Do not stringify arrays.
    safe_metadata = json.loads(json.dumps(metadata, default=json_default))
    spec = {}
    own_binary_tmp = own_schema_tmp = binary_committed = schema_committed = False
    try:
        with binary_tmp.open('xb') as stream:
            own_binary_tmp = True
            for name, value in arrays.items():
                original = np.asarray(value)
                a = np.ascontiguousarray(original)
                if a.dtype.hasobject:
                    raise TypeError('Object arrays are not a portable binary payload')
                padding = (-stream.tell()) % 64
                stream.write(b'\0' * padding)
                offset = stream.tell()
                raw = memoryview(a).cast('B') if a.size else b''
                stream.write(raw)
                spec[name] = dict(offset=offset, shape=list(original.shape), dtype=a.dtype.str,
                                  bytes=a.nbytes, sha256=hashlib.sha256(raw).hexdigest())
        record = dict(schema='FOGAS_ARRAY_BUNDLE_V1', payload=binary.name,
                      metadata=safe_metadata, arrays=spec)
        encoded = json.dumps(record, indent=2, default=json_default)
        with schema_tmp.open('x') as stream:
            own_schema_tmp = True
            stream.write(encoded)
        binary_tmp.replace(binary)
        binary_committed = True
        schema_tmp.replace(schema)
        schema_committed = True
        return record
    except BaseException:
        if own_binary_tmp:
            binary_tmp.unlink(missing_ok=True)
        if own_schema_tmp:
            schema_tmp.unlink(missing_ok=True)
        if binary_committed and not schema_committed:
            binary.unlink(missing_ok=True)
        raise


def read_bundle(stem):
    stem = Path(stem)
    record = json.loads(stem.with_suffix('.json').read_text())
    path = stem.parent / record['payload']
    if record['schema'] != 'FOGAS_ARRAY_BUNDLE_V1':
        raise ValueError('Unknown bundle schema')
    if path.parent.resolve() != stem.parent.resolve():
        raise ValueError('Payload outside bundle directory')
    size = path.stat().st_size
    arrays = {}
    for name, s in record['arrays'].items():
        if (np.dtype(s['dtype']).hasobject or any(x < 0 for x in s['shape'])
                or int(np.prod(s['shape'], dtype=np.int64)) * np.dtype(s['dtype']).itemsize != s['bytes']):
            raise ValueError('Invalid array descriptor ' + name)
        if s['offset'] < 0 or s['offset'] + s['bytes'] > size:
            raise ValueError('Truncated array ' + name)
        arrays[name] = (np.memmap(path, dtype=s['dtype'], mode='r', offset=s['offset'], shape=tuple(s['shape']))
                        if s['bytes'] else np.empty(s['shape'], np.dtype(s['dtype'])))
    return record, arrays


def bitwise_equal(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                               np.ascontiguousarray(b).view(np.uint8)))


def encode_censored(values, cap):
    a = np.asarray(values)
    flat = a.ravel()
    ids = np.flatnonzero(np.abs(flat) != cap).astype(np.uint32)
    negative = np.packbits(flat == -cap, bitorder='little')
    return dict(distance_indices=ids, distance_values=flat[ids].copy(), negative_capped_bits=negative), dict(
        shape=list(a.shape), dtype=a.dtype.str, cap=float(cap),
        semantics='Exact entries plus signed censored endpoints; not a globally exact SDF')


def decode_censored(arrays, spec):
    values = np.full(spec['shape'], spec['cap'], np.dtype(spec['dtype']))
    flat = values.ravel()
    negative = np.unpackbits(arrays['negative_capped_bits'], bitorder='little', count=flat.size).astype(bool)
    flat[negative] = -spec['cap']
    flat[arrays['distance_indices']] = arrays['distance_values']
    return values


def derive_phi(values, radius, floor_z, h):
    phi = (values + radius).astype(np.float32)
    if floor_z is not None:
        phi = np.maximum(phi, np.asarray(floor_z - (-1 + np.arange(values.shape[2]) * h), np.float32)[None, None, :])
    return phi


def install_into(*modules):
    """Install explicitly into a new private entrypoint and its bound consumers."""
    patched = []
    for module in modules:
        namespace = module if isinstance(module, dict) else vars(module)
        if 'write_bundle' not in namespace:
            raise ValueError('Consumer has no existing write_bundle binding')
        namespace['write_bundle'] = write_bundle
        patched.append(namespace.get('__name__', '<namespace>'))
    return patched
