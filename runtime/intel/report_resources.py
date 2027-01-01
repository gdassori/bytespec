"""Report static Intel kernel allocation metadata, not measured occupancy or traffic."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


SECTION = re.compile(r'^\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s')
KERNEL = re.compile(r'^  - name:\s+([A-Za-z0-9_]+)\s*$', re.M)


def readelf(path, option):
    return subprocess.check_output(['readelf', '-W', option, str(path)], text=True)


def sections(path):
    # SHT_NOBITS has no file payload; its offset can alias real section bytes.
    return {int(m[1]): (m[2], *(int(v, 16) for v in m.groups()[3:]))
            for line in readelf(path, '-S').splitlines()
            if (m := SECTION.match(line)) and m[3] != 'NOBITS'}


def bounded_slice(data, offset, size):
    if size <= 0 or offset < 0 or offset + size > len(data):
        raise ValueError('ELF section exceeds file bounds')
    return data[offset:offset+size]


def native_module(path):
    data = Path(path).read_bytes()
    table = sections(path)
    if any(v[0] == '.ze_info' for v in table.values()):
        return data
    symbols = {name: set() for name in ('_binary_target_bin_start', '_binary_target_bin_end')}
    for line in readelf(path, '-s').splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[-1] in symbols and fields[6].isdigit():
            symbols[fields[-1]].add((int(fields[1], 16), int(fields[6])))
    if any(len(values) != 1 for values in symbols.values()):
        raise ValueError('Expected unique embedded target start and end symbols')
    (start, si), = symbols['_binary_target_bin_start']
    (end, ei), = symbols['_binary_target_bin_end']
    if si != ei or si not in table:
        raise ValueError('Embedded target must occupy one section')
    _, addr, offset, size = table[si]
    if not addr <= start < end <= addr + size:
        raise ValueError('Embedded target exceeds section bounds')
    return bounded_slice(data, offset + start - addr, end - start)


def parse_metadata(raw, names):
    # Match the pinned IGC ze_info layout, not arbitrary YAML documents.
    text = raw.decode('utf-8').rstrip('\0')
    if not text.endswith('\n'):
        text += '\n'
    if text.count('\nkernels:\n') != 1:
        raise ValueError('Expected one kernels metadata list')
    block = text.split('\nkernels:\n', 1)[1]
    block = re.split(r'^\S', block, maxsplit=1, flags=re.M)[0]
    matches = list(KERNEL.finditer(block))
    found = {}
    for i, match in enumerate(matches):
        name = match[1]
        if name in found:
            raise ValueError(f'Duplicate kernel metadata: {name}')
        end = matches[i+1].start() if i+1 < len(matches) else len(block)
        found[name] = block[match.end():end]
    result = {}
    for name in names:
        if name not in found:
            raise ValueError(f'Missing kernel metadata: {name}')
        body = found[name]
        env = re.findall(r'^    execution_env:\s*\n((?:^      .+\n)+)', body, re.M)
        if len(env) != 1:
            raise ValueError(f'Expected one execution_env for {name}')
        fields = {}
        for field in ('grf_count', 'simd_size', 'eu_thread_count'):
            # Count every key occurrence before validating its single-line scalar.
            values = re.findall(rf'^      {field}:([^\n]*)
                raise ValueError(f'Missing or invalid {field} for {name}')
            fields[field] = int(values[0])
        # Preserve explicitly emitted scratch/private metadata without assuming absence is zero.
        fields['memory_metadata'] = [line.strip() for line in env[0].splitlines()
                                     if re.search(r'scratch|spill|private_size', line)]
        buffers = re.findall(r'^    per_thread_memory_buffers:\s*\n((?:^      .+\n|^        .+\n)+)', body, re.M)
        if len(buffers) > 1:
            raise ValueError(f'Duplicate memory buffer metadata for {name}')
        fields['per_thread_memory_buffers'] = buffers[0].strip().splitlines() if buffers else None
        result[name] = fields
    return result


def report(path, names):
    module = native_module(path)
    with tempfile.TemporaryDirectory() as tmp:
        native = Path(tmp) / 'target.bin'
        native.write_bytes(module)
        table = sections(native)
        metadata = [v for v in table.values() if v[0] == '.ze_info']
        if len(metadata) != 1:
            raise ValueError('Expected one native .ze_info section')
        _, _, offset, size = metadata[0]
        result = parse_metadata(bounded_slice(module, offset, size), names)
        for name, row in result.items():
            code = [v for v in table.values() if v[0] == f'.text.{name}']
            if len(code) != 1 or code[0][3] <= 0:
                raise ValueError(f'Missing native code section for {name}')
            _, _, offset, size = code[0]
            code_bytes = bounded_slice(module, offset, size)
            row['code_section_bytes'] = size
            # Raw section identity, not equivalence after relocations or execution.
            row['code_section_sha256'] = hashlib.sha256(code_bytes).hexdigest()
    return {'native_sha256': hashlib.sha256(module).hexdigest(), 'kernels': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', type=Path, help='Native target.bin or its embedded host .so')
    parser.add_argument('kernels', nargs='+')
    args = parser.parse_args()
    print(json.dumps(report(args.module, args.kernels), indent=2))
, env[0], re.M)
            if (len(values) != 1 or re.fullmatch(r'[ \t]+[0-9]+[ \t]*', values[0]) is None
                    or int(values[0]) <= 0):
                raise ValueError(f'Missing or invalid {field} for {name}')
            fields[field] = int(values[0])
        # Preserve explicitly emitted scratch/private metadata without assuming absence is zero.
        fields['memory_metadata'] = [line.strip() for line in env[0].splitlines()
                                     if re.search(r'scratch|spill|private_size', line)]
        buffers = re.findall(r'^    per_thread_memory_buffers:\s*\n((?:^      .+\n|^        .+\n)+)', body, re.M)
        if len(buffers) > 1:
            raise ValueError(f'Duplicate memory buffer metadata for {name}')
        fields['per_thread_memory_buffers'] = buffers[0].strip().splitlines() if buffers else None
        result[name] = fields
    return result


def report(path, names):
    module = native_module(path)
    with tempfile.TemporaryDirectory() as tmp:
        native = Path(tmp) / 'target.bin'
        native.write_bytes(module)
        table = sections(native)
        metadata = [v for v in table.values() if v[0] == '.ze_info']
        if len(metadata) != 1:
            raise ValueError('Expected one native .ze_info section')
        _, _, offset, size = metadata[0]
        result = parse_metadata(bounded_slice(module, offset, size), names)
        for name, row in result.items():
            code = [v for v in table.values() if v[0] == f'.text.{name}']
            if len(code) != 1 or code[0][3] <= 0:
                raise ValueError(f'Missing native code section for {name}')
            _, _, offset, size = code[0]
            code_bytes = bounded_slice(module, offset, size)
            row['code_section_bytes'] = size
            # Raw section identity, not equivalence after relocations or execution.
            row['code_section_sha256'] = hashlib.sha256(code_bytes).hexdigest()
    return {'native_sha256': hashlib.sha256(module).hexdigest(), 'kernels': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', type=Path, help='Native target.bin or its embedded host .so')
    parser.add_argument('kernels', nargs='+')
    args = parser.parse_args()
    print(json.dumps(report(args.module, args.kernels), indent=2))
