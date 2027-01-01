import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime' / 'intel'))
from report_resources import bounded_slice, parse_metadata, report


META = b'''---
version: '1.62'
kernels:
  - name: quad
    execution_env:
      grf_count: 128
      simd_size: 16
      eu_thread_count: 8
    payload_arguments:
      - arg_type: arg_bypointer
  - name: tile4
    execution_env:
      grf_count: 128
      simd_size: 16
      eu_thread_count: 8
      private_size: 32
    per_thread_memory_buffers:
      - type: scratch
        usage: spill_fill
        size: 32
kernels_misc_info:
  - name: quad
    args_info:
      - name: a
...
'''


class ResourceMetadataTests(unittest.TestCase):
    def test_explicit_and_unreported_memory(self):
        data = parse_metadata(META, ['quad', 'tile4'])
        self.assertEqual(data['quad']['grf_count'], 128)
        self.assertEqual(data['quad']['simd_size'], 16)
        self.assertEqual(data['quad']['eu_thread_count'], 8)
        self.assertEqual(data['quad']['memory_metadata'], [])
        self.assertIsNone(data['quad']['per_thread_memory_buffers'])
        self.assertEqual(data['tile4']['memory_metadata'], ['private_size: 32'])
        self.assertIn('usage: spill_fill', '\n'.join(data['tile4']['per_thread_memory_buffers']))

    def test_missing_kernel(self):
        with self.assertRaises(ValueError):
            parse_metadata(META, ['absent'])

    def test_missing_invalid_or_duplicate_field(self):
        for replacement in (b'', b'      grf_count: 0\n', b'      grf_count: 128\n      grf_count: 64\n'):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                parse_metadata(META.replace(b'      grf_count: 128\n', replacement), ['quad'])

    def test_malformed_duplicate_fields(self):
        for field, value in ((b'grf_count', b'128'), (b'simd_size', b'16'),
                             (b'eu_thread_count', b'8')):
            good = b'      ' + field + b': ' + value + b'\n'
            for invalid in (b'-1', b'invalid', b'', b'128 extra', b'0', b'64'):
                bad = b'      ' + field + b': ' + invalid + b'\n'
                for replacement in (good + bad, bad + good):
                    with self.subTest(field=field, replacement=replacement), self.assertRaises(ValueError):
                        parse_metadata(META.replace(good, replacement), ['quad'])

    def test_multiline_numeric_field(self):
        raw = META.replace(b'      grf_count: 128\n', b'      grf_count:\n      128\n')
        with self.assertRaises(ValueError):
            parse_metadata(raw, ['quad'])

    def test_duplicate_kernel(self):
        with self.assertRaises(ValueError):
            parse_metadata(META.replace(b'  - name: tile4', b'  - name: quad'), ['quad'])

    def test_terminal_memory_metadata_without_newline(self):
        raw = META.split(b'kernels_misc_info:', 1)[0].rstrip(b'\n')
        row = parse_metadata(raw + b'\0', ['tile4'])['tile4']
        self.assertIn('size: 32', [line.strip() for line in row['per_thread_memory_buffers']])
        raw = raw.split(b'    per_thread_memory_buffers:', 1)[0].rstrip(b'\n')
        self.assertEqual(parse_metadata(raw, ['tile4'])['tile4']['memory_metadata'],
                         ['private_size: 32'])

    def test_code_section_bounds(self):
        module = META + b'1234'
        table = {1: ('.ze_info', 0, 0, len(META)),
                 2: ('.text.tile4', 0, len(META), 4)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.bin'
            path.write_bytes(module)
            with patch('report_resources.sections', return_value=table):
                self.assertEqual(report(path, ['tile4'])['kernels']['tile4']['code_section_bytes'], 4)
                table[2] = ('.text.tile4', 0, len(META), 5)
                with self.assertRaises(ValueError):
                    report(path, ['tile4'])

    def test_code_section_digest(self):
        code = b'1234'
        module = META + code + code + b'padding'
        table = {1: ('.ze_info', 0, 0, len(META)),
                 2: ('.text.quad', 0, len(META), len(code)),
                 3: ('.text.tile4', 0, len(META) + len(code), len(code))}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.bin'
            path.write_bytes(module)
            with patch('report_resources.sections', return_value=table):
                original = report(path, ['quad', 'tile4'])
                digest = hashlib.sha256(code).hexdigest()
                for name in ('quad', 'tile4'):
                    self.assertEqual(original['kernels'][name]['code_section_sha256'], digest)
                path.write_bytes(META + code + b'1235' + b'padding')
                changed = report(path, ['quad', 'tile4'])
                self.assertEqual(changed['kernels']['quad'], original['kernels']['quad'])
                self.assertNotEqual(changed['kernels']['tile4']['code_section_sha256'], digest)
                self.assertNotEqual(changed['native_sha256'], original['native_sha256'])
                self.assertEqual(changed['kernels']['tile4']['code_section_bytes'], len(code))

    def test_nobits_code_is_not_file_backed(self):
        # SHT_NOBITS can share its offset with a later file-backed section.
        table = (f'  [ 1] .ze_info PROGBITS 000000 000000 {len(META):06x} 00 0 0 1\n'
                 f'  [ 2] .text.tile4 {{kind}} 000000 {len(META):06x} 000004 00 AX 0 0 1\n'
                 f'  [ 3] .padding PROGBITS 000000 {len(META):06x} 000004 00 0 0 1\n')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.bin'
            path.write_bytes(META + b'1234')
            with patch('report_resources.readelf', return_value=table.format(kind='PROGBITS')):
                self.assertEqual(report(path, ['tile4'])['kernels']['tile4']['code_section_sha256'],
                                 hashlib.sha256(b'1234').hexdigest())
            with patch('report_resources.readelf', return_value=table.format(kind='NOBITS')):
                with self.assertRaisesRegex(ValueError, 'Missing native code section'):
                    report(path, ['tile4'])

    def test_truncated_section(self):
        self.assertEqual(bounded_slice(b'0123', 1, 2), b'12')
        for offset, size in ((-1, 1), (0, 0), (3, 2), (4, 1)):
            with self.subTest(offset=offset, size=size), self.assertRaises(ValueError):
                bounded_slice(b'0123', offset, size)


if __name__ == '__main__':
    unittest.main()
