"""Embed validated SPIR-V in the single, digest-pinned runtime artifact."""
from pathlib import Path
import struct
import sys


def emit(path):
    data = path.read_bytes()
    if len(data) < 20 or len(data) % 4 or data[:4] != b"\x03\x02\x23\x07":
        raise ValueError(f"Invalid SPIR-V module {path}")
    print(f"constexpr std::uint32_t {path.stem}_spv[] = {{")
    for pos in range(0, len(data), 32):
        print("    " + "".join(f"0x{v:08x}," for v, in struct.iter_unpack("<I", data[pos:pos+32])))
    print("};")


if __name__ == "__main__":
    print("#include <cstdint>")
    for arg in sys.argv[1:]:
        emit(Path(arg))
