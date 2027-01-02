"""Verify the exact offline Intel target ABI before publishing the host library."""
from pathlib import Path
import struct
import subprocess
import sys


def check(path):
    module = Path(path).read_bytes()
    note = struct.pack("<III8s", 8, 4, 6, b"IntelGT")
    if module.count(note) != 1 or struct.unpack_from("<I", module, module.index(note)+len(note))[0] != 0x03128004:
        raise ValueError("Expected ARL-H B0, IP 12.74.4")
    sections = subprocess.check_output(["readelf", "-W", "-S", path], text=True).split()
    required = {"embed", "winner", "control67", "route_gu", "dense66", "wide66", "triple", "quad", "stream_read", "dispatch_marker",
                "delta16", "delta16_b3", "delta16_wide", "router_wide", "mat8_quad", "dense3", "dense3_block", "dense3_split", "dense_w8", "dense_w16", "dense_r2w8", "dense_r2w12", "router3_block", "prefetch_lines", "tile3", "tile4", "dense3_signed", "tile3_signed", "tile3_planes", "tile3_block",
                "tile3_planes_block", "tile3_qkv", "mixer_s2048", "mixer_s4096", "qkv2_s3072", "qkv2_s6144", "qkv4_adjacent", "qkv4_striped", "tile3_mixer",
                "router3", "expert_groups", "reuse_down", "reuse_down2", "reuse_down4", "reuse_gu", "reuse_gu2", "reuse_gu2_block", "reuse_gu2_wg32", "reuse_gu2_s256",
                "reuse_gu2_signed", "reuse_down4_signed",
                "expert_items", "wide_gu", "wide_down",
                "mtp_pair", "mtp_stage", "mtp_kv_prime", "attention_scores", "attention_values", "attention_scores_wide", "attention_values_wide", "attention_scores_group", "attention_values_group", *(f"op{i}" for i in range(16)),
                *(f"mat{i}" for i in (0, 1, 8, 64, 66, 67, 68))}
    found = {name[6:] for name in sections if name.startswith(".text.")}
    # IGC emits this empty symbol-table entry for the constant T3 scale table.
    found.discard("Intel_Symbol_Table_Void_Program")
    if required != found or ".spv" in sections:
        raise ValueError(f"Expected native-only kernels, missing or extra {required ^ found}")
    print(f"IntelGT B0 0x03128004 with {len(found)} native target kernels")


if __name__ == "__main__":
    check(sys.argv[1])
