#!/usr/bin/env python3
"""Validate toolchain/PROVENANCE.json against toolchain/isa.py, sources, and built kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import isa


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check(obj_path=None):
    prov_path = TOOLCHAIN_DIR / "PROVENANCE.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    # 1. Verify toolchain/isa.py hash and exact form counts
    isa_path = REPO_ROOT / prov["isa"]["file"]
    isa_hash = sha256_bytes(isa_path.read_bytes())
    if isa_hash != prov["isa"]["sha256"]:
        raise AssertionError(
            f"isa.py sha256 drift: got {isa_hash}, pinned {prov['isa']['sha256']}"
        )

    all_forms = [f for fs in isa.FORMS.values() for f in fs]
    sm70_forms = [f for f in all_forms if "SM70" in f.arches]
    shared_sm70 = [f for f in sm70_forms if len(f.arches) > 1]
    only_sm70 = [f for f in sm70_forms if f.arches == ("SM70",)]
    sm86_forms = [f for f in all_forms if "SM86" in f.arches]
    sm89_forms = [f for f in all_forms if "SM89" in f.arches]

    actual_isa = {
        "total_forms": len(all_forms),
        "sm70_forms": len(sm70_forms),
        "sm70_shared_forms": len(shared_sm70),
        "sm70_only_forms": len(only_sm70),
        "sm86_forms": len(sm86_forms),
        "sm89_forms": len(sm89_forms),
    }
    for key, val in actual_isa.items():
        expected = prov["isa"][key]
        if val != expected:
            raise AssertionError(f"isa.{key} mismatch: got {val}, pinned {expected}")

    # 2. Verify per-module kernel counts across engine/kernels/
    kdir = REPO_ROOT / "engine/kernels"
    modules = sorted(kdir.glob("kernels_*_sm70.asm"))
    if len(modules) != prov["kernels"]["kernel_modules"]:
        raise AssertionError(
            f"kernel module count mismatch: got {len(modules)}, pinned {prov['kernels']['kernel_modules']}"
        )
    actual_per_mod = {}
    for mod in modules:
        ks = re.findall(r"^\s*global\s+(k_\w+)\b", mod.read_text(encoding="utf-8"), re.M)
        actual_per_mod[mod.name] = len(ks)
    if actual_per_mod != prov["kernels"]["per_module_counts"]:
        raise AssertionError(
            f"per_module_counts mismatch:\n  got:    {actual_per_mod}\n  pinned: {prov['kernels']['per_module_counts']}"
        )
    if sum(actual_per_mod.values()) != prov["kernels"]["kernel_count"]:
        raise AssertionError("sum(per_module_counts) != kernel_count")

    # 3. Verify built ELF object if provided or present
    if obj_path is None:
        candidate = REPO_ROOT / prov["kernels"]["object"]
        if candidate.is_file():
            obj_path = candidate
    if obj_path is not None:
        obj_path = Path(obj_path)
        if not obj_path.is_file():
            raise AssertionError(f"missing kernel object: {obj_path}")
        nm = subprocess.check_output(["nm", "-ng", "--defined-only", str(obj_path)], text=True)
        entries = re.findall(r"^([\da-fA-F]+) R (k_\w+)$", nm, re.M)
        if len(entries) != prov["kernels"]["kernel_count"]:
            raise AssertionError(
                f"ELF kernel count mismatch: got {len(entries)}, pinned {prov['kernels']['kernel_count']}"
            )
        with tempfile.TemporaryDirectory() as td:
            ro_bin = Path(td) / "rodata.bin"
            subprocess.check_call(
                ["objcopy", "-O", "binary", "-j", ".rodata", str(obj_path), str(ro_bin)]
            )
            raw = ro_bin.read_bytes()
        if len(raw) != prov["kernels"]["rodata_bytes"]:
            raise AssertionError(
                f".rodata bytes mismatch: got {len(raw)}, pinned {prov['kernels']['rodata_bytes']}"
            )
        if len(raw) % 16 != 0 or len(raw) // 16 != prov["kernels"]["instruction_slots"]:
            raise AssertionError(
                f"instruction slots mismatch: got {len(raw)//16}, pinned {prov['kernels']['instruction_slots']}"
            )
        ro_hash = sha256_bytes(raw)
        if ro_hash != prov["kernels"]["rodata_sha256"]:
            raise AssertionError(
                f".rodata sha256 drift: got {ro_hash}, pinned {prov['kernels']['rodata_sha256']}"
            )

    elf_status = (
        f"{prov['kernels']['instruction_slots']} slots ({prov['kernels']['rodata_bytes']} B .rodata, ELF verified)"
        if obj_path is not None
        else "source/ISA only (ELF object not provided)"
    )
    print(
        f"PROVENANCE OK: isa.py={actual_isa['sm70_forms']} SM70/{actual_isa['total_forms']} total forms, "
        f"{prov['kernels']['kernel_count']} kernels across {prov['kernels']['kernel_modules']} modules, "
        f"{elf_status}, upstream base={prov['upstream_lineage']['base_commit']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", nargs="?", type=Path, default=None)
    args = parser.parse_args()
    check(args.object)


if __name__ == "__main__":
    main()
