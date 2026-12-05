#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <elf-binary> [<elf-binary> ...]" >&2
    exit 2
fi

for bin in "$@"; do
    if [ ! -f "$bin" ]; then
        echo "FAIL: missing binary: $bin" >&2
        exit 1
    fi

    file_out="$(file "$bin")"
    if ! grep -q "ELF 64-bit LSB executable, x86-64" <<<"$file_out"; then
        echo "FAIL: $bin is not an x86-64 ELF64 executable: $file_out" >&2
        exit 1
    fi
    if ! grep -q "statically linked" <<<"$file_out"; then
        echo "FAIL: $bin is not statically linked: $file_out" >&2
        exit 1
    fi
    if grep -q "not stripped" <<<"$file_out" || ! grep -qE '(^|, )stripped($|,)' <<<"$file_out"; then
        echo "FAIL: $bin is not stripped: $file_out" >&2
        exit 1
    fi

    shdrs="$(readelf -SW "$bin")"
    if grep -qE '[[:space:]](\.symtab|SYMTAB)[[:space:]]' <<<"$shdrs"; then
        echo "FAIL: $bin still contains a symbol table (.symtab / SYMTAB)" >&2
        exit 1
    fi

    phdrs="$(readelf -lW "$bin")"
    if grep -qE '^[[:space:]]+INTERP[[:space:]]' <<<"$phdrs"; then
        echo "FAIL: $bin contains PT_INTERP (dynamic loader forbidden)" >&2
        exit 1
    fi
    if grep -qE '^[[:space:]]+DYNAMIC[[:space:]]' <<<"$phdrs"; then
        echo "FAIL: $bin contains PT_DYNAMIC (dynamic linking forbidden)" >&2
        exit 1
    fi

    stack_line="$(grep -E '^[[:space:]]+GNU_STACK[[:space:]]' <<<"$phdrs" || true)"
    if [ -z "$stack_line" ]; then
        echo "FAIL: $bin missing PT_GNU_STACK segment" >&2
        exit 1
    fi
    if grep -q "RWE" <<<"$stack_line"; then
        echo "FAIL: $bin has executable stack (RWE): $stack_line" >&2
        exit 1
    fi
    if ! grep -qE '[[:space:]]RW[[:space:]]' <<<"$stack_line"; then
        echo "FAIL: $bin GNU_STACK is not RW: $stack_line" >&2
        exit 1
    fi

    rodata_line="$(grep -E ' \.rodata[[:space:]]' <<<"$shdrs" || true)"
    if [ -z "$rodata_line" ]; then
        echo "FAIL: $bin missing .rodata section" >&2
        exit 1
    fi
    rodata_size_hex="$(awk '{for(i=1;i<=NF;i++) if($i==".rodata"){print $(i+4); exit}}' <<<"$rodata_line")"
    rodata_size=$((16#$rodata_size_hex))
    if [ "$rodata_size" -le 0 ]; then
        echo "FAIL: $bin has empty .rodata section" >&2
        exit 1
    fi

    size_bytes="$(stat -c %s "$bin")"
    echo "OK: $bin (${size_bytes} B, .rodata=${rodata_size} B, 0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped)"
done
