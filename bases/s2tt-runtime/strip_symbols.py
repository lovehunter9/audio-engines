"Remove non-runtime ELF symbols while verifying every allocated section."

import hashlib
import struct
import subprocess

HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
SECTION = struct.Struct("<IIQQQQIIQQ")


def allocated(path):
    with path.open("rb") as handle:
        header = HEADER.unpack(handle.read(HEADER.size))
        if header[0][:6] != b"\x7fELF\x02\x01":
            raise ValueError(f"Unsupported ELF: {path}")
        offset, size, count, strings_index = header[6], header[11], header[12], header[13]
        if size != SECTION.size or not 0 < count < 65535:
            raise ValueError(f"Unsupported section table: {path}")
        sections = []
        for i in range(count):
            handle.seek(offset + i * size)
            sections.append(SECTION.unpack(handle.read(size)))
        names_section = sections[strings_index]
        handle.seek(names_section[4])
        names = handle.read(names_section[5])
        result = {}
        has_symbols = False
        for section in sections:
            name = names[section[0]:].split(b"\0", 1)[0].decode()
            has_symbols |= name == ".symtab" or name.startswith((".debug", ".zdebug"))
            if not section[2] & 2:
                continue
            digest = hashlib.sha256()
            if section[1] != 8:
                handle.seek(section[4])
                left = section[5]
                while left:
                    block = handle.read(min(left, 8 * 1024 * 1024))
                    if not block:
                        raise ValueError(f"Truncated allocated section: {path}")
                    digest.update(block)
                    left -= len(block)
            result[name] = [section[1], section[2], section[3], section[5], digest.hexdigest()]
        return result, has_symbols


def trim(directory):
    result = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file() or ".so" not in path.name:
            continue
        before_size = path.stat().st_size
        if before_size < 5 * 1024 * 1024:
            continue
        with path.open("rb") as handle:
            if handle.read(4) != b"\x7fELF":
                continue
        before, has_symbols = allocated(path)
        if not has_symbols:
            continue
        subprocess.check_call(["strip", "--strip-unneeded", str(path)], timeout=60)
        after, _ = allocated(path)
        if before != after:
            raise RuntimeError(f"Allocated ELF sections changed: {path}")
        after_size = path.stat().st_size
        result.append({"path": str(path), "before_bytes": before_size,
                       "after_bytes": after_size, "allocated_sections": "unchanged"})
    return result
