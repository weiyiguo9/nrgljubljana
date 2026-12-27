"""Contents of an HDF5 file from the text output of h5dump, for tests that must not require h5py."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

import numpy as np

TOKEN = re.compile(r'^\s*(?:(GROUP|DATASET) "([^"]*)" \{|(DATATYPE|DATASPACE)\s+(.*?)|(DATA) \{|(.*\}))\s*$')


def read(path: Path) -> dict[str, np.ndarray | list[str]]:
    """All datasets by their full path: arrays of numbers in their shape, or lists of strings."""
    text = subprocess.run(["h5dump", "-y", "-w", "0", "-m", "%.17g", str(path)], check=True, stdout=subprocess.PIPE, text=True).stdout
    result: dict[str, np.ndarray | list[str]] = {}
    stack: list[str] = []
    shape: tuple[int, ...] = ()
    is_string = is_complex = False
    lines = iter(text.splitlines())
    next(lines)  # HDF5 "file" {
    for line in lines:
        if not (match := TOKEN.match(line)):
            continue
        kind, name, declaration, value, data, _ = match.groups()
        if kind:
            stack.append(name.strip("/"))
        elif declaration:
            if declaration == "DATATYPE":
                is_string, is_complex = "H5T_STRING" in value, "H5T_COMPOUND" in value
            else:
                shape = tuple(int(n) for n in re.search(r"\{ \((.*?)\)", value)[1].split(",")) if "SIMPLE" in value else ()
            if value.endswith("{"):  # block of several lines
                while not next(lines).strip() == "}":
                    pass
        elif data:
            content, depth = [], 1
            while depth:
                item = next(lines).strip()
                if not is_string or item == "}":  # each element of a compound type has its own braces
                    depth += item.count("{") - item.count("}")
                content.append(item)
            path_name = "/".join(s for s in stack if s)
            if is_string:
                result[path_name] = re.findall(r'"((?:[^"\\]|\\.)*)"', "\n".join(content))
            else:
                numbers = np.array(re.sub(r"[{},]", " ", " ".join(content)).split(), dtype=float)
                if is_complex:
                    numbers = numbers[0::2] + 1j * numbers[1::2]
                result[path_name] = numbers.reshape(shape)
        elif stack:
            stack.pop()
    return result
