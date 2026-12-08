#!/usr/bin/env python3
"""Graft OpenChoice decision metadata into a GGUF file, verified by SHA-256.

Writes ``<arch>.decision.temperature.{choice,score,noul}`` (float32) and
``<arch>.decision.type`` (string), optionally ``<arch>.attention.non_causal_dense``
(bool, read by patches/gemma4-dense-only.patch). Tensor data is copied
verbatim; the script proves it by hashing the tensor data section of input and
output, and refuses to run when the input does not match ``--expect-sha256``.

Example:
    python scripts/graft_decision_metadata.py model.gguf model.decision.gguf \\
        --expect-sha256 <sha> --choice 1.3 --score 1.1 --noul 1.6 --type slot
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openchoice import gguf_meta  # noqa: E402

T_MIN, T_MAX = 0.5, 4.0
PRIMITIVES = ("choice", "score", "noul")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def graft(source, destination, *, temperatures, decision_type=None, non_causal_dense=None,
          expect_sha256=None):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Output must differ from input")
    input_sha = sha256_file(source)
    if expect_sha256 is not None and input_sha != expect_sha256.lower():
        raise ValueError(f"Input SHA-256 mismatch: expected {expect_sha256}, got {input_sha}")
    header = gguf_meta.read_header(source)
    arch = header.architecture
    if not isinstance(arch, str) or not arch:
        raise ValueError("GGUF has no general.architecture")
    updates = {}
    for primitive, value in temperatures.items():
        if primitive not in PRIMITIVES:
            raise ValueError(f"Unknown primitive {primitive}")
        if value is None:
            continue
        if not math.isfinite(value) or not T_MIN <= value <= T_MAX:
            raise ValueError(f"Temperature for {primitive} must lie in [{T_MIN}, {T_MAX}]")
        updates[f"{arch}.decision.temperature.{primitive}"] = gguf_meta.GGUFValue(gguf_meta.FLOAT32, float(value))
    if decision_type is not None:
        if not decision_type.strip():
            raise ValueError("decision type must be nonblank")
        updates[f"{arch}.decision.type"] = gguf_meta.GGUFValue(gguf_meta.STRING, decision_type)
    if non_causal_dense is not None:
        updates[f"{arch}.attention.non_causal_dense"] = gguf_meta.GGUFValue(gguf_meta.BOOL, bool(non_causal_dense))
    if not updates:
        raise ValueError("Nothing to graft")
    written = gguf_meta.rewrite(source, destination, updates)
    if written.tensors != header.tensors:
        raise RuntimeError("Tensor directory changed while grafting")
    source_data = gguf_meta.data_sha256(source, header)
    output_data = gguf_meta.data_sha256(destination, written)
    if source_data != output_data:
        raise RuntimeError("Tensor data changed while grafting")
    for key, entry in updates.items():
        value = written.get(key)
        if entry.type == gguf_meta.FLOAT32:
            ok = abs(value - entry.value) <= 1e-6 * max(1.0, abs(entry.value))
        else:
            ok = value == entry.value
        if not ok:
            raise RuntimeError(f"Grafted key {key} did not round-trip")
    return {
        "input": str(source), "output": str(destination), "architecture": arch,
        "input_sha256": input_sha, "output_sha256": sha256_file(destination),
        "tensor_data_sha256": output_data,
        "keys": {key: written.get(key) for key in updates},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--expect-sha256", help="Required SHA-256 of the input GGUF")
    for primitive in PRIMITIVES:
        parser.add_argument(f"--{primitive}", type=float, help=f"{primitive} temperature in [{T_MIN}, {T_MAX}]")
    parser.add_argument("--calibration", help="openchoice-calibration-v1 artifact bound to the input SHA-256")
    parser.add_argument("--type", dest="decision_type", help="Value for <arch>.decision.type (e.g. slot)")
    parser.add_argument("--non-causal-dense", action="store_true", help="Set <arch>.attention.non_causal_dense = true")
    parser.add_argument("--receipt", help="Write the JSON receipt here as well")
    args = parser.parse_args(argv)
    temperatures = {primitive: getattr(args, primitive) for primitive in PRIMITIVES}
    if args.calibration:
        from openchoice.calibration import CalibrationArtifact

        artifact = CalibrationArtifact.load(args.calibration)
        artifact.validate(model_sha256=sha256_file(args.input))
        for primitive, value in artifact.temperatures.items():
            if temperatures.get(primitive) is None:
                temperatures[primitive] = value
    receipt = graft(
        args.input, args.output, temperatures=temperatures, decision_type=args.decision_type,
        non_causal_dense=True if args.non_causal_dense else None, expect_sha256=args.expect_sha256,
    )
    text = json.dumps(receipt, indent=2)
    if args.receipt:
        Path(args.receipt).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
