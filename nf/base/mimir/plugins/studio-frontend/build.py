#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

"""Build and stage the locked production component, independently of host builds."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--output", type = Path, required = True,
                        help = "Package directory (manifest and plugin.wasm only).")
    parser.add_argument("--target-dir", type = Path,
                        help = "Task-owned Cargo build cache; defaults to CARGO_TARGET_DIR or repo target.")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repo = source.parent.parent
    target = (args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR", repo / "target/studio-frontend-build"))).resolve()
    output = args.output.resolve()
    env = dict(os.environ)
    # Do not embed checkout/cache paths in assert locations or generated bindings.
    # Keep toolchain/lockfile fixed for byte-identical builds across checkout moves.
    encoded = env.get("CARGO_ENCODED_RUSTFLAGS")
    flags = encoded.split("\x1f") if encoded else shlex.split(env.get("RUSTFLAGS", ""))
    remaps = [(repo, "/mimir"), (target, "/mimir-target")]
    # Cargo also uses ~/.cargo when CARGO_HOME is unset; both forms must
    # produce the same remapped locations for a relocatable package hash.
    cargo_home = Path(env.get("CARGO_HOME") or Path.home() / ".cargo").resolve()
    # Cargo preserves the supplied spelling in rustc source paths. Normalize
    # its input too, so aliases such as studio/../worker match the remap prefix.
    env["CARGO_HOME"] = str(cargo_home)
    remaps.append((cargo_home, "/cargo-home"))
    for original, replacement in remaps:
        flags.append(f"--remap-path-prefix={original}={replacement}")
    env.pop("RUSTFLAGS", None)
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    env.setdefault("CARGO_BUILD_JOBS", "4")
    # Native, dependency-free wrapper works on Windows too; a .py shebang wrapper
    # would not be a directly executable Cargo compiler wrapper there.
    tools = target / "studio-frontend-build-tools"
    tools.mkdir(parents = True, exist_ok = True)
    wrapper = tools / ("reproducible-rustc.exe" if os.name == "nt" else "reproducible-rustc")
    subprocess.run([env.get("RUSTC", "rustc"), "--edition=2024", "-O",
                    str(source / "reproducible-rustc.rs"), "-o", str(wrapper)],
                   check = True, timeout = 60)
    env.pop("RUSTC_WORKSPACE_WRAPPER", None)
    env["RUSTC_WRAPPER"] = str(wrapper)
    subprocess.run([
        "cargo", "build", "--locked", "--release", "--target", "wasm32-wasip2",
        "--manifest-path", str(source / "Cargo.toml"), "--target-dir", str(target),
    ], cwd = repo, env = env, check = True, timeout = 900)
    artifact = target / "wasm32-wasip2/release/studio_frontend.wasm"
    if shutil.which("wasm-tools"):
        subprocess.run(["wasm-tools", "validate", str(artifact)], check = True, timeout = 60)
    output.mkdir(parents = True, exist_ok = True)
    hashes = {}
    for name, original in [("mimir-plugin.toml", source / "mimir-plugin.toml"), ("plugin.wasm", artifact)]:
        data = original.read_bytes()
        with tempfile.NamedTemporaryFile(dir = output, prefix = ".studio-build-", delete = False) as staged:
            temporary = Path(staged.name)
            staged.write(data)
        temporary.chmod(0o644)
        temporary.replace(output / name)
        hashes[name] = hashlib.sha256(data).hexdigest()
    print(json.dumps({"plugin_id": "studio.frontend", "package": str(output), "artifacts": hashes}, sort_keys = True))


if __name__ == "__main__":
    main()
