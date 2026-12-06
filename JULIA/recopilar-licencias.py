#!/usr/bin/env python3
"""Collect dependency license notices from the exact Cargo lockfile."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

project = Path(__file__).resolve().parent
repo = project.parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
metadata = json.loads(subprocess.check_output(['cargo', 'metadata', '--locked', '--offline', '--format-version', '1', '--manifest-path', str(project / 'Cargo.toml')], cwd=repo / 'memvid-agent-core'))
lines = ['Dependencias registradas en Cargo.lock; algunas pueden ser de compilación o de otras plataformas.\n']
for package in sorted(metadata['packages'], key=lambda p: (p['name'], p['version'])):
    lines.append(f"{package['name']} {package['version']} | {package.get('license') or 'ver archivos incluidos'} | {package.get('repository') or ''}\n")
    root = Path(package['manifest_path']).parent
    dest = out / 'rust' / f"{package['name']}-{package['version']}"
    files = set()
    for glob in ('LICENSE*', 'LICENCE*', 'COPYING*', 'NOTICE*'):
        files.update(p for p in root.glob(glob) if p.is_file())
    if package.get('license_file'):
        files.add(root / package['license_file'])
    for source in sorted(files):
        if source.is_file():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest / source.name)
(out / 'dependencias-rust.txt').write_text(''.join(lines))
llama = repo / 'memvid-agent-core/llama-cpp-turboquant'
shutil.copyfile(llama / 'LICENSE', out / 'llama-cpp-LICENSE')
shutil.copytree(llama / 'licenses', out / 'llama-cpp-third-party', dirs_exist_ok=True)
