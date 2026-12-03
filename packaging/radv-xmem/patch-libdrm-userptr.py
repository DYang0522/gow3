#!/usr/bin/env python3
from pathlib import Path

path = Path("out/libdrm-xmem/amdgpu/amdgpu_bo.c")
text = path.read_text()

old = """\targs.flags = AMDGPU_GEM_USERPTR_ANONONLY | AMDGPU_GEM_USERPTR_REGISTER |
\t\tAMDGPU_GEM_USERPTR_VALIDATE;"""
new = """\targs.flags = AMDGPU_GEM_USERPTR_REGISTER |
\t\tAMDGPU_GEM_USERPTR_VALIDATE;"""

if old not in text:
    raise SystemExit("libdrm amdgpu_create_bo_from_user_mem userptr flags not found; refusing to build an unverified variant")

text = text.replace(old, new, 1)
path.write_text(text)
print("Patched libdrm: removed AMDGPU_GEM_USERPTR_ANONONLY from userptr import")
