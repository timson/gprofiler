# -*- mode: python ; coding: utf-8 -*-
import os

block_cipher = None
onedir = os.environ.get("PYINSTALLER_MODE", "onefile") == "onedir"

a = Analysis(
    scripts=["pyi_build.py"],
    pathex=["/app"],
    binaries=[],
    datas=[("gprofiler/resources", "gprofiler/resources")],
    hiddenimports=["backports.tarfile"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["readline"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if onedir:
    # Pre-extracted directory mode for Docker containers:
    # avoids runtime /tmp extraction, eliminates UPX anonymous-RAM expansion,
    # and allows the kernel to share/reclaim clean read-only binary pages.
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="gprofiler",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="gprofiler",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="gprofiler",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=True,
    )
