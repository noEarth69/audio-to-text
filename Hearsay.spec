# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [('src\\assets', 'assets')]
binaries = []
hiddenimports = ['faster_whisper', 'ctranslate2', 'pyaudiowpatch', 'sounddevice', 'customtkinter', 'pystray',
                 'pynput.keyboard._win32', 'pynput.mouse._win32',
                 'pycaw', 'pycaw.pycaw', 'pycaw.callbacks', 'comtypes']
tmp_ret = collect_all('customtkinter')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('faster_whisper')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('ctranslate2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# CUDA runtime DLLs (cuBLAS/cuDNN) from the nvidia-*-cu12 pip packages, so the
# frozen app can use the GPU. Skipped silently when the packages are absent.
import glob, os, site
for _sp in site.getsitepackages():
    for _sub in ('cublas', 'cudnn'):
        for _dll in glob.glob(os.path.join(_sp, 'nvidia', _sub, 'bin', '*.dll')):
            binaries.append((_dll, '.'))


a = Analysis(
    ['src\\hearsay\\__main__.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Hearsay',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['src\\assets\\icon.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Hearsay',
)
