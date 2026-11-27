"""Builds dist/AtelierAudio-<version>/ (PyInstaller, one folder) and installs it.

Uses the StreamHub build venv (pywebview + PyInstaller + Pillow + numpy + scipy + imageio-ffmpeg):
    & "$env:LOCALAPPDATA\\StreamHub-build\\venv\\Scripts\\python.exe" atelier\\build_exe.py

One folder rather than one file: the app starts its worker processes at launch, and a one-file
exe would unpack numpy and scipy again on every start.

Install = copy to %LOCALAPPDATA%\\Programs\\AtelierAudio (AtelierAudio.exe + _internal + ffmpeg.exe),
Desktop and Start menu shortcuts, and an "Ouvrir avec > Atelier Audio" entry for the audio
formats (current user only, no default app is changed).
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import winreg

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(os.environ.get("LOCALAPPDATA", HERE), "AtelierAudio-build")
INSTALL = os.path.join(os.environ.get("LOCALAPPDATA", HERE), "Programs", "AtelierAudio")
NAME = "AtelierAudio"
sys.path.insert(0, HERE)


def version() -> str:
    with open(os.path.join(HERE, "app.py"), encoding="utf-8") as f:
        return re.search(r'^VERSION = "([\d.]+)"', f.read(), re.M).group(1)


def _squircle(size, n=5.0, pad=28):
    big = size * 4
    img = Image.new("L", (big, big), 0)
    r = big / 2 - pad * 4
    pts = []
    for i in range(720):
        t = 2 * math.pi * i / 720
        c, s = math.cos(t), math.sin(t)
        pts.append((big / 2 + math.copysign(abs(c) ** (2 / n) * r, c),
                    big / 2 + math.copysign(abs(s) ** (2 / n) * r, s)))
    ImageDraw.Draw(img).polygon(pts, fill=255)
    return img.resize((size, size), Image.LANCZOS)


def make_icon(path):
    """A black vinyl record with an orange label and a clean wave across it."""
    S = 1024
    bg = Image.new("RGB", (S, S), (18, 16, 22))
    glow = Image.new("RGB", (S, S), (0, 0, 0))
    d = ImageDraw.Draw(glow)
    d.ellipse((120, 140, 900, 920), fill=(255, 120, 50))
    glow = glow.filter(ImageFilter.GaussianBlur(170))
    bg = Image.blend(bg, glow, 0.55).convert("RGBA")
    art = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(art)
    c, R = S / 2, 400
    d.ellipse((c - R, c - R, c + R, c + R), fill=(14, 14, 16, 255))
    for r in range(R - 30, 150, -26):
        d.ellipse((c - r, c - r, c + r, c + r), outline=(48, 48, 56, 255), width=3)
    d.ellipse((c - 140, c - 140, c + 140, c + 140), fill=(255, 138, 61, 255))
    d.ellipse((c - 18, c - 18, c + 18, c + 18), fill=(14, 14, 16, 255))
    pts = []
    for i in range(0, 701):
        x = c - 350 + i
        env = math.sin(math.pi * i / 700)
        pts.append((x, c + 120 * env * math.sin(i / 700 * 2 * math.pi * 3.2)))
    d.line(pts, fill=(255, 255, 255, 240), width=26, joint="curve")
    bg = Image.alpha_composite(bg, art)
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(bg, (0, 0), _squircle(S))
    icon.resize((256, 256), Image.LANCZOS).save(
        path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def shortcut(lnk, target, icon):
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);"
          "$s.TargetPath=$env:TARGET;$s.WorkingDirectory=$env:WORKDIR;"
          "$s.IconLocation=$env:ICON;$s.Description='Atelier Audio, restauration de vinyles et de musique';$s.Save()")
    env = {**os.environ, "LNK": lnk, "TARGET": target, "WORKDIR": os.path.dirname(target), "ICON": icon}
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, env=env)


def register_open_with(exe, icon):
    """Adds Atelier Audio to the "Ouvrir avec" menu of the audio formats (HKCU only)."""
    import app
    base = rf"Software\Classes\Applications\{NAME}.exe"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base) as k:
        winreg.SetValueEx(k, "FriendlyAppName", 0, winreg.REG_SZ, "Atelier Audio")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base + r"\DefaultIcon") as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, icon)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base + r"\shell\open\command") as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, f'"{exe}" "%1"')
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base + r"\SupportedTypes") as k:
        for ext in sorted(app.AUDIO_EXT):
            winreg.SetValueEx(k, ext, 0, winreg.REG_SZ, "")
    for ext in sorted(app.AUDIO_EXT):
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}\OpenWithList\{NAME}.exe"):
            pass


def stop_running():
    """Closes an open Atelier Audio (and its workers) so its files can be replaced."""
    subprocess.run(["taskkill", "/F", "/T", "/IM", f"{NAME}.exe"], capture_output=True)


def main():
    import imageio_ffmpeg
    os.makedirs(BUILD, exist_ok=True)
    v = version()
    icon = os.path.join(BUILD, "atelier.ico")
    make_icon(icon)
    dist = os.path.join(HERE, "dist")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", NAME, "--icon", icon,
        "--add-data", f"{os.path.join(HERE, 'ui.html')}{os.pathsep}.",
        "--exclude-module", "imageio_ffmpeg", "--exclude-module", "matplotlib", "--exclude-module", "tkinter",
        "--exclude-module", "PIL", "--exclude-module", "torchaudio",
        "--collect-submodules", "demucs", "--collect-data", "demucs", "--hidden-import", "yaml",
        "--hidden-import", "separate", "--hidden-import", "sounddevice", "--collect-binaries", "_sounddevice_data",
        "--paths", HERE,
        "--distpath", os.path.join(BUILD, "dist"),
        "--workpath", os.path.join(BUILD, "work"),
        "--specpath", BUILD,
        os.path.join(HERE, "app.py"),
    ], check=True)
    built = os.path.join(BUILD, "dist", NAME)
    shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), os.path.join(built, "ffmpeg.exe"))
    shutil.copy2(icon, os.path.join(built, "atelier.ico"))

    versioned = os.path.join(dist, f"{NAME}-{v}")
    shutil.rmtree(versioned, ignore_errors=True)
    shutil.copytree(built, versioned)

    stop_running()
    shutil.rmtree(os.path.join(INSTALL, "_internal"), ignore_errors=True)
    shutil.copytree(built, INSTALL, dirs_exist_ok=True)
    installed = os.path.join(INSTALL, f"{NAME}.exe")
    ico = os.path.join(INSTALL, "atelier.ico")
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    start_menu = os.path.join(os.environ["APPDATA"], "Microsoft", "Windows", "Start Menu", "Programs")
    links = []
    for folder in (desktop, start_menu):
        if os.path.isdir(folder):
            lnk = os.path.join(folder, "Atelier Audio.lnk")
            shortcut(lnk, installed, ico)
            links.append(lnk)
    register_open_with(installed, ico)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(INSTALL) for f in fs)
    print(json.dumps({"success": True, "version": v, "dist": versioned, "installed": installed,
                      "size_mb": round(size / 1e6, 1), "shortcuts": links}))


if __name__ == "__main__":
    main()
