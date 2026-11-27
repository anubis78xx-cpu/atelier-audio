"""Atelier Audio: restores and masters music, made first for old vinyl records.

Import, Cleaning, Mastering, Export, like MAGIX Audio Cleaning Lab:
- automatic analysis that picks the right modules and strengths;
- clicks, crackle, hiss and surface noise, rumble, mains hum, clipping;
- EQ, stereo width (mono for mono records), loudness normalisation with a peak limiter;
- instant A/B listening (original, restored, what is removed) on a selection;
- batch export to FLAC, WAV or MP3 with the tags of the source.

Run:  python app.py [files or folders...]   (needs pywebview, numpy, scipy, imageio-ffmpeg)
Data: %LOCALAPPDATA%\\AtelierAudio
"""
import concurrent.futures
import copy
import functools
import hashlib
import json
import multiprocessing
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import dsp

VERSION = "2.3"
APP = "Atelier Audio"
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = getattr(sys, "_MEIPASS", HERE)
EXE_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else HERE
DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", HERE), "AtelierAudio")
PREVIEW_DIR = os.path.join(DATA_DIR, "apercu")
MODEL_DIR = os.path.join(DATA_DIR, "modeles")
STATE_FILE = os.path.join(DATA_DIR, "etat.json")
INSTANCE_FILE = os.path.join(DATA_DIR, "instance.json")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

LOSSY_CODECS = {"mp3", "mp3float", "aac", "opus", "vorbis", "wmav1", "wmav2", "wmapro", "ac3", "eac3",
                "mp2", "amr_nb", "amr_wb", "musepack7", "musepack8", "ra_144", "ra_288", "cook", "atrac3"}
AUDIO_EXT = {".mp3", ".flac", ".wav", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".mp4", ".webm", ".wma",
             ".ape", ".wv", ".aif", ".aiff", ".aifc", ".dsf", ".dff", ".tta", ".tak", ".mpc", ".mka",
             ".ac3", ".w64", ".rf64", ".caf", ".alac", ".mp2", ".au", ".3gp", ".amr"}
FORMATS = {
    "flac24": {"label": "FLAC 24 bits (sans perte, conseillé)", "ext": ".flac",
               "args": ["-c:a", "flac", "-sample_fmt", "s32", "-compression_level", "8"], "cover": True},
    "wav24": {"label": "WAV 24 bits", "ext": ".wav", "args": ["-c:a", "pcm_s24le"], "cover": False},
    "wav16": {"label": "WAV 16 bits (qualité CD)", "ext": ".wav",
              "args": ["-af", "aresample=osf=s16:dither_method=triangular", "-c:a", "pcm_s16le"], "cover": False},
    "mp3": {"label": "MP3 320 kbit/s", "ext": ".mp3",
            "args": ["-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3"], "cover": True},
}

TOKEN = secrets.token_hex(12)
FILES = {}                 # id -> file record (path, name, info, settings, analysis, profile...)
ORDER = []                 # ids in display order
AUDIO = {}                 # id -> (x float32 (ch, n), sr), only the last two used files
AUDIO_LOCK = threading.Lock()
JOB = {"running": False}
SEP = {"running": False}   # instrument separation job
STEMS = {}                 # id -> {"sr", "stems": {source: float32 (ch, n)}, "folder"}
MAIN = {}


# ----------------------------------------------------------------------------------------------
# ffmpeg: decode and encode
# ----------------------------------------------------------------------------------------------
def ffmpeg_exe():
    if "ffmpeg" in MAIN:
        return MAIN["ffmpeg"]
    found = None
    for folder in (EXE_DIR, BUNDLE):
        p = os.path.join(folder, "ffmpeg.exe")
        if os.path.isfile(p):
            found = p
            break
    if not found:
        try:
            import imageio_ffmpeg
            found = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            found = shutil.which("ffmpeg")
    MAIN["ffmpeg"] = found
    return found


def probe(path):
    """Sample rate, channels, duration and bit depth from ffmpeg's banner."""
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg introuvable")
    r = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, creationflags=NO_WINDOW)
    txt = r.stderr.decode("utf-8", "replace")
    info = {"sr": 44100, "channels": 2, "duration": 0.0, "codec": "", "bits": None}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"Stream #\S+.*?: Audio: ([^,\n]+), (\d+) Hz, ([^,\n]+)(?:, ([^,\n]+))?", txt)
    if not m:
        raise RuntimeError("aucune piste audio dans ce fichier")
    info["codec"] = m.group(1).split()[0]
    info["sr"] = int(m.group(2))
    lay = m.group(3).strip()
    info["channels"] = 1 if lay.startswith("mono") or lay == "1 channels" else 2
    fmt = (m.group(4) or "")
    b = re.search(r"\((\d+) bit\)", txt)
    info["bits"] = int(b.group(1)) if b else (16 if "s16" in fmt else 24 if "s24" in fmt else
                                              32 if ("s32" in fmt or "flt" in fmt) else None)
    return info


def decode(path, info):
    exe = ffmpeg_exe()
    sr = info["sr"]
    if sr > 192000:
        sr = 192000
    ch = info["channels"]
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-map", "0:a:0",
                        "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
                       capture_output=True, creationflags=NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(r.stderr.decode("utf-8", "replace").strip()[-300:] or "décodage impossible")
    x = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, ch).T.copy()
    np.nan_to_num(x, copy=False)
    return x, sr


def encode(y, sr, src, out, fmt, title=None, meta=None):
    """Writes y (float32 (ch, n)) to out with the tags (and cover when possible) of src."""
    exe = ffmpeg_exe()
    spec = FORMATS[fmt]
    tmp = out + ".part" + spec["ext"]
    for with_cover in ([True, False] if spec["cover"] else [False]):
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "f32le", "-ar", str(sr), "-ac", str(y.shape[0]), "-i", "pipe:0",
               "-i", src, "-map", "0:a", "-map_metadata", "1"]
        if title:
            cmd += ["-metadata", f"title={title}"]
        for k, v in (meta or {}).items():
            cmd += ["-metadata", f"{k}={v}"]
        if with_cover:
            cmd += ["-map", "1:v?", "-c:v", "copy", "-disposition:v", "attached_pic"]
        cmd += spec["args"] + [tmp]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        err = b""
        try:
            step = 1 << 18
            for a in range(0, y.shape[1], step):
                p.stdin.write(np.ascontiguousarray(y[:, a:a + step].T).tobytes())
            p.stdin.close()
            err = p.stderr.read()
            p.wait()
        except (BrokenPipeError, OSError):
            err = p.stderr.read()
            p.wait()
        if p.returncode == 0 and os.path.isfile(tmp):
            os.replace(tmp, out)
            return
        try:
            os.remove(tmp)
        except OSError:
            pass
    raise RuntimeError("encodage impossible: " + err.decode("utf-8", "replace").strip()[-300:])


# ----------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------
def file_id(path):
    return hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode("utf-8", "surrogatepass")).hexdigest()[:12]


def public(rec):
    st = rec.get("settings")
    if isinstance(st, dict) and isinstance(st.get("eq"), dict):
        st["eq"]["bands"] = dsp.eq_bands(st["eq"].get("bands"))
    return {k: rec.get(k) for k in ("id", "path", "name", "info", "settings", "analysis_notes",
                                    "profile_region", "exported", "error", "preset")}


def add_paths(paths):
    found = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in AUDIO_EXT:
                        found.append(os.path.join(root, n))
        elif os.path.isfile(p) and os.path.splitext(p)[1].lower() in AUDIO_EXT:
            found.append(p)
    added = []
    for p in found:
        fid = file_id(p)
        if fid in FILES:
            continue
        rec = {"id": fid, "path": p, "name": os.path.splitext(os.path.basename(p))[0], "info": None,
               "settings": dsp.settings_from(), "analysis": None, "analysis_notes": None,
               "profile": None, "profile_region": None, "exported": None, "error": None, "preset": None}
        try:
            rec["info"] = probe(p)
        except Exception as e:
            rec["error"] = str(e)
        FILES[fid] = rec
        ORDER.append(fid)
        added.append(public(rec))
    return added


def audio(fid):
    """Decoded samples of a file, kept for the two most recent files."""
    with AUDIO_LOCK:
        if fid in AUDIO:
            AUDIO[fid] = AUDIO.pop(fid)
            return AUDIO[fid]
    rec = FILES[fid]
    if not rec["info"]:
        rec["info"] = probe(rec["path"])
    x, sr = decode(rec["path"], rec["info"])
    with AUDIO_LOCK:
        AUDIO[fid] = (x, sr)
        while len(AUDIO) > 2:
            AUDIO.pop(next(iter(AUDIO)))
    if rec.get("lufs") is None:
        rec["lufs"] = dsp.loudness(x, sr)
    return x, sr


def spectral_edits(st):
    sp = (st or {}).get("spectral") or {}
    return [e for e in (sp.get("edits") or []) if isinstance(e, dict)] if sp.get("on", True) else []


def edited(fid, st):
    """Decoded samples with the spectral eraser boxes applied (kept for the last settings)."""
    x, sr = audio(fid)
    eds = spectral_edits(st)
    if not eds:
        return x, sr
    rec = FILES[fid]
    key = json.dumps(eds, sort_keys=True)
    c = rec.get("edit_cache")
    if c and c[0] == key and c[1] is not None and c[1].shape == x.shape:
        return c[1], sr
    y = dsp.spectral_repair(x, sr, eds)
    rec["edit_cache"] = (key, y)
    return y, sr


def fstats(fid):
    """Whole file measurements for mastering, computed once per file."""
    rec = FILES[fid]
    if rec.get("fstats") is None:
        x, sr = audio(fid)
        rec["fstats"] = dsp.file_stats(x, sr)
    return rec["fstats"]


def needs_fstats(st):
    return st["tonal"]["on"] or st["comp"]["on"]


def pool():
    if MAIN.get("pool") is None:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
        MAIN["pool"] = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        for _ in range(workers):
            MAIN["pool"].submit(dsp.warm_up)
    return MAIN["pool"]


def analyse(fid):
    rec = FILES[fid]
    x, sr = audio(fid)
    lossy = (rec.get("info") or {}).get("codec", "").lower() in LOSSY_CODECS
    a = dsp.analyse(x, sr, rec["profile"], lossy=lossy)
    if rec["profile"] is None:
        rec["profile"] = a.get("profile")
    rec["analysis"] = {k: v for k, v in a.items() if k not in ("settings", "notes", "profile")}
    rec["analysis_notes"] = a["notes"]
    old = rec["settings"]
    new = a["settings"]
    # the analysis sets the cleaning; the mastering chosen by the user stays as it is
    for key in ("tonal", "eq", "comp", "exciter", "loudness"):
        new[key] = old[key]
    if not new["width"]["on"]:
        new["width"] = old["width"]
    rec["settings"] = new
    rec["preset"] = "auto"
    return a


def out_path(rec, fmt, dest):
    folder = dest or os.path.join(os.path.dirname(rec["path"]), "Restauré")
    os.makedirs(folder, exist_ok=True)
    ext = FORMATS[fmt]["ext"]
    base = os.path.join(folder, rec["name"])
    out = base + ext
    if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(rec["path"])):
        base += " (restauré)"
        out = base + ext
    i = 2
    while os.path.exists(out):
        out = f"{base} ({i}){ext}"
        i += 1
    return out


def export_job(ids, fmt, dest, auto):
    JOB.update(running=True, cancel=False, total=len(ids), index=0, progress=0.0, current="",
               step="", done=[], errors=[], started=time.time())
    try:
        for i, fid in enumerate(ids):
            if JOB["cancel"]:
                break
            rec = FILES.get(fid)
            if not rec:
                continue
            JOB.update(index=i, current=rec["name"], progress=0.0, step="Lecture")
            try:
                x, sr = audio(fid)
                if auto and rec.get("preset") != "auto" and not rec.get("touched"):
                    JOB["step"] = "Analyse"
                    analyse(fid)
                JOB["step"] = "Restauration"
                x, sr = edited(fid, rec["settings"])
                fs = fstats(fid) if needs_fstats(rec["settings"]) else None
                y, stats = dsp.process(x, sr, rec["settings"], rec["profile"],
                                       progress=lambda f: JOB.update(progress=f),
                                       cancel=lambda: JOB["cancel"], pool=pool(), fstats=fs)
                JOB.update(step="Enregistrement", progress=0.95)
                out = out_path(rec, fmt, dest)
                encode(y, sr, rec["path"], out, fmt)
                rec["exported"] = out
                JOB["done"].append({"id": fid, "name": rec["name"], "out": out, "stats": stats})
            except dsp.Cancelled:
                break
            except Exception as e:
                traceback.print_exc()
                JOB["errors"].append({"id": fid, "name": rec["name"], "error": str(e)})
    finally:
        JOB.update(running=False, progress=1.0, step="Terminé", index=JOB.get("total", 0))


# ----------------------------------------------------------------------------------------------
# Instrument separation (vocals, drums, bass, other) and remix
# ----------------------------------------------------------------------------------------------
def stems_folder(rec, dest):
    folder = os.path.join(dest or os.path.dirname(rec["path"]), "Pistes séparées", rec["name"])
    os.makedirs(folder, exist_ok=True)
    return folder


def separate_job(fid, fmt, dest, clean):
    rec = FILES[fid]
    SEP.update(running=True, cancel=False, progress=0.0, step="Lecture", fid=fid, name=rec["name"],
               error=None, done=None, started=time.time())

    def prog(base, span):
        return lambda f, step=None: SEP.update(progress=base + span * f, **({"step": step} if step else {}))
    try:
        import separate as sepmod
        x, sr = edited(fid, rec["settings"])
        span = 0.92
        if clean:
            st = copy.deepcopy(rec["settings"])
            for key in ("tonal", "eq", "comp", "exciter", "width", "loudness"):
                st[key]["on"] = False
            SEP["step"] = "Nettoyage"
            x, _ = dsp.process(x, sr, st, rec["profile"], progress=prog(0.0, 0.08),
                               cancel=lambda: SEP["cancel"], pool=pool())
            span = 0.84
        stems = sepmod.separate(x, sr, MODEL_DIR, progress=prog(0.08 if clean else 0.0, span),
                                cancel=lambda: SEP["cancel"])
        SEP.update(step="Enregistrement des pistes", progress=0.95)
        folder = stems_folder(rec, dest)
        ext = FORMATS[fmt]["ext"]
        for src in sepmod.ORDER:
            encode(stems[src], sr, rec["path"], os.path.join(folder, sepmod.NAMES[src] + ext), fmt,
                   title=f"{rec['name']} ({sepmod.NAMES[src]})")
        STEMS.clear()
        STEMS[fid] = {"sr": sr, "stems": stems, "folder": folder}
        SEP["done"] = {"folder": folder, "stems": [{"key": k, "name": sepmod.NAMES[k]} for k in sepmod.ORDER]}
    except Exception as e:
        if e.__class__.__name__ == "Cancelled":
            SEP["error"] = "Séparation annulée"
        else:
            traceback.print_exc()
            SEP["error"] = str(e) or e.__class__.__name__
    finally:
        SEP.update(running=False, progress=1.0)


def mix_stems(fid, gains):
    data = STEMS[fid]
    y = None
    for src, arr in data["stems"].items():
        g = float(gains.get(src, 1.0))
        if g <= 0:
            continue
        y = arr * np.float32(g) if y is None else y + arr * np.float32(g)
    if y is None:
        y = np.zeros_like(next(iter(data["stems"].values())))
    return y


# ----------------------------------------------------------------------------------------------
# Preview WAV files
# ----------------------------------------------------------------------------------------------
def write_wav(path, y, sr):
    """16-bit WAV read by the page through Web Audio (listening only, so no dither)."""
    ch, n = y.shape
    pcm = np.empty((n, ch), dtype=np.int16)
    for c in range(ch):
        pcm[:, c] = np.clip(y[c] * 32767.0, -32768, 32767)
    with open(path, "wb") as fh:
        size = n * ch * 2
        fh.write(b"RIFF" + (36 + size).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
                 + (1).to_bytes(2, "little") + ch.to_bytes(2, "little") + int(sr).to_bytes(4, "little")
                 + (int(sr) * ch * 2).to_bytes(4, "little") + (ch * 2).to_bytes(2, "little")
                 + (16).to_bytes(2, "little") + b"data" + size.to_bytes(4, "little"))
        fh.write(pcm.tobytes())


def clean_previews(keep=9, protect=()):
    try:
        names = sorted((os.path.join(PREVIEW_DIR, n) for n in os.listdir(PREVIEW_DIR)
                        if n not in protect), key=os.path.getmtime)
        for p in names[:-keep]:
            os.remove(p)
    except OSError:
        pass


# ----------------------------------------------------------------------------------------------
# Local HTTP server (page and preview files)
# ----------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if not parts or parts[0] != TOKEN:
            return self._send(404)
        try:
            if len(parts) == 1:
                with open(os.path.join(BUNDLE, "ui.html"), "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if len(parts) == 3 and parts[1] == "p" and re.fullmatch(r"[\w.-]+\.wav", parts[2]):
                p = os.path.join(PREVIEW_DIR, parts[2])
                if os.path.isfile(p):
                    with open(p, "rb") as fh:
                        return self._send(200, fh.read(), "audio/wav")
            return self._send(404)
        except (ConnectionError, BrokenPipeError):
            pass

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        n = int(self.headers.get("Content-Length") or 0)
        if parts == [TOKEN, "ctl"]:  # remote control: status, rec_start, rec_stop
            body = json.loads(self.rfile.read(n) or b"{}")
            return self._send(200, json.dumps(remote_ctl(str(body.get("cmd") or "status"))).encode(),
                              "application/json")
        if parts != [TOKEN, "open"]:
            return self._send(404)
        paths = json.loads(self.rfile.read(n) or b"[]")
        self._send(200, b"ok")
        threading.Thread(target=push_paths, args=(paths,), daemon=True).start()


def remote_ctl(cmd):
    """Remote control (scripts, voice assistant). Recording goes through the page, so its window shows the level meter."""
    win = MAIN.get("win")
    if cmd in ("rec_start", "rec_stop") and win:
        if (cmd == "rec_start") != bool(REC.get("running")):
            win.evaluate_js("window.remoteCtl && window.remoteCtl(%s)" % json.dumps(cmd))
            for _ in range(30):
                time.sleep(0.2)
                if (cmd == "rec_start") == bool(REC.get("running")) or REC.get("error"):
                    break
    files = [{"name": FILES[i].get("name", ""), "seconds": round((FILES[i].get("info") or {}).get("duration") or 0)}
             for i in ORDER if i in FILES]
    return {"version": VERSION, "files": files,
            "job": {k: v for k, v in JOB.items() if k not in ("cancel",) and isinstance(v, (str, int, float, bool))},
            "recording": {k: REC.get(k) for k in ("running", "seconds", "clip", "error", "path")}}


def push_paths(paths):
    added = add_paths(paths)
    win = MAIN.get("win")
    if win and added:
        win.evaluate_js(f"window.filesAdded && window.filesAdded({json.dumps(added)})")
        try:
            win.restore()
            win.show()
        except Exception:
            pass


# ----------------------------------------------------------------------------------------------
# API for the page (window.pywebview.api.*)
# ----------------------------------------------------------------------------------------------
FILTER = "Fichiers audio (" + ";".join("*" + e for e in sorted(AUDIO_EXT)) + ")"


def _dialog(kind):
    import webview
    fd = getattr(webview, "FileDialog", None)
    if fd is not None:
        return getattr(fd, kind)
    return {"OPEN": webview.OPEN_DIALOG, "FOLDER": webview.FOLDER_DIALOG}[kind]


def jsonable(o):
    """numpy numbers and arrays into plain Python values: the page receives JSON only, and a
    value it cannot encode leaves the page waiting forever."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _safe(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return jsonable(fn(*a, **k))
        except Exception as e:
            traceback.print_exc()
            return {"error": str(e) or e.__class__.__name__}
    return wrap


class _SafeApi(type):
    """Every public method of the page API goes through _safe."""
    def __new__(mcs, name, bases, ns):
        for key, val in list(ns.items()):
            if callable(val) and not key.startswith("_") and not hasattr(val, "__wrapped__"):
                ns[key] = _safe(val)
        return super().__new__(mcs, name, bases, ns)


class Api(metaclass=_SafeApi):
    def version(self):
        return VERSION

    def setup(self):
        st = load_state()
        return {"version": VERSION, "presets": {k: v["label"] for k, v in dsp.PRESETS.items()},
                "styles": {k: v["label"] for k, v in dsp.MASTER_STYLES.items()},
                "eq_labels": dsp.EQ_LABELS,
                "formats": {k: v["label"] for k, v in FORMATS.items()}, "defaults": dsp.DEFAULTS,
                "prefs": st.get("prefs", {}), "ffmpeg": bool(ffmpeg_exe()),
                "user_presets": st.get("user_presets", {}),
                "files": [public(FILES[i]) for i in ORDER]}

    def save_prefs(self, prefs):
        st = load_state()
        st["prefs"] = prefs
        save_state(st)
        return True

    def pick_files(self):
        r = MAIN["win"].create_file_dialog(_dialog("OPEN"), allow_multiple=True,
                                           file_types=(FILTER, "Tous les fichiers (*.*)"))
        return add_paths(list(r or []))

    def pick_folder(self):
        r = MAIN["win"].create_file_dialog(_dialog("FOLDER"))
        return add_paths(list(r or []))

    def pick_dest(self):
        r = MAIN["win"].create_file_dialog(_dialog("FOLDER"))
        return (r[0] if isinstance(r, (list, tuple)) else r) if r else None

    def remove(self, fid):
        FILES.pop(fid, None)
        if fid in ORDER:
            ORDER.remove(fid)
        with AUDIO_LOCK:
            AUDIO.pop(fid, None)
        return True

    @_safe
    def open(self, fid):
        """Decodes a file and returns its waveform."""
        rec = FILES[fid]
        x, sr = audio(fid)
        mn, mx = dsp.peaks(x)
        return {"file": public(rec), "sr": sr, "channels": x.shape[0], "duration": x.shape[1] / sr,
                "lufs": rec.get("lufs"), "min": mn, "max": mx}

    @_safe
    def analyse(self, fid):
        a = analyse(fid)
        rec = FILES[fid]
        return {"settings": rec["settings"], "notes": a["notes"],
                "analysis": {k: v for k, v in rec["analysis"].items() if isinstance(v, (int, float, bool, type(None)))}}

    def set_settings(self, fid, settings, preset=None):
        rec = FILES.get(fid)
        if rec:
            rec["settings"] = dsp.settings_from(settings)
            rec["preset"] = preset
            rec["touched"] = True
        return True

    def preset(self, name):
        return dsp.settings_from(preset=name)

    def style(self, name):
        return dsp.style_settings(name)

    def apply_all(self, settings):
        for rec in FILES.values():
            rec["settings"] = dsp.settings_from(settings)
            rec["preset"] = None
            rec["touched"] = True
        return True

    @_safe
    def learn_noise(self, fid, t0, t1):
        rec = FILES[fid]
        x, sr = audio(fid)
        a, b = sorted((int(float(t0) * sr), int(float(t1) * sr)))
        a, b = max(0, a), min(x.shape[1], b)
        if (b - a) < sr * 0.3:
            return {"error": "Sélectionne au moins une demi-seconde de silence entre les morceaux ou au début du disque."}
        rec["profile"] = dsp.noise_print(x, sr, a, b)
        rec["profile_region"] = [a / sr, b / sr]
        return {"region": rec["profile_region"]}

    def forget_noise(self, fid):
        rec = FILES.get(fid)
        if rec:
            rec["profile"] = None
            rec["profile_region"] = None
        return True

    @_safe
    def preview(self, fid, t0, t1, settings):
        rec = FILES[fid]
        x, sr = audio(fid)
        a, b = sorted((int(float(t0) * sr), int(float(t1) * sr)))
        a, b = max(0, a), min(x.shape[1], b)
        if b - a < sr // 2:
            return {"error": "Sélection trop courte"}
        b = min(b, a + sr * 600)
        st = dsp.settings_from(settings)
        if st["denoise"]["on"] and rec["profile"] is None:
            rec["profile"] = dsp.noise_print(x, sr)
        x, sr = edited(fid, st)
        t = time.time()
        fs = fstats(fid) if needs_fstats(st) else None
        for other in FILES.values():
            if other is not rec:
                other.pop("prev_cache", None)
        cache = rec.setdefault("prev_cache", {})
        orig, final, removed, stats = dsp.preview(x, sr, st, a, b, rec["profile"], rec.get("lufs"), pool(), fs,
                                                  cache)
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        tag = secrets.token_hex(4)
        names = {}
        # same cleaning as last time: "original" and "removed" did not change, reuse their files
        old = cache.get("wav") or {}
        reuse = stats.pop("cached", False) and all(
            os.path.isfile(os.path.join(PREVIEW_DIR, old.get(k, ""))) for k in ("orig", "removed"))
        for key, y in (("orig", orig), ("final", final), ("removed", removed)):
            if reuse and key != "final":
                names[key] = old[key]
                continue
            names[key] = f"{key}_{tag}.wav"
            write_wav(os.path.join(PREVIEW_DIR, names[key]), y, sr)
        cache["wav"] = {k: names[k] for k in ("orig", "removed")}
        clean_previews(protect=set(names.values()))
        return {"urls": {k: f"/{TOKEN}/p/{v}" for k, v in names.items()}, "stats": stats,
                "start": a / sr, "end": b / sr, "seconds": time.time() - t}

    def export(self, ids, fmt, dest, auto):
        if JOB.get("running"):
            return {"error": "Un export est déjà en cours"}
        ids = [i for i in ids if i in FILES]
        if not ids:
            return {"error": "Aucun fichier à exporter"}
        if fmt not in FORMATS:
            fmt = "flac24"
        threading.Thread(target=export_job, args=(ids, fmt, dest or None, bool(auto)), daemon=True).start()
        return {"ok": True}

    # instrument separation ---------------------------------------------------------------------
    def separate(self, fid, fmt, dest, clean):
        if SEP.get("running"):
            return {"error": "Une séparation est déjà en cours"}
        if fid not in FILES:
            return {"error": "Fichier introuvable"}
        if fmt not in FORMATS:
            fmt = "flac24"
        threading.Thread(target=separate_job, args=(fid, fmt, dest or None, bool(clean)), daemon=True).start()
        return {"ok": True}

    def sep_job(self):
        return {k: v for k, v in SEP.items() if k != "cancel"}

    def sep_cancel(self):
        SEP["cancel"] = True
        return True

    def stems_of(self, fid):
        data = STEMS.get(fid)
        if not data:
            return None
        import separate as sepmod
        return {"folder": data["folder"], "stems": [{"key": k, "name": sepmod.NAMES[k]} for k in sepmod.ORDER]}

    @_safe
    def stem_view(self, fid, key, t0, t1, width, mode="wave", height=120):
        """Waveform peaks or spectrogram of one separated part, for the multitrack view."""
        data = STEMS[fid]
        sr = data["sr"]
        arr = data["stems"][key]
        a, b = max(0, int(float(t0) * sr)), min(arr.shape[1], int(float(t1) * sr))
        if mode == "spec":
            import base64
            img, fr = dsp.spectrogram(arr, sr, a / sr, b / sr, int(width), int(height))
            return {"w": img.shape[1], "h": img.shape[0], "fmin": fr[0], "fmax": fr[1], "t0": a / sr, "t1": b / sr,
                    "data": base64.b64encode(img.tobytes()).decode("ascii")}
        mn, mx = dsp.peaks(arr[:, a:b], max(50, min(6000, int(width))))
        return {"t0": a / sr, "t1": b / sr, "min": mn, "max": mx}

    @_safe
    def stems_preview(self, fid, t0, t1):
        data = STEMS[fid]
        sr = data["sr"]
        a, b = sorted((int(float(t0) * sr), int(float(t1) * sr)))
        n = next(iter(data["stems"].values())).shape[1]
        a, b = max(0, a), min(n, b, a + sr * 600)
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        tag = secrets.token_hex(4)
        urls = {}
        for src, arr in data["stems"].items():
            name = f"stem_{src}_{tag}.wav"
            write_wav(os.path.join(PREVIEW_DIR, name), np.clip(arr[:, a:b], -1, 1), sr)
            urls[src] = f"/{TOKEN}/p/{name}"
        clean_previews(keep=16)
        return {"urls": urls, "start": a / sr, "end": b / sr}

    @_safe
    def export_mix(self, fid, gains, fmt):
        rec = FILES[fid]
        data = STEMS[fid]
        if fmt not in FORMATS:
            fmt = "flac24"
        y = dsp.limit(mix_stems(fid, gains or {}), data["sr"], -1.0)
        ext = FORMATS[fmt]["ext"]
        base = os.path.join(data["folder"], f"{rec['name']} (remix)")
        out, i = base + ext, 2
        while os.path.exists(out):
            out = f"{base} {i}{ext}"
            i += 1
        encode(y, data["sr"], rec["path"], out, fmt, title=f"{rec['name']} (remix)")
        return {"out": out}

    @_safe
    def detect_tracks(self, fid, min_gap=1.5, sens=50, min_track=20):
        x, sr = audio(fid)
        return {"tracks": dsp.detect_tracks(x, sr, float(min_gap), float(sens), float(min_track)),
                "duration": x.shape[1] / sr}

    @_safe
    def split_tracks(self, fid, tracks):
        """Writes one lossless FLAC per song next to the source and adds them to the list,
        with the settings (and noise print) of the whole side."""
        rec = FILES[fid]
        x, sr = edited(fid, rec["settings"])
        folder = os.path.join(os.path.dirname(rec["path"]), rec["name"] + " - pistes")
        os.makedirs(folder, exist_ok=True)
        bad = '<>:"/\\|?*'
        paths = []
        for i, t in enumerate(tracks, 1):
            name = str(t.get("name") or f"Piste {i:02d}").strip()
            safe = "".join("_" if c in bad or ord(c) < 32 else c for c in name).strip(" .") or f"Piste {i:02d}"
            out = os.path.join(folder, f"{i:02d} - {safe}.flac")
            y = dsp.cut(x, sr, float(t["start"]), float(t["end"]))
            if y.shape[1] < sr:
                continue
            encode(y, sr, rec["path"], out, "flac24", title=name, meta={"track": f"{i}/{len(tracks)}"})
            paths.append(out)
        added = add_paths(paths)
        for a in added:
            r = FILES[a["id"]]
            r["settings"] = copy.deepcopy(rec["settings"])
            r["settings"]["spectral"] = {"on": True, "edits": []}
            r["preset"] = rec.get("preset")
            if rec.get("profile") is not None and r["info"] and r["info"]["sr"] == sr:
                r["profile"] = rec["profile"]
                r["profile_region"] = None
            a.update(public(r))
        return {"added": added, "folder": folder}

    # ---------- user presets
    def save_user_preset(self, name, settings):
        name = str(name).strip()[:40]
        if not name:
            return {"error": "Donne un nom au préréglage."}
        st = load_state()
        ups = st.setdefault("user_presets", {})
        ups[name] = dsp.settings_from(settings)
        save_state(st)
        return {"user_presets": ups}

    def delete_user_preset(self, name):
        st = load_state()
        st.setdefault("user_presets", {}).pop(str(name), None)
        save_state(st)
        return {"user_presets": st["user_presets"]}

    # ---------- reference track (match EQ)
    @_safe
    def reference_match(self, fid):
        r = MAIN["win"].create_file_dialog(_dialog("OPEN"), allow_multiple=False,
                                           file_types=(FILTER, "Tous les fichiers (*.*)"))
        path = (r[0] if isinstance(r, (list, tuple)) else r) if r else None
        if not path:
            return {"cancelled": True}
        info = probe(path)
        xr, srr = decode(path, info)
        ref = dsp.file_stats(xr, srr)
        lufs = dsp.loudness(xr, srr)
        bands = dsp.reference_bands(fstats(fid), ref)
        return {"bands": bands, "lufs": None if lufs is None else round(float(lufs), 1),
                "name": os.path.splitext(os.path.basename(path))[0]}

    # ---------- spectrogram and waveform zoom
    @_safe
    def spectrogram(self, fid, t0, t1, width, height, settings=None):
        import base64
        x, sr = edited(fid, settings) if settings else audio(fid)
        img, fr = dsp.spectrogram(x, sr, float(t0), float(t1), int(width), int(height))
        return {"w": img.shape[1], "h": img.shape[0], "fmin": fr[0], "fmax": fr[1],
                "t0": float(t0), "t1": float(t1), "data": base64.b64encode(img.tobytes()).decode("ascii")}

    def peaks(self, fid, t0, t1, points=1600):
        x, sr = audio(fid)
        a, b = max(0, int(float(t0) * sr)), min(x.shape[1], int(float(t1) * sr))
        mn, mx = dsp.peaks(x[:, a:b], int(points))
        return {"t0": a / sr, "t1": b / sr, "min": mn, "max": mx}

    # ---------- recording (turntable, cassette deck, line in)
    def rec_devices(self):
        import sounddevice as sd
        out = []
        try:
            default = sd.default.device[0]
            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"] > 0:
                    api_name = sd.query_hostapis(d["hostapi"])["name"]
                    if "WDM-KS" in api_name:
                        continue
                    out.append({"id": i, "name": f'{d["name"]} ({api_name})', "sr": int(d["default_samplerate"]),
                                "default": i == default})
        except Exception as e:
            return {"error": str(e), "devices": []}
        return {"devices": out}

    def rec_start(self, device, rate=48000):
        return recorder_start(int(device), int(rate))

    def rec_status(self):
        return {k: REC.get(k) for k in ("running", "seconds", "peak", "clip", "error", "path")}

    def rec_stop(self, keep=True):
        return recorder_stop(bool(keep))

    def job(self):
        return {k: v for k, v in JOB.items() if k not in ("cancel",)}

    def cancel(self):
        JOB["cancel"] = True
        return True

    def reveal(self, path):
        if path and os.path.exists(path):
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        return True


REC = {"running": False}


def recorder_start(device, rate):
    import sounddevice as sd
    import queue
    if REC.get("running"):
        return {"error": "Un enregistrement est déjà en cours."}
    folder = os.path.join(os.path.expanduser("~"), "Music", "Atelier Audio", "Enregistrements")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "Enregistrement " + time.strftime("%Y-%m-%d %H-%M-%S") + ".wav")
    q = queue.Queue()
    REC.clear()
    REC.update(running=True, seconds=0.0, peak=-90.0, clip=False, error=None, path=path, q=q, rate=rate)

    def cb(indata, frames, t, status):
        q.put(indata.copy())

    try:
        info = sd.query_devices(device)
        ch = 2 if info["max_input_channels"] >= 2 else 1
        stream = sd.InputStream(device=device, channels=ch, samplerate=rate, dtype="float32", callback=cb,
                                blocksize=2048)
        stream.start()
    except Exception as e:
        REC.update(running=False, error=f"Entrée impossible à ouvrir: {e}")
        return {"error": REC["error"]}
    REC["stream"] = stream

    def writer():
        import wave
        total = 0
        try:
            with wave.open(path, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(3)
                w.setframerate(rate)
                while REC.get("running") or not q.empty():
                    try:
                        blk = q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if blk.shape[1] == 1:
                        blk = np.repeat(blk, 2, axis=1)
                    pk = float(np.max(np.abs(blk))) if blk.size else 0.0
                    REC["peak"] = max(20 * np.log10(max(pk, 1e-9)), REC["peak"] - 1.5)
                    if pk >= 0.999:
                        REC["clip"] = True
                    v = np.clip(blk, -1, 1 - 2 ** -23)
                    i = (v * 8388608.0).astype(np.int32).reshape(-1)
                    b = np.empty((i.size, 3), dtype=np.uint8)
                    b[:, 0] = i & 255
                    b[:, 1] = (i >> 8) & 255
                    b[:, 2] = (i >> 16) & 255
                    w.writeframes(b.tobytes())
                    total += blk.shape[0]
                    REC["seconds"] = total / rate
        except Exception as e:
            REC["error"] = str(e)
        REC["written"] = True

    th = threading.Thread(target=writer, daemon=True)
    REC["thread"] = th
    th.start()
    return {"ok": True, "path": path}


def recorder_stop(keep):
    if not REC.get("running"):
        return {"error": "Aucun enregistrement en cours."}
    try:
        REC["stream"].stop()
        REC["stream"].close()
    except Exception:
        pass
    REC["running"] = False
    th = REC.get("thread")
    if th:
        th.join(timeout=10)
    path = REC.get("path")
    if not keep or REC.get("seconds", 0) < 1:
        try:
            os.remove(path)
        except OSError:
            pass
        return {"added": []}
    added = add_paths([path])
    return {"added": added, "path": path, "seconds": REC.get("seconds")}


def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_state(st):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


def on_drop(e):
    try:
        files = e.get("dataTransfer", {}).get("files", [])
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
    except Exception:
        paths = []
    if paths:
        threading.Thread(target=push_paths, args=(paths,), daemon=True).start()


def bind(win):
    try:
        from webview.dom import DOMEventHandler
        win.dom.document.events.dragover += DOMEventHandler(lambda e: None, True, True)
        win.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
    except Exception:
        pass
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        time.sleep(0.8)
        push_paths(args)


def forward_to_running(paths):
    """Single instance: hand the files to an already open window. True if it took them."""
    try:
        with open(INSTANCE_FILE, encoding="utf-8") as fh:
            inst = json.load(fh)
        req = urllib.request.Request(f"http://127.0.0.1:{inst['port']}/{inst['token']}/open",
                                     data=json.dumps([os.path.abspath(p) for p in paths]).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def selftest(paths):
    """AtelierAudio.exe --selftest <file>: restores 10 s and separates 15 s, writes selftest.json.
    Checks a built exe without opening the window."""
    res = {"version": VERSION}
    try:
        fid = add_paths(paths)[0]["id"]
        x, sr = audio(fid)
        x = x[:, :sr * 15]
        y, st = dsp.process(x[:, :sr * 10], sr, dsp.settings_from(preset="vinyle"), pool=pool())
        res["restore"] = st
        full = dsp.settings_from({"deess": {"on": True}, "edges": {"on": True, "fade_out": 1.0},
                                  "spectral": {"on": True, "edits": [{"t0": 1, "t1": 2, "f0": 1000, "f1": 3000}]}})
        xe, _ = edited(fid, full)
        y2, st2 = dsp.process(xe[:, :sr * 5], sr, full, pool=pool())
        res["new_modules"] = {"lufs": st2.get("lufs_after"), "seconds": round(y2.shape[1] / sr, 2)}
        img, _ = dsp.spectrogram(x, sr, width=400, height=64)
        res["spectrogram"] = list(img.shape)
        res["inputs"] = len(Api().rec_devices().get("devices", []))
        import separate as sepmod
        t = time.time()
        stems = sepmod.separate(x, sr, MODEL_DIR)
        res["separate"] = {k: list(v.shape) for k, v in stems.items()}
        res["separate_seconds"] = round(time.time() - t, 1)
        res["ok"] = True
    except Exception as e:
        res["ok"] = False
        res["error"] = traceback.format_exc()
    with open(os.path.join(DATA_DIR, "selftest.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    if MAIN.get("pool"):
        MAIN["pool"].shutdown(wait=False, cancel_futures=True)


def main():
    import webview
    os.makedirs(DATA_DIR, exist_ok=True)
    if "--selftest" in sys.argv:
        return selftest([a for a in sys.argv[1:] if not a.startswith("--")])
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if forward_to_running(args):
        return
    shutil.rmtree(PREVIEW_DIR, ignore_errors=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=pool, daemon=True).start()
    with open(INSTANCE_FILE, "w", encoding="utf-8") as fh:
        json.dump({"port": port, "token": TOKEN, "pid": os.getpid()}, fh)
    MAIN["win"] = webview.create_window(APP, f"http://127.0.0.1:{port}/{TOKEN}/", js_api=Api(),
                                        width=1360, height=880, min_size=(980, 640),
                                        background_color="#0b0c10", text_select=False)
    webview.start(bind, MAIN["win"], private_mode=False, storage_path=os.path.join(DATA_DIR, "navigateur"))
    JOB["cancel"] = True
    SEP["cancel"] = True
    if MAIN.get("pool"):
        MAIN["pool"].shutdown(wait=False, cancel_futures=True)
    try:
        os.remove(INSTANCE_FILE)
    except OSError:
        pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
