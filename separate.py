"""Instrument separation for Atelier Audio: vocals, drums, bass, other (Demucs htdemucs, CPU).

Imported only when the user asks for a separation: torch is heavy, and the restoration worker
processes must not load it.

The track is cut in 30 s pieces with a 2 s crossfade, so the job can report its progress and be
cancelled between pieces. The model (about 80 MB) is downloaded on first use into the app data
folder.
"""
import os

import numpy as np
from scipy import signal

NAMES = {"vocals": "Voix", "drums": "Batterie", "bass": "Basse", "other": "Autres instruments"}
ORDER = ["vocals", "drums", "bass", "other"]
MODEL_SR = 44100
PIECE = 30
FADE = 2

_MODEL = {}


class Cancelled(Exception):
    pass


def model_ready(model_dir):
    ck = os.path.join(model_dir, "hub", "checkpoints")
    return os.path.isdir(ck) and any(n.endswith(".th") for n in os.listdir(ck))


def load_model(model_dir):
    if "m" not in _MODEL:
        os.makedirs(model_dir, exist_ok=True)
        os.environ["TORCH_HOME"] = model_dir
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        from demucs.pretrained import get_model
        m = get_model("htdemucs")
        m.eval()
        _MODEL["m"] = m
    return _MODEL["m"]


def separate(x, sr, model_dir, progress=None, cancel=None):
    """x float32 (ch, n) at sr. Returns {source: float32 (ch, n) at sr}, same channel count as x."""
    import torch
    from demucs.apply import apply_model
    if progress:
        progress(0.0, "Préparation de l'IA")
    model = load_model(model_dir)
    ch, n = x.shape
    mix = x if ch == 2 else np.repeat(x[:1], 2, axis=0)
    if sr != MODEL_SR:
        g = np.gcd(int(sr), MODEL_SR)
        mix = signal.resample_poly(mix, MODEL_SR // g, int(sr) // g, axis=1).astype(np.float32)
    m = mix.shape[1]
    ref = mix.mean(axis=0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    norm = (mix - mean) / std

    piece, fade = PIECE * MODEL_SR, FADE * MODEL_SR
    starts = list(range(0, max(1, m - fade), piece)) if m > piece else [0]
    out = np.zeros((len(model.sources), 2, m), dtype=np.float32)
    weight = np.zeros(m, dtype=np.float32)
    for i, s in enumerate(starts):
        if cancel and cancel():
            raise Cancelled()
        a, b = max(0, s - fade), min(m, s + piece + fade)
        with torch.no_grad():
            est = apply_model(model, torch.from_numpy(np.ascontiguousarray(norm[:, a:b]))[None],
                              shifts=1, split=True, overlap=0.25, progress=False)[0].numpy()
        w = np.ones(b - a, dtype=np.float32)
        if a > 0:
            w[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        if b < m:
            w[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
        out[:, :, a:b] += est * w
        weight[a:b] += w
        if progress:
            progress((i + 1) / len(starts), "Séparation")
    out /= np.maximum(weight, 1e-6)
    out = out * std + mean / len(model.sources)

    res = {}
    for k, name in enumerate(model.sources):
        y = out[k]
        if sr != MODEL_SR:
            g = np.gcd(int(sr), MODEL_SR)
            y = signal.resample_poly(y, int(sr) // g, MODEL_SR // g, axis=1)
        y = y[:, :n] if y.shape[1] >= n else np.pad(y, ((0, 0), (0, n - y.shape[1])))
        if ch == 1:
            y = y.mean(axis=0, keepdims=True)
        res[name] = y.astype(np.float32)
    return res
