"""Restoration and mastering engine of Atelier Audio (CPU only: numpy + scipy).

Audio is handled as a float array shaped (channels, samples), values in [-1, 1].
Long files are processed in chunks with a padded context, so memory stays low and
every module sees enough signal around each chunk edge.

Modules, in processing order:
    declip     rebuilds samples flattened by clipping (AR interpolation)
    declick    removes clicks and pops (AR residual detection + LSAR interpolation)
    decrackle  same algorithm, lower threshold, very short gaps (vinyl surface crackle)
    rumble     zero-phase high-pass (turntable rumble, DC offset)
    hum        notches on 50 or 60 Hz and harmonics
    denoise    spectral noise reduction with a learned noise print (hiss, surface noise)
    eq         bass / presence / air shelves
    width      stereo width (0 = mono, which also lowers vinyl noise on mono records)
Then, on the whole file: loudness normalisation (ITU BS.1770) and a peak limiter.
"""
import copy

import numpy as np
from scipy import linalg, signal
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter, uniform_filter1d

DEFAULTS = {
    "declip": {"on": False},
    "declick": {"on": True, "force": 50},
    "decrackle": {"on": True, "force": 40},
    "rumble": {"on": True, "freq": 25},
    "hum": {"on": False, "base": 50, "harmonics": 4},
    "denoise": {"on": True, "force": 40, "souffle": 30},
    "eq": {"on": False, "bands": [0.0] * 31},
    "tonal": {"on": False, "style": "poprock", "force": 50},
    "comp": {"on": False, "force": 40},
    "exciter": {"on": False, "amount": 20},
    "clarity": {"on": False, "amount": 50},
    "width": {"on": False, "value": 100, "bassmono": False},
    "loudness": {"on": True, "target": -14.0, "ceiling": -1.0},
    "deess": {"on": False, "amount": 40},
    "edges": {"on": False, "trim": True, "fade_in": 0.0, "fade_out": 0.0},
    "spectral": {"on": True, "edits": []},
}

# Mastering styles: tonal target (bass bump in dB under ~90 Hz, slope in dB per octave of the
# long term spectrum), multiband compression, exciter and loudness.
# Each style has its own character curve (dB at given frequencies, applied on top of a light
# correction towards a neutral balance), its dynamics, stereo width and loudness.
MASTER_STYLES = {
    "hiphop": {"label": "Hip-hop / Trap",
               "curve": [(35, 5.5), (60, 5.0), (120, 2.0), (300, -1.5), (600, -2.0), (1500, 0.0),
                         (3500, 1.5), (8000, 0.5), (14000, 1.0)],
               "comp": 70, "punch": True, "exciter": 20, "width": 100, "target": -9.0, "bassmono": True,
               "clarity": 45},
    "rapfr": {"label": "Rap français",
              "curve": [(35, 3.5), (70, 3.5), (150, 1.0), (350, -2.0), (800, -0.5), (2500, 2.5), (4500, 2.5),
                        (9000, 1.0), (14000, 1.5)],
              "comp": 70, "punch": True, "exciter": 20, "width": 100, "target": -8.5, "bassmono": True,
              "clarity": 60},
    "shatta": {"label": "Shatta / Dancehall",
               "curve": [(35, 6.0), (60, 5.0), (120, 1.0), (300, -2.0), (800, -1.0), (2500, 1.5), (5000, 2.5),
                         (10000, 3.0), (15000, 2.0)],
               "comp": 75, "punch": True, "exciter": 30, "width": 110, "target": -8.0, "bassmono": True,
               "clarity": 45},
    "rnb": {"label": "RnB",
            "curve": [(40, 3.5), (80, 3.0), (200, 1.0), (500, -1.0), (1500, 0.0), (3500, 1.0), (8000, 1.5),
                      (14000, 2.5)],
            "comp": 50, "punch": False, "exciter": 20, "width": 115, "target": -10.0, "bassmono": True,
            "clarity": 50},
    "electro": {"label": "Électro / House",
                "curve": [(35, 4.5), (60, 4.0), (120, 1.5), (400, -1.5), (1000, -1.5), (3000, 0.5),
                          (7000, 3.0), (12000, 4.5), (16000, 4.5)],
                "comp": 75, "punch": False, "exciter": 40, "width": 125, "target": -8.0, "bassmono": True,
                "clarity": 35},
    "funk": {"label": "Funk / Soul",
             "curve": [(40, 0.5), (90, 3.5), (180, 3.0), (400, 0.5), (900, 0.5), (1800, 2.0), (3200, 3.0),
                       (6000, 1.5), (12000, 0.0)],
             "comp": 55, "punch": True, "exciter": 25, "width": 105, "target": -10.0, "bassmono": True,
             "clarity": 45},
    "poprock": {"label": "Pop / Rock",
                "curve": [(40, 0.0), (100, 1.5), (300, -1.0), (800, -0.5), (2000, 1.5), (4000, 3.0),
                          (8000, 2.5), (14000, 2.5)],
                "comp": 55, "punch": False, "exciter": 30, "width": 112, "target": -9.5, "bassmono": True,
                "clarity": 50},
    "acoustique": {"label": "Acoustique / Vinyle",
                   "curve": [(40, -1.5), (100, 0.0), (250, 1.5), (700, 0.5), (2000, 0.0), (5000, 1.0),
                             (10000, 2.5), (16000, 2.0)],
                   "comp": 20, "punch": True, "exciter": 10, "width": 100, "target": -14.0, "bassmono": False,
                   "clarity": 30},
}


# 31 band third-octave graphic equalizer (ISO 266 centres), like pro hardware graphic EQs
EQ_FREQS = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
            1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000]
EQ_LABELS = ["20", "25", "31", "40", "50", "63", "80", "100", "125", "160", "200", "250", "315", "400",
             "500", "630", "800", "1k", "1k2", "1k6", "2k", "2k5", "3k1", "4k", "5k", "6k3", "8k", "10k",
             "12k", "16k", "20k"]
_EQ10_FREQS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def eq_bands(bands):
    """Band gains on the 31 EQ_FREQS; older 10 band settings are carried over along their curve."""
    b = [float(v) for v in (bands or [])]
    if len(b) == 10:
        v = np.interp(np.log2(EQ_FREQS), np.log2(_EQ10_FREQS), b)
        return [float(round(x * 2) / 2) for x in v]
    return (b + [0.0] * len(EQ_FREQS))[:len(EQ_FREQS)]


def style_bands(name):
    """The style's character curve read at the 10 equalizer frequencies (0.5 dB steps)."""
    fpts, dbs = zip(*MASTER_STYLES[name]["curve"])
    v = np.interp(np.log2(EQ_FREQS), np.log2(fpts), dbs)
    return [float(round(x * 2) / 2) for x in v]


def style_settings(name):
    """Partial settings that a mastering style button applies."""
    sty = MASTER_STYLES[name]
    return {"tonal": {"on": True, "style": name, "force": 40},
            "eq": {"on": True, "bands": style_bands(name)},
            "comp": {"on": True, "force": sty["comp"], "punch": sty["punch"]},
            "exciter": {"on": sty["exciter"] > 0, "amount": sty["exciter"]},
            "clarity": {"on": True, "amount": sty.get("clarity", 40)},
            "width": {"on": True, "value": sty["width"], "bassmono": sty["bassmono"]},
            "loudness": {"on": True, "target": sty["target"]}}

PRESETS = {
    "volume": {
        "label": "Volume seulement",
        "declick": {"on": False}, "decrackle": {"on": False}, "rumble": {"on": False},
        "denoise": {"on": False}, "loudness": {"on": True, "target": -11.0},
        "clarity": {"on": True, "amount": 40},
    },
    "vinyle": {
        "label": "Vinyle en bon état",
        "declick": {"on": True, "force": 45}, "decrackle": {"on": True, "force": 35},
        "rumble": {"on": True, "freq": 22}, "denoise": {"on": True, "force": 30, "souffle": 20},
    },
    "vinyle_abime": {
        "label": "Vinyle abîmé",
        "declick": {"on": True, "force": 75}, "decrackle": {"on": True, "force": 65},
        "rumble": {"on": True, "freq": 30}, "denoise": {"on": True, "force": 55, "souffle": 40},
    },
    "78tours": {
        "label": "78 tours / très vieux disque",
        "declick": {"on": True, "force": 85}, "decrackle": {"on": True, "force": 75},
        "rumble": {"on": True, "freq": 50}, "denoise": {"on": True, "force": 70, "souffle": 70},
        "width": {"on": True, "value": 0},
        "eq": {"on": True, "bands": [0, 0, 0, 0, 0.5, 1.0, 1.5, 0, -2.0, -3.0]},
    },
    "cassette": {
        "label": "Cassette",
        "declick": {"on": False, "force": 30}, "decrackle": {"on": False, "force": 20},
        "rumble": {"on": True, "freq": 20}, "denoise": {"on": True, "force": 45, "souffle": 70},
        "eq": {"on": True, "bands": [0, 0, 0, 0, 0, 0, 0.5, 0.5, 1.5, 2.0]},
    },
    "numerique": {
        "label": "Musique numérique (mastering seul)",
        "declick": {"on": False, "force": 50}, "decrackle": {"on": False, "force": 40},
        "rumble": {"on": True, "freq": 18}, "denoise": {"on": False, "force": 20, "souffle": 0},
        "eq": {"on": True, "bands": [1.0, 1.0, 0.5, 0, 0, 0, 0.5, 0.5, 1.0, 1.0]},
    },
}

CHUNK_SECONDS = 20
PAD_SECONDS = 1.0


class Cancelled(Exception):
    pass


def settings_from(partial=None, preset=None):
    """Full settings dict: defaults, then a preset, then explicit values."""
    s = copy.deepcopy(DEFAULTS)
    for src in (PRESETS.get(preset) if preset else None, partial):
        for key, val in (src or {}).items():
            if key in s and isinstance(val, dict):
                s[key].update(val)
    s["eq"]["bands"] = eq_bands(s["eq"].get("bands"))
    return s


# ----------------------------------------------------------------------------------------------
# AR model helpers (clicks, crackle, clipping)
# ----------------------------------------------------------------------------------------------
def _ar_order(sr):
    return int(min(64, max(16, round(32 * sr / 44100))))


_HANN = {}


def _hann(n):
    w = _HANN.get(n)
    if w is None:
        if len(_HANN) > 64:
            _HANN.clear()
        w = _HANN[n] = np.hanning(n)
    return w


def _lpc(seg, p):
    """AR coefficients a (a[0] = 1) so that e[t] = sum a_k x[t-k] is the prediction error."""
    n = len(seg)
    a = np.zeros(p + 1)
    a[0] = 1.0
    if n <= p * 2:
        return a
    w = seg * _hann(n)
    # only p + 1 lags are needed: direct dot products are much cheaper than a full FFT
    r = np.array([w[k:] @ w[:n - k] for k in range(p + 1)])
    if r[0] < 1e-14:
        return a
    r[0] *= 1.0 + 1e-6
    try:
        a[1:] = linalg.solve_toeplitz(r[:p], -r[1:p + 1])
    except (linalg.LinAlgError, ValueError):
        pass
    if not np.all(np.isfinite(a)):
        a[:] = 0.0
        a[0] = 1.0
    return a


def _runs(mask):
    m = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _lsar(xc, s, e, a):
    """Least squares AR interpolation of xc[s:e] in place. Returns False when not possible."""
    p = len(a) - 1
    lo, hi = s - p, e + p
    if lo < 0 or hi > len(xc):
        return False
    g = e - s
    n = hi - lo
    rows = n - p
    mat = np.zeros((rows, n))
    r = np.arange(rows)[:, None]
    mat[r, r + np.arange(p + 1)] = a[::-1]
    au = mat[:, p:p + g]
    seg = xc[lo:hi]
    known = np.concatenate((mat[:, :p], mat[:, p + g:]), axis=1)
    xk = np.concatenate((seg[:p], seg[p + g:]))
    m = au.T @ au
    m[np.diag_indices(g)] += 1e-9
    try:
        xu = linalg.solve(m, -(au.T @ (known @ xk)), assume_a="pos")
    except (linalg.LinAlgError, ValueError):
        return False
    if not np.all(np.isfinite(xu)):
        return False
    xc[s:e] = xu
    return True


def _residual(xc, sr, p):
    """AR prediction error of a whole channel, AR model refitted every 50 ms."""
    n = len(xc)
    blk = max(512, int(sr * 0.05))
    e = np.zeros(n)
    for b0 in range(0, n, blk):
        b1 = min(n, b0 + blk)
        a = _lpc(xc[max(0, b0 - blk // 2):min(n, b1 + blk // 2)], p)
        s0 = max(0, b0 - p)
        e[b0:b1] = signal.lfilter(a, [1.0], xc[s0:b1])[b0 - s0:]
    return e


def detect_impulses(xc, sr, k, max_gap_ms, p=None):
    """Start/end indices of impulsive defects in one channel."""
    p = p or _ar_order(sr)
    n = len(xc)
    if n < p * 8:
        return np.zeros(0, int), np.zeros(0, int)
    env = np.abs(_residual(xc, sr, p))
    w = max(64, int(sr * 0.02))
    nb = -(-n // w)
    padded = np.pad(env, (0, nb * w - n), mode="edge").reshape(nb, w)
    med = median_filter(np.median(padded, axis=1), size=5, mode="nearest")
    sigma = np.repeat(np.maximum(med / 0.6745, 2e-6), w)[:n]
    starts, ends = _runs(env > k * sigma)
    if not len(starts):
        return starts, ends
    starts = np.maximum(starts - 2, p)
    ends = np.minimum(ends + max(3, p // 8), n - p)
    keep = ends > starts
    starts, ends = starts[keep], ends[keep]
    # merge defects too close to keep clean context between them
    ms, me = [starts[0]], [ends[0]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - me[-1] < p // 2:
            me[-1] = max(me[-1], e)
        else:
            ms.append(s)
            me.append(e)
    starts, ends = np.array(ms), np.array(me)
    max_gap = max(4, int(sr * max_gap_ms / 1000))
    keep = (ends - starts) <= max_gap
    return starts[keep], ends[keep]


def repair_impulses(xc, sr, starts, ends, p=None, keep=None):
    """Rebuilds every listed gap, left to right, AR model taken from the clean past.
    Returns how many were rebuilt (only those starting inside keep=(lo, hi) when given)."""
    p = p or _ar_order(sr)
    look = max(p * 12, int(sr * 0.03))
    fixed = 0
    for s, e in zip(starts, ends):
        a = _lpc(xc[max(0, s - look):s], p) if s > p * 4 else _lpc(xc[s:min(len(xc), e + look)], p)
        if _lsar(xc, int(s), int(e), a) and (keep is None or keep[0] <= s < keep[1]):
            fixed += 1
    return fixed


def declick(x, sr, force, crackle=False, keep=None):
    """Returns the number of repaired defects (summed on channels). Works in place."""
    f = float(force) / 100.0
    if crackle:
        k, gap = 7.0 - 3.3 * f, 0.6
    else:
        k, gap = 12.0 - 7.0 * f, 1.5 + 2.5 * f
    total = 0
    for c in range(x.shape[0]):
        s, e = detect_impulses(x[c], sr, k, gap)
        total += repair_impulses(x[c], sr, s, e, keep=keep)
    return total


def clip_level(x):
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return peak * 0.995 if peak > 0.3 else None


def declip(x, sr, level=None, keep=None):
    """Rebuilds clipped runs (3 samples or more at the clip level). Works in place."""
    level = level or clip_level(x)
    if not level:
        return 0
    p = _ar_order(sr)
    max_gap = int(sr * 0.004)
    total = 0
    for c in range(x.shape[0]):
        xc = x[c]
        starts, ends = _runs(np.abs(xc) >= level)
        keep = ((ends - starts) >= 3) & ((ends - starts) <= max_gap) & (starts > p * 4) & (ends < len(xc) - p)
        for s, e in zip(starts[keep], ends[keep]):
            sign = np.sign(xc[s:e])
            a = _lpc(np.concatenate((xc[max(0, s - p * 12):s], xc[e:e + p * 12])), p)
            if _lsar(xc, int(s), int(e), a):
                xc[s:e] = sign * np.maximum(np.abs(xc[s:e]), level)
                total += int(keep is None or keep[0] <= s < keep[1])
    return total


def count_clipping(x):
    level = clip_level(x)
    if not level:
        return 0
    total = 0
    for c in range(x.shape[0]):
        s, e = _runs(np.abs(x[c]) >= level)
        total += int(np.sum((e - s) >= 3))
    return total


# ----------------------------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------------------------
def rumble(x, sr, freq):
    sos = signal.butter(4, float(freq), "highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def hum(x, sr, base, harmonics):
    for h in range(1, int(harmonics) + 1):
        f0 = float(base) * h
        if f0 >= sr / 2 - 100:
            break
        b, a = signal.iirnotch(f0, 30.0 + 5 * h, fs=sr)
        x = signal.filtfilt(b, a, x, axis=-1)
    return x


def _biquad(kind, f0, gain_db, q, sr):
    """RBJ cookbook biquad as one sos row."""
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * a_, -2 * cw, 1 - alpha * a_]
        a = [1 + alpha / a_, -2 * cw, 1 - alpha / a_]
    elif kind == "low":
        sq = 2 * np.sqrt(a_) * alpha
        b = [a_ * ((a_ + 1) - (a_ - 1) * cw + sq), 2 * a_ * ((a_ - 1) - (a_ + 1) * cw),
             a_ * ((a_ + 1) - (a_ - 1) * cw - sq)]
        a = [(a_ + 1) + (a_ - 1) * cw + sq, -2 * ((a_ - 1) + (a_ + 1) * cw), (a_ + 1) + (a_ - 1) * cw - sq]
    elif kind == "high":
        sq = 2 * np.sqrt(a_) * alpha
        b = [a_ * ((a_ + 1) + (a_ - 1) * cw + sq), -2 * a_ * ((a_ - 1) + (a_ + 1) * cw),
             a_ * ((a_ + 1) + (a_ - 1) * cw - sq)]
        a = [(a_ + 1) - (a_ - 1) * cw + sq, 2 * ((a_ - 1) - (a_ + 1) * cw), (a_ + 1) - (a_ - 1) * cw - sq]
    else:  # high-pass
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    return np.concatenate((np.array(b) / a[0], np.array(a) / a[0]))


def eq(x, sr, bass, presence, air):
    rows = []
    if abs(bass) > 0.05:
        rows.append(_biquad("low", 100.0, float(bass), 0.707, sr))
    if abs(presence) > 0.05:
        rows.append(_biquad("peak", 3000.0, float(presence), 0.9, sr))
    if abs(air) > 0.05 and sr > 24000:
        rows.append(_biquad("high", 10000.0, float(air), 0.707, sr))
    if not rows:
        return x
    return signal.sosfilt(np.array(rows), x, axis=-1)


def width(x, value):
    if x.shape[0] != 2:
        return x
    w = float(value) / 100.0
    mid = (x[0] + x[1]) * 0.5
    side = (x[0] - x[1]) * 0.5 * w
    return np.stack((mid + side, mid - side))


# ----------------------------------------------------------------------------------------------
# Spectral noise reduction
# ----------------------------------------------------------------------------------------------
def _stft_params(sr):
    nfft = int(2 ** round(np.log2(sr * 0.093)))
    return nfft, nfft // 4


def _stft(xc, sr):
    nfft, hop = _stft_params(sr)
    return signal.stft(xc, fs=sr, window="hann", nperseg=nfft, noverlap=nfft - hop)[2]


def noise_print(x, sr, start=None, end=None):
    """Mean noise power per frequency bin.

    With a region (a silent groove, the lead-in of a record): its average spectrum.
    Without: the quietest moments of the whole file (10th percentile of each bin in
    10 s windows spread over the file, keeping the quietest window per bin).
    """
    nfft, _ = _stft_params(sr)
    mono = x.mean(axis=0)
    if start is not None and end is not None and end - start > nfft * 2:
        p = np.abs(_stft(mono[int(start):int(end)].astype(np.float64), sr)) ** 2
        prof = p[:, 1:-1].mean(axis=1) if p.shape[1] > 2 else p.mean(axis=1)
        return median_filter(prof, size=3, mode="nearest")
    win = int(sr * 10)
    n = len(mono)
    count = max(1, min(16, n // win))
    starts = np.linspace(0, max(0, n - win), count).astype(int)
    lows = []
    for s in starts:
        p = np.abs(_stft(mono[s:s + win].astype(np.float64), sr)) ** 2
        if p.shape[1] > 4:
            lows.append(np.percentile(p[:, 2:-2], 10, axis=1))
    if not lows:
        return np.full(nfft // 2 + 1, 1e-12)
    # 10th percentile of exponential power = 0.105 x mean
    prof = np.min(np.array(lows), axis=0) / 0.105
    return median_filter(prof, size=9, mode="nearest")


def denoise(x, sr, profile, force, souffle):
    nfft, hop = _stft_params(sr)
    if profile is None or len(profile) != nfft // 2 + 1:
        profile = noise_print(x, sr)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    k = float(force) / 100.0
    hiss = float(souffle) / 100.0
    alpha = (1.0 + 2.5 * k) * (1.0 + 1.5 * hiss * np.clip((f - 2000.0) / 6000.0, 0.0, 1.0))
    floor = 10 ** (-(6.0 + 18.0 * k) / 20.0)
    noise = (alpha * profile)[:, None]
    out = np.empty_like(x)
    n = x.shape[1]
    for c in range(x.shape[0]):
        z = _stft(x[c], sr)
        p = uniform_filter1d(z.real ** 2 + z.imag ** 2, 3, axis=1)
        g = np.sqrt(np.clip(1.0 - noise / np.maximum(p, 1e-20), 0.0, 1.0))
        g = uniform_filter(np.maximum(g, floor), size=(3, 3))
        y = signal.istft(z * g, fs=sr, window="hann", nperseg=nfft, noverlap=nfft - hop)[1]
        out[c] = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return out


# ----------------------------------------------------------------------------------------------
# Loudness (ITU-R BS.1770-4) and limiter
# ----------------------------------------------------------------------------------------------
def _kweight(sr):
    return np.array([_biquad("high", 1500.0, 4.0, 1 / np.sqrt(2), sr),
                     _biquad("hp", 38.0, 0.0, 0.5, sr)])


def loudness(x, sr):
    """Integrated loudness in LUFS (None when the file is silent)."""
    sos = _kweight(sr)
    hop = int(sr * 0.1)
    n = (x.shape[1] // hop) * hop
    if n < hop * 4:
        return None
    step = hop * 100

    def channel(c):
        zc = np.zeros(n // hop)
        zi = np.zeros((sos.shape[0], 2))
        for a in range(0, n, step):
            b = min(n, a + step)
            y, zi = signal.sosfilt(sos, x[c, a:b].astype(np.float64), zi=zi)
            zc[a // hop:b // hop] = (y * y).reshape(-1, hop).sum(axis=1)
        return zc
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, x.shape[0])) as ex:
        z = sum(ex.map(channel, range(x.shape[0])))
    blocks = np.convolve(z, np.ones(4), "valid") / (4 * hop)
    blocks = blocks[blocks > 0]
    lk = -0.691 + 10 * np.log10(blocks)
    gated = blocks[lk > -70]
    if not len(gated):
        return None
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    gated = blocks[lk > max(-70, rel)]
    return float(-0.691 + 10 * np.log10(gated.mean()))


def _frac_taps():
    """16 tap windowed sinc interpolators for the points at +0.25, +0.5 and +0.75 sample."""
    m = np.arange(-7, 9)
    taps = []
    for d in (0.25, 0.5, 0.75):
        k = m - d
        w = np.i0(6.0 * np.sqrt(np.clip(1 - (k / 8.5) ** 2, 0, 1))) / np.i0(6.0)
        h = np.sinc(k) * w
        taps.append((h / h.sum())[::-1].copy())
    return taps


_FRAC = _frac_taps()


def true_peak(x):
    """Peak per sample including the inter-sample peaks of a 4x oversampled signal, float32 (n,)."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.ndimage import correlate1d
    chans = [np.ascontiguousarray(x[c], dtype=np.float32) for c in range(x.shape[0])]

    def one(args):
        xc, h = args
        return np.abs(correlate1d(xc, h[::-1].astype(np.float32), mode="constant", origin=-1))
    out = np.max(np.abs(x), axis=0).astype(np.float32)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for y in ex.map(one, [(xc, h) for xc in chans for h in _FRAC]):
            np.maximum(out, y, out=out)
    return out


def limit(x, sr, ceiling_db, peak=None):
    """Look-ahead true peak limiter, zero latency (offline). Works on float32 too.
    peak: true_peak(x) when the caller already has it (it scales with the gain)."""
    c = 10 ** (float(ceiling_db) / 20)
    if peak is None:
        peak = true_peak(x)
    if peak.max() <= c:
        return x
    g = np.minimum(1.0, c / np.maximum(peak, 1e-12)).astype(np.float32)
    wa = max(3, int(sr * 0.003))          # look-ahead / attack
    wr = max(8, int(sr * 0.06))           # hold, then soft release: no pumping, no bass distortion
    ga = uniform_filter1d(minimum_filter1d(g, size=2 * wa + 1), size=wa)
    hold = minimum_filter1d(ga, size=wr, origin=(wr - 1) // 2)
    smooth = np.minimum(ga, uniform_filter1d(hold, size=max(3, wr // 2)))
    y = x * smooth[None, :]
    np.clip(y, -c, c, out=y)
    return y


# ----------------------------------------------------------------------------------------------
# Mastering: tonal balance, multiband compression, exciter, bass in mono
# ----------------------------------------------------------------------------------------------
GRID = 20.0 * 2 ** (np.arange(0, 60) / 6.0)     # 20 Hz to ~20 kHz, 1/6 octave steps


def file_stats(x, sr):
    """What mastering needs to know about the whole file: long term spectrum (1/3 octave
    smoothing on GRID, dB) and the loud level (80th percentile, dB) of each compressor band."""
    mono = x.mean(axis=0)
    n = len(mono)
    seg = int(sr * 2)
    count = max(1, min(60, n // seg))
    starts = np.linspace(0, max(0, n - seg), count).astype(int)
    acc = None
    for s in starts:
        part = mono[s:s + seg].astype(np.float64)
        f, p = signal.welch(part, fs=sr, nperseg=min(8192 if sr <= 48000 else 16384, len(part)))
        acc = p if acc is None else acc + p
    acc /= count
    ltas = np.empty(len(GRID))
    for i, g in enumerate(GRID):
        band = (f >= g * 2 ** (-1 / 6)) & (f < g * 2 ** (1 / 6))
        ltas[i] = acc[band].mean() if band.any() else acc[int(np.argmin(np.abs(f - g)))]
    ltas = 10 * np.log10(ltas + 1e-20)
    xs = np.concatenate([x[:, s:s + seg] for s in starts], axis=1).astype(np.float64)
    blk = int(sr * 0.05)
    levels = []
    for band in split3(xs, sr):
        ms = np.max(band * band, axis=0)
        nb = len(ms) // blk
        r = ms[:nb * blk].reshape(nb, blk).mean(axis=1) if nb else ms
        levels.append(float(10 * np.log10(np.percentile(r, 80) + 1e-12)))
    return {"ltas": ltas.tolist(), "bands": levels}


def tonal_curve(fstats, sr, style, force):
    """Automatic balance in dB on GRID: brings a recording that is too dull, too bright or too
    heavy in the bass towards a neutral balance. The style's colour is in the equalizer."""
    ltas = np.array(fstats["ltas"])
    neutral = -4.8 * np.log2(GRID / 1000.0)
    ref = (GRID >= 150) & (GRID <= 5000)
    match = neutral + np.mean((ltas - neutral)[ref]) - ltas
    match = np.clip(match, -6, 6)
    corr = match
    corr = np.where(ltas < ltas.max() - 55, np.minimum(corr, 0), corr)     # never boost what is absent
    corr[(GRID < 25) | (GRID > min(18000, sr * 0.45))] = 0.0
    corr = np.clip(corr, -9, 9)
    corr = np.convolve(np.pad(corr, 2, mode="edge"), np.ones(5) / 5, "valid")
    return corr * float(force) / 100.0


def eq_curve(bands):
    """31 band graphic equalizer as a smooth curve on GRID (dB)."""
    b = eq_bands(bands)
    return np.interp(np.log2(GRID), np.log2(EQ_FREQS), b)


def tonal_fir(fstats, sr, style, force):
    return fir_from_curve(tonal_curve(fstats, sr, style, force), sr)


def fir_from_curve(corr, sr):
    """Linear phase FIR for a dB curve on GRID."""
    keep = GRID < sr / 2
    freqs = np.concatenate(([0.0], GRID[keep], [sr / 2])) / (sr / 2)
    gains = np.concatenate(([corr[0]], corr[keep], [corr[keep][-1]]))
    taps = 4097 if sr <= 48000 else 8193
    return signal.firwin2(taps, freqs, 10 ** (gains / 20))


def split3(x, sr, f1=200.0, f2=3000.0):
    """Linkwitz-Riley 4 three band split; low + mid + high sums back to an all-pass of x."""
    def lr(kind, f, y):
        sos = signal.butter(2, f, kind, fs=sr, output="sos")
        return signal.sosfilt(np.vstack((sos, sos)), y, axis=-1)
    low, rest = lr("lowpass", f1, x), lr("highpass", f1, x)
    mid, high = lr("lowpass", f2, rest), lr("highpass", f2, rest)
    low = lr("lowpass", f2, low) + lr("highpass", f2, low)
    return low, mid, high


def compress(x, sr, force, levels, punch=False):
    """Three band compressor. Thresholds follow the loud level of each band in the whole file,
    so every chunk of a long file is compressed the same way. punch: slower attack, the hits of
    the drums and bass go through before the compressor reacts."""
    k = float(force) / 100.0
    ratio = 1.5 + 3.5 * k
    depth = 3.0 + 12.0 * k
    out = np.zeros_like(x)
    n = x.shape[1]
    blk = 32                                   # gain computed every 32 samples (0.7 ms)
    nb = -(-n // blk)
    slow = 3.0 if punch else 1.0
    for band, level, att in zip(split3(x, sr), levels, (0.05 * slow, 0.02 * slow, 0.008 * slow)):
        w = max(2, int(sr * att / blk))
        p = np.max(band * band, axis=0)
        p = np.pad(p, (0, nb * blk - n)).reshape(nb, blk).mean(axis=1)
        lev = 10 * np.log10(uniform_filter1d(p, size=w) + 1e-12)
        gr = 10 ** (-np.maximum(lev - (level - depth), 0.0) * (1 - 1 / ratio) / 20)
        gr = uniform_filter1d(minimum_filter1d(gr, size=w), size=w * 4)
        full = np.interp(np.arange(n) / blk - 0.5, np.arange(nb), gr)
        out += band * full[None, :]
    return out


def exciter(x, sr, amount):
    """Adds soft harmonics above 5 kHz: more air and presence without raising the noise."""
    a = float(amount) / 100.0
    if a <= 0 or sr < 22000:
        return x
    hi = signal.sosfilt(signal.butter(2, 3000.0, "highpass", fs=sr, output="sos"), x, axis=-1)
    harm = np.tanh(hi * 8.0) / 8.0 - hi
    harm = signal.sosfilt(signal.butter(2, 5000.0, "highpass", fs=sr, output="sos"), harm, axis=-1)
    return x - harm * a * 3.0


def clarity(x, sr, amount):
    """Keeps a loud master clear: less mud around 300 Hz, the voice (centre) brought forward
    around 3 kHz, more air on the sides where most instruments sit."""
    a = float(amount) / 100.0
    if a <= 0:
        return x
    mud = _biquad("peak", 300.0, -3.5 * a, 0.9, sr)
    pres = _biquad("peak", 3200.0, 3.0 * a, 0.8, sr)
    rows_mid = np.array([mud, pres])
    if x.shape[0] != 2:
        return signal.sosfilt(rows_mid, x, axis=-1)
    mid = (x[0] + x[1]) * 0.5
    side = (x[0] - x[1]) * 0.5
    mid = signal.sosfilt(rows_mid, mid)
    rows_side = [mud]
    if sr > 24000:
        rows_side.append(_biquad("high", 9000.0, 2.5 * a, 0.707, sr))
    side = signal.sosfilt(np.array(rows_side), side)
    return np.stack((mid + side, mid - side))


def bass_mono(x, sr, freq=120.0):
    if x.shape[0] != 2:
        return x
    side = (x[0] - x[1]) * 0.5
    side = side - signal.sosfiltfilt(signal.butter(4, freq, "lowpass", fs=sr, output="sos"), side)
    mid = (x[0] + x[1]) * 0.5
    return np.stack((mid + side, mid - side))


def master_ctx(fstats, st, sr):
    """File level data the mastering modules need, computed once per settings change."""
    ctx = {}
    curve = np.zeros(len(GRID))
    used = False
    if st["tonal"]["on"] and fstats is not None:
        curve += tonal_curve(fstats, sr, st["tonal"]["style"], st["tonal"]["force"])
        used = True
    if st["eq"]["on"] and any(abs(float(v)) > 0.01 for v in st["eq"].get("bands", [])):
        curve += eq_curve(st["eq"]["bands"])
        used = True
    if used:
        ctx["fir"] = fir_from_curve(curve, sr)
    if st["comp"]["on"] and fstats is not None:
        ctx["levels"] = fstats["bands"]
    return ctx


def mastering_on(st):
    return any(st[k]["on"] for k in ("tonal", "eq", "comp", "clarity", "exciter", "width", "deess"))


def master_local(x, sr, st, ctx):
    ctx = ctx or {}
    # dynamics first: its thresholds come from the untouched file, and the colour added after
    # (style curve, EQ) is not pulled back by the compressor
    if st["comp"]["on"] and ctx.get("levels"):
        x = compress(x, sr, st["comp"]["force"], ctx["levels"], st["comp"].get("punch", False))
    if ctx.get("fir") is not None:          # automatic balance + 10 band equalizer, one filter
        x = signal.oaconvolve(x, ctx["fir"][None, :], mode="same", axes=-1)
    if st.get("deess", {}).get("on"):
        x = deess(x, sr, st["deess"]["amount"])
    if st["clarity"]["on"]:
        x = clarity(x, sr, st["clarity"]["amount"])
    if st["exciter"]["on"]:
        x = exciter(x, sr, st["exciter"]["amount"])
    if st["width"]["on"]:
        x = width(x, st["width"]["value"])
        if st["width"].get("bassmono"):
            x = bass_mono(x, sr)
    return x


# ----------------------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------------------
def process_local(x, sr, st, profile=None, clip=None, stats=None, keep=None, ctx=None):
    """Every module that only needs local context. x: float64 (ch, n). Returns new array.
    keep=(lo, hi): the part of x that will be kept, so padded context is not counted twice."""
    stats = stats if stats is not None else {}
    x = np.array(x, dtype=np.float64, copy=True)
    if st["declip"]["on"]:
        stats["clips"] = stats.get("clips", 0) + declip(x, sr, clip, keep)
    if st["declick"]["on"]:
        stats["clicks"] = stats.get("clicks", 0) + declick(x, sr, st["declick"]["force"], keep=keep)
    if st["decrackle"]["on"]:
        stats["crackles"] = stats.get("crackles", 0) + declick(x, sr, st["decrackle"]["force"], crackle=True, keep=keep)
    if st["rumble"]["on"]:
        x = rumble(x, sr, st["rumble"]["freq"])
    if st["hum"]["on"]:
        x = hum(x, sr, st["hum"]["base"], st["hum"]["harmonics"])
    if st["denoise"]["on"]:
        x = denoise(x, sr, profile, st["denoise"]["force"], st["denoise"]["souffle"])
    return master_local(x, sr, st, ctx)


def process_range(x, sr, st, start, end, profile=None, clip=None, stats=None, ctx=None):
    """Local modules on x[:, start:end], computed with padded context. Returns float64 (ch, end-start)."""
    pad = int(sr * PAD_SECONDS)
    a, b = max(0, start - pad), min(x.shape[1], end + pad)
    y = process_local(x[:, a:b], sr, st, profile, clip, stats, (start - a, end - a), ctx)
    return y[:, start - a:start - a + (end - start)]


def _chunk_job(xs, sr, st, off, length, profile, clip, ctx=None):
    """Worker side of process(): xs is the padded slice, the kept part starts at off."""
    stats = {}
    y = process_local(xs, sr, st, profile, clip, stats, (off, off + length), ctx)
    return y[:, off:off + length].astype(np.float32), stats


def warm_up():
    """Run in each worker at start, so the first real job does not pay the imports."""
    return True


def process(x, sr, st, profile=None, progress=None, cancel=None, pool=None, fstats=None):
    """Whole file. Returns (float32 (ch, n), stats). pool: optional concurrent.futures executor."""
    n = x.shape[1]
    chunk = int(sr * CHUNK_SECONDS)
    pad = int(sr * PAD_SECONDS)
    clip = clip_level(x) if st["declip"]["on"] else None
    if st["denoise"]["on"] and profile is None:
        profile = noise_print(x, sr)
    if (st["tonal"]["on"] or st["comp"]["on"]) and fstats is None:
        fstats = file_stats(x, sr)
    ctx = master_ctx(fstats, st, sr)
    out = np.empty((x.shape[0], n), dtype=np.float32)
    stats = {}
    jobs = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        a, b = max(0, s - pad), min(n, e + pad)
        jobs.append((s, e, a, b))

    def merge(st_part):
        for key, val in st_part.items():
            stats[key] = stats.get(key, 0) + val

    if pool is None:
        for i, (s, e, a, b) in enumerate(jobs):
            if cancel and cancel():
                raise Cancelled()
            y, part = _chunk_job(x[:, a:b], sr, st, s - a, e - s, profile, clip, ctx)
            out[:, s:e] = y
            merge(part)
            if progress:
                progress(0.9 * (i + 1) / len(jobs))
    else:
        futures = {pool.submit(_chunk_job, np.ascontiguousarray(x[:, a:b]), sr, st, s - a, e - s,
                               profile, clip, ctx): (s, e) for s, e, a, b in jobs}
        done = 0
        try:
            import concurrent.futures as cf
            for fut in cf.as_completed(futures):
                if cancel and cancel():
                    raise Cancelled()
                s, e = futures[fut]
                y, part = fut.result()
                out[:, s:e] = y
                merge(part)
                done += 1
                if progress:
                    progress(0.9 * done / len(jobs))
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise
    stats["lufs_before"] = loudness(x, sr)
    lufs = loudness(out, sr)
    if st["loudness"]["on"] and lufs is not None:
        out, lufs = _normalise(out, sr, lufs, st["loudness"]["target"], st["loudness"]["ceiling"])
    else:
        out = limit(out, sr, -0.1)
    if st.get("edges", {}).get("on"):
        out = edges(out, sr, st["edges"])
    stats["lufs_after"] = lufs
    stats["peak_after"] = float(20 * np.log10(max(1e-9, float(np.max(np.abs(out))))))
    if progress:
        progress(1.0)
    return out, stats


def softclip(y, ceiling_db, peak=None):
    """Rounds off only the very short peaks above the knee (drum hits), like the clipper of a
    mastering studio: the limiter after it has much less to do, so the master stays loud and
    clear instead of pumping. Returns (y, its peak envelope)."""
    c = 10 ** (float(ceiling_db) / 20)
    t, top = c * 0.8, c * 1.25
    a = np.abs(y)
    over = a > t
    if not over.any():
        return y, peak

    def curve(v):
        return np.where(v > t, t + (top - t) * np.tanh((v - t) / (top - t)), v)
    out = np.where(over, np.sign(y) * curve(a), y).astype(np.float32)
    return out, (None if peak is None else curve(peak).astype(np.float32))


def _normalise(y, sr, lufs, target, ceiling):
    """Gain to the target loudness, then soft clipper and limiter. They lower the loudness a
    little, so the gain is corrected again on the untouched signal."""
    gain_db = float(target) - lufs
    out, now = y, lufs
    tp = true_peak(y)
    for _ in range(6):
        g = np.float32(10 ** (gain_db / 20))
        clipped, pk = softclip(y * g, ceiling, tp * g)
        out = limit(clipped, sr, ceiling, pk)
        now = loudness(out, sr)
        if now is None or abs(float(target) - now) < 0.2:
            break
        gain_db += float(target) - now
    # exact final pass: clipping can create new inter-sample peaks
    out = limit(clipped, sr, ceiling)
    return out, loudness(out, sr)


def _restore(x, sr, st, start, end, profile, clip, stats, pool):
    """process_range, split on the worker pool when there is one."""
    if pool is None:
        return process_range(x, sr, st, start, end, profile, clip, stats)
    n = x.shape[1]
    pad = int(sr * PAD_SECONDS)
    workers = getattr(pool, "_max_workers", 4) or 4
    part = max(int(sr * 3), -(-(end - start) // workers))
    futures = []
    for s in range(start, end, part):
        e = min(end, s + part)
        a, b = max(0, s - pad), min(n, e + pad)
        futures.append((s, e, pool.submit(_chunk_job, np.ascontiguousarray(x[:, a:b]), sr, st, s - a, e - s,
                                          profile, clip)))
    y = None
    for s, e, fut in futures:
        part_y, part_st = fut.result()
        if y is None:
            y = np.empty((part_y.shape[0], end - start), dtype=np.float64)
        y[:, s - start:e - start] = part_y
        for key, val in part_st.items():
            stats[key] = stats.get(key, 0) + val
    return y


RESTORE_KEYS = ("declip", "declick", "decrackle", "rumble", "hum", "denoise", "spectral")


def _master_job(ys, sr, st, ctx, off, length):
    return master_local(ys, sr, st, ctx)[:, off:off + length]


def _master(y, sr, st, ctx, pool):
    """master_local on a whole excerpt, split on the worker pool for long excerpts."""
    n = y.shape[1]
    if pool is None or n < sr * 20:
        return master_local(y, sr, st, ctx)
    pad = int(sr * PAD_SECONDS)
    workers = getattr(pool, "_max_workers", 4) or 4
    part = max(int(sr * 8), -(-n // workers))
    jobs = []
    for s in range(0, n, part):
        e = min(n, s + part)
        a, b = max(0, s - pad), min(n, e + pad)
        jobs.append((s, e, pool.submit(_master_job, np.ascontiguousarray(y[:, a:b], dtype=np.float32),
                                       sr, st, ctx, s - a, e - s)))
    out = np.empty((y.shape[0], n), dtype=np.float32)
    for s, e, fut in jobs:
        out[:, s:e] = fut.result()
    return out


def preview(x, sr, st, start, end, profile=None, lufs_ref=None, pool=None, fstats=None, cache=None):
    """Excerpt for listening. Returns (original, final, removed, stats), float32 (ch, n) each.

    removed = original minus the restored signal (before EQ, width and volume), so the user can
    hear exactly what the cleaning takes away: it should be noise and clicks, never music.
    """
    clip = clip_level(x) if st["declip"]["on"] else None
    if st["denoise"]["on"] and profile is None:
        profile = noise_print(x, sr)
    stats = {}
    rest = copy.deepcopy(st)
    for key in ("tonal", "eq", "comp", "clarity", "exciter", "width", "deess"):
        rest[key]["on"] = False
    # the cleaning is the slow part: kept in cache so that mastering changes are instant
    key = None
    if cache is not None:
        import json as _json
        key = (_json.dumps({k: rest[k] for k in RESTORE_KEYS}, sort_keys=True), start, end,
               None if profile is None else hash(np.asarray(profile).tobytes()))
    if cache is not None and cache.get("key") == key:
        y = cache["y"]
        stats = dict(cache["stats"])
        stats["cached"] = True
    else:
        y = _restore(x, sr, rest, start, end, profile, clip, stats, pool)
        if cache is not None:
            cache.clear()
            cache.update(key=key, y=y, stats=dict(stats))
    orig = x[:, start:end].astype(np.float32)
    removed = (orig - y).astype(np.float32)
    if mastering_on(st):
        if (st["tonal"]["on"] or st["comp"]["on"]) and fstats is None:
            fstats = file_stats(x, sr)
        y = _master(y, sr, st, master_ctx(fstats, st, sr), pool)
    y = y.astype(np.float32)
    if st["loudness"]["on"]:
        ref = lufs_ref if lufs_ref is not None else loudness(x, sr)
        # gain of the whole file is estimated from the excerpt change, so the excerpt
        # sounds like the final export
        before = loudness(x[:, start:end], sr)
        after = loudness(y, sr)
        if ref is not None and before is not None and after is not None:
            # same gain as the export would give, limiter loss corrected on the excerpt
            full_after = ref + (after - before)
            gain_db = float(st["loudness"]["target"]) - full_after
            tp = true_peak(y)
            ceil = st["loudness"]["ceiling"]
            # the excerpt keeps its place in the song: a quiet verse stays quieter than the chorus
            goal = float(st["loudness"]["target"]) + (before - ref)
            for _ in range(4):
                g = np.float32(10 ** (gain_db / 20))
                clipped, pk = softclip(y * g, ceil, tp * g)
                y2 = limit(clipped, sr, ceil, pk)
                got = loudness(y2, sr)
                if got is None or abs(goal - got) < 0.3:
                    break
                gain_db += goal - got
            y = limit(clipped, sr, ceil)
        else:
            y = limit(y, sr, st["loudness"]["ceiling"])
    else:
        y = limit(y, sr, -0.1)
    lo, lf = (before if st["loudness"]["on"] else loudness(orig, sr)), loudness(y, sr)
    stats["match_db"] = float(lf - lo) if (lo is not None and lf is not None) else 0.0
    return orig, y, removed, stats


# ----------------------------------------------------------------------------------------------
# Analysis and automatic settings
# ----------------------------------------------------------------------------------------------
def _db(v):
    return float(20 * np.log10(max(float(v), 1e-10)))


def _excerpts(n, sr, count=4, seconds=10):
    win = int(sr * seconds)
    if n <= win * count:
        return [(0, n)]
    pos = np.linspace(n * 0.1, n * 0.9 - win, count).astype(int)
    return [(int(p), int(p) + win) for p in pos]


def detect_hum(x, sr):
    mono = x.mean(axis=0)
    seg = mono[:min(len(mono), sr * 60)].astype(np.float64)
    if len(seg) < sr * 2:
        return None, 0.0
    f, p = signal.welch(seg, fs=sr, nperseg=int(sr), noverlap=int(sr) // 2)
    best, best_db = None, 0.0
    for base in (50, 60):
        score = []
        for h in (1, 2, 3):
            i = int(np.argmin(np.abs(f - base * h)))
            around = np.concatenate((p[max(0, i - 8):i - 2], p[i + 3:i + 9]))
            if len(around):
                score.append(10 * np.log10(max(p[i - 1:i + 2].max(), 1e-20) / max(np.median(around), 1e-20)))
        db = float(np.max(score)) if score else 0.0
        if db > best_db:
            best, best_db = base, db
    return (best if best_db >= 12 else None), best_db


def analyse(x, sr, profile=None, lossy=False):
    """lossy: the source is an MP3 / AAC / Opus... (YouTube, streaming). Such a file is a digital
    master: its sharp drum hits look like clicks to the detector, so it is only treated as a
    record when the defects are massive."""
    ch, n = x.shape
    res = {"duration": n / sr, "sr": sr, "channels": ch}
    res["peak_db"] = _db(np.max(np.abs(x)))
    res["lufs"] = loudness(x, sr)
    res["clipping"] = count_clipping(x)

    clicks = crackles = 0
    seconds = 0.0
    for s, e in _excerpts(n, sr):
        seg = x[:, s:e].astype(np.float64)
        seconds += (e - s) / sr
        for c in range(ch):
            a, b = detect_impulses(seg[c], sr, 8.5, 3.0)
            clicks += len(a)
            a, b = detect_impulses(seg[c], sr, 4.5, 0.6)
            crackles += len(a)
    res["clicks_per_s"] = clicks / max(seconds, 1e-9) / ch
    res["crackles_per_s"] = crackles / max(seconds, 1e-9) / ch

    mono = x.mean(axis=0)
    blk = int(sr * 0.4)
    nb = n // blk
    if nb >= 4:
        rms = np.sqrt(np.mean(mono[:nb * blk].astype(np.float64).reshape(nb, blk) ** 2, axis=1))
        res["noise_floor_db"] = _db(np.percentile(rms, 5))
    else:
        res["noise_floor_db"] = _db(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))

    prof = profile if profile is not None else noise_print(x, sr)
    nfft, _ = _stft_params(sr)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    hi = prof[(f > 4000) & (f < 12000)].mean() if sr > 24000 else prof[-50:].mean()
    mid = prof[(f > 300) & (f < 2000)].mean()
    res["hiss_ratio_db"] = float(10 * np.log10(max(hi, 1e-20) / max(mid, 1e-20)))

    base, hum_db = detect_hum(x, sr)
    res["hum"] = base
    res["hum_db"] = hum_db

    seg = mono[:min(n, sr * 60)].astype(np.float64)
    if len(seg) > sr:
        fw, pw = signal.welch(seg, fs=sr, nperseg=int(sr))
        res["rumble_db"] = float(10 * np.log10(max(pw[(fw >= 3) & (fw < 25)].sum(), 1e-20)
                                               / max(pw[(fw >= 25) & (fw < 16000)].sum(), 1e-20)))
    else:
        res["rumble_db"] = -60.0

    if ch == 2:
        l, r = x[0].astype(np.float64), x[1].astype(np.float64)
        den = np.sqrt(np.sum(l * l) * np.sum(r * r))
        res["stereo_corr"] = float(np.sum(l * r) / den) if den > 0 else 1.0
    else:
        res["stereo_corr"] = 1.0
    res["lossy"] = bool(lossy)
    if lossy:
        res["vinyl"] = res["clicks_per_s"] > 12 and res["crackles_per_s"] > 120
    else:
        res["vinyl"] = res["clicks_per_s"] > 0.3 or res["crackles_per_s"] > 15
    res["settings"], res["notes"] = recommend(res)
    res["profile"] = prof
    return res


def recommend(a):
    st = settings_from()
    notes = []
    vinyl = a["vinyl"]
    digital = a.get("lossy") and not vinyl
    if digital:
        # a digital master: no record cleaning (it would soften the drums), mastering only
        for key in ("declick", "decrackle", "denoise"):
            st[key]["on"] = False
        st["rumble"].update(on=True, freq=18)
        notes.append("Source numérique: pas de nettoyage vinyle, place au mastering")
        if a["hum"]:
            st["hum"].update(on=True, base=a["hum"])
            notes.append(f"Ronflement électrique à {a['hum']} Hz détecté")
        if a["clipping"] > 10:
            st["declip"]["on"] = True
            notes.append(f"Saturation: {a['clipping']} passages écrêtés")
        if a["lufs"] is not None:
            notes.append(f"Volume actuel: {a['lufs']:.1f} LUFS")
        return st, notes

    c = a["clicks_per_s"]
    if c < 0.15 and not vinyl:
        st["declick"]["on"] = False
    else:
        st["declick"]["on"] = True
        st["declick"]["force"] = 35 if c < 0.5 else 50 if c < 3 else 70 if c < 10 else 85
        notes.append(f"Clics: environ {c:.1f} par seconde")

    k = a["crackles_per_s"]
    if k < 8 and not vinyl:
        st["decrackle"]["on"] = False
    else:
        st["decrackle"]["on"] = True
        st["decrackle"]["force"] = 25 if k < 20 else 45 if k < 60 else 65 if k < 150 else 80
        notes.append(f"Craquements: environ {k:.0f} par seconde")

    nf = a["noise_floor_db"]
    if nf < -72 and not vinyl:
        st["denoise"]["on"] = False
    else:
        st["denoise"]["on"] = True
        st["denoise"]["force"] = 20 if nf < -66 else 35 if nf < -58 else 50 if nf < -50 else 65
        st["denoise"]["souffle"] = 50 if a["hiss_ratio_db"] > -6 else 25 if a["hiss_ratio_db"] > -14 else 10
        notes.append(f"Bruit de fond: {nf:.0f} dB")

    if a["hum"]:
        st["hum"].update(on=True, base=a["hum"])
        notes.append(f"Ronflement électrique à {a['hum']} Hz détecté")

    st["rumble"]["on"] = True
    st["rumble"]["freq"] = 35 if a["rumble_db"] > -15 else 25 if (vinyl or a["rumble_db"] > -25) else 18
    if a["rumble_db"] > -15:
        notes.append("Grondement grave de platine détecté")

    if a["clipping"] > 10:
        st["declip"]["on"] = True
        notes.append(f"Saturation: {a['clipping']} passages écrêtés")

    if a["channels"] == 2 and a["stereo_corr"] > 0.985 and vinyl:
        st["width"].update(on=True, value=0)
        notes.append("Disque mono: passage en mono pour réduire le bruit")

    st["loudness"]["on"] = True
    if a["lufs"] is not None:
        notes.append(f"Volume actuel: {a['lufs']:.1f} LUFS, cible -14 LUFS")
    if not notes:
        notes.append("Enregistrement propre: mastering léger seulement")
    return st, notes


def peaks(x, points=1600):
    """Min and max per column for the waveform display, mono mix."""
    mono = x.mean(axis=0) if x.shape[0] > 1 else x[0]
    n = len(mono)
    points = max(1, min(points, n))
    step = n // points
    if step < 1:
        return mono.tolist(), mono.tolist()
    m = mono[:step * points].reshape(points, step)
    return np.round(m.min(axis=1), 4).tolist(), np.round(m.max(axis=1), 4).tolist()


# ----------------------------------------------------------------------------------------------
# Track splitting (a vinyl side or a cassette recorded in one go)
# ----------------------------------------------------------------------------------------------
def detect_tracks(x, sr, min_gap=1.5, sens=50, min_track=20.0, pad=0.4):
    """Finds the songs of a long recording from the quiet gaps between them.
    Returns [[start, end], ...] in seconds. sens 0..100: higher finds more gaps."""
    hop = max(1, int(sr * 0.05))
    n = x.shape[1] // hop
    if n < 10:
        return [[0.0, x.shape[1] / sr]]
    e = (x[:, :n * hop].astype(np.float64) ** 2).mean(axis=0).reshape(n, hop).mean(axis=1)
    db = 10 * np.log10(e + 1e-12)
    db = np.convolve(np.pad(db, 2, mode="edge"), np.ones(5) / 5, "valid")      # ignores single clicks
    floor, loud = np.percentile(db, 3), np.percentile(db, 60)
    k = 0.12 + 0.45 * float(sens) / 100.0
    thr = floor + max(4.0, (loud - floor) * k)
    quiet = db < thr
    gaps, i = [], 0
    need = max(1, int(float(min_gap) / 0.05))
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if j - i >= need or i == 0 or j == n:          # lead-in and run-out count at any length
                gaps.append([i, j])
            i = j
        else:
            i += 1
    bounds, prev = [], 0
    for a, b in gaps:
        if a > prev:
            bounds.append([prev, a])
        prev = b
    if prev < n:
        bounds.append([prev, n])
    if not bounds:
        return [[0.0, x.shape[1] / sr]]
    segs = [[a * 0.05, b * 0.05] for a, b in bounds]
    # a too short piece (a quiet passage cut out of a song) joins its closest neighbour
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (a, b) in enumerate(segs):
            if b - a < float(min_track):
                if i == 0:
                    j = 1
                elif i == len(segs) - 1:
                    j = i - 1
                else:
                    j = i - 1 if (a - segs[i - 1][1]) <= (segs[i + 1][0] - b) else i + 1
                lo, hi = min(i, j), max(i, j)
                segs[lo] = [segs[lo][0], segs[hi][1]]
                del segs[hi]
                changed = True
                break
    dur = x.shape[1] / sr
    out = []
    for i, (a, b) in enumerate(segs):
        lo = 0.0 if i == 0 else (segs[i - 1][1] + a) / 2
        hi = dur if i == len(segs) - 1 else (b + segs[i + 1][0]) / 2
        out.append([round(max(lo, a - pad), 2), round(min(hi, b + pad), 2)])
    return out


def cut(x, sr, t0, t1, fade=0.01):
    """Samples between t0 and t1 with short fades so the cut never clicks."""
    a, b = max(0, int(t0 * sr)), min(x.shape[1], int(t1 * sr))
    y = x[:, a:b].copy()
    f = min(int(fade * sr), y.shape[1] // 4)
    if f > 1:
        r = np.linspace(0.0, 1.0, f, dtype=np.float32)
        y[:, :f] *= r
        y[:, -f:] *= r[::-1]
    return y


# ----------------------------------------------------------------------------------------------
# De-esser: only the sibilant band is turned down, only while an "s" sticks out
# ----------------------------------------------------------------------------------------------
def deess(x, sr, amount, freq=5500.0):
    amount = float(amount) / 100.0
    if amount <= 0 or sr < 16000:
        return x
    sos = signal.butter(4, min(freq, sr * 0.4), "highpass", fs=sr, output="sos")
    hi = signal.sosfiltfilt(sos, x, axis=-1)
    low = x - hi
    k5, k30 = max(1, int(sr * 0.004)), max(1, int(sr * 0.03))
    e_hi = uniform_filter1d(np.abs(hi).mean(axis=0), k5)
    e_all = uniform_filter1d(np.abs(x).mean(axis=0), k30) + 1e-9
    ratio = e_hi / e_all
    thr = 0.55 - 0.3 * amount                       # stronger = acts on milder sibilants
    over = np.maximum(ratio / thr, 1.0)
    g = over ** (-(0.6 + 0.9 * amount))            # up to about -12 dB on harsh sibilants
    g = minimum_filter1d(g, k5)                    # fast attack
    g = uniform_filter1d(g, k5 * 3)                # smooth release
    return low + hi * g[None, :]


# ----------------------------------------------------------------------------------------------
# Start and end of the file: silence trimmed, fade in and fade out (export only)
# ----------------------------------------------------------------------------------------------
def edges(y, sr, cfg):
    if cfg.get("trim"):
        lvl = np.abs(y).max(axis=0)
        thr = max(1e-5, float(lvl.max()) * 10 ** (-50 / 20))
        idx = np.nonzero(uniform_filter1d(lvl, max(1, int(sr * 0.02))) > thr)[0]
        if len(idx):
            a = max(0, int(idx[0] - sr * 0.15))
            b = min(y.shape[1], int(idx[-1] + sr * 0.4))
            y = y[:, a:b]
    y = np.array(y, dtype=np.float32, copy=True)
    for sec, head in ((float(cfg.get("fade_in", 0)), True), (float(cfg.get("fade_out", 0)), False)):
        n = min(int(sec * sr), y.shape[1] // 2)
        if n > 1:
            r = (np.sin(np.linspace(0, np.pi / 2, n)) ** 2).astype(np.float32)
            if head:
                y[:, :n] *= r
            else:
                y[:, -n:] *= r[::-1]
    return y


# ----------------------------------------------------------------------------------------------
# Spectral repair (the spectral eraser): a time x frequency box is brought down to the level the
# same frequencies have just before and just after, so a cough, a phone or a squeak goes while
# the music underneath stays.
# ----------------------------------------------------------------------------------------------
def spectral_repair(x, sr, edits):
    if not edits:
        return x
    x = np.array(x, dtype=np.float32, copy=True)
    nper = 2048 if sr <= 48000 else 4096
    hop = nper // 4
    ctxs = 0.4
    for ed in edits:
        t0, t1 = sorted((float(ed["t0"]), float(ed["t1"])))
        f0, f1 = sorted((float(ed["f0"]), float(ed["f1"])))
        depth = float(ed.get("depth", 100)) / 100.0
        a = max(0, int((t0 - ctxs) * sr) - nper)
        b = min(x.shape[1], int((t1 + ctxs) * sr) + nper)
        if b - a < nper * 2:
            continue
        seg = x[:, a:b].astype(np.float64)
        f, t, Z = signal.stft(seg, fs=sr, nperseg=nper, noverlap=nper - hop, axis=-1)
        t = t + a / sr
        fb = (f >= f0) & (f <= f1)
        inside = (t >= t0) & (t <= t1)
        around = ((t >= t0 - ctxs) & (t < t0)) | ((t > t1) & (t <= t1 + ctxs))
        if not fb.any() or not inside.any():
            continue
        mag = np.abs(Z)
        if around.any():
            ref = np.median(mag[:, :, around], axis=-1, keepdims=True)
        else:
            ref = np.min(mag[:, :, inside], axis=-1, keepdims=True)
        target = np.minimum(mag, ref)
        # soft edges in time and frequency so the repair never clicks
        wt = np.clip(np.minimum(t - t0, t1 - t) / max(hop / sr, 0.02) + 0.5, 0, 1) * inside
        ff = uniform_filter1d(np.where(fb, 1.0, 0.0), 3)
        w = (ff[:, None] * wt[None, :])[None, :, :] * depth
        gain = np.where(mag > 1e-12, target / np.maximum(mag, 1e-12), 1.0)
        Z = Z * (1 - w + w * gain)
        _, y = signal.istft(Z, fs=sr, nperseg=nper, noverlap=nper - hop, input_onesided=True)
        y = y[:, :b - a]
        if y.shape[1] < b - a:
            y = np.pad(y, ((0, 0), (0, b - a - y.shape[1])))
        x[:, a:b] = y.astype(np.float32)
    return x


def spectrogram(x, sr, t0=0.0, t1=None, width=1600, height=256, fmin=30.0):
    """Mono spectrogram as uint8 (height, width), log frequency (row 0 = highest), dB scaled.
    Returns (image, [fmin, fmax])."""
    n = x.shape[1]
    a = max(0, int(t0 * sr))
    b = n if t1 is None else min(n, int(t1 * sr))
    mono = x[:, a:b].mean(axis=0).astype(np.float32)
    nper = 2048 if sr <= 48000 else 4096
    if len(mono) < nper:
        mono = np.pad(mono, (0, nper - len(mono)))
    width = int(max(64, min(width, 4000)))
    hop = max(64, (len(mono) - nper) // width + 1)
    nfr = max(1, (len(mono) - nper) // hop + 1)
    win = np.hanning(nper).astype(np.float32)
    fmax = sr / 2 * 0.98
    freqs = np.fft.rfftfreq(nper, 1 / sr)
    rows = fmin * (fmax / fmin) ** (np.arange(height)[::-1] / (height - 1))
    edges_ = fmin * (fmax / fmin) ** ((np.arange(height + 1)[::-1] - 0.5) / (height - 1))
    lo = np.clip(np.searchsorted(freqs, edges_[1:]), 1, len(freqs) - 1)
    hi = np.maximum(lo + 1, np.clip(np.searchsorted(freqs, edges_[:-1]), 1, len(freqs)))
    out = np.empty((height, nfr), dtype=np.float32)
    step = 256
    starts = np.arange(nfr) * hop
    for s in range(0, nfr, step):
        fr = np.stack([mono[i:i + nper] for i in starts[s:s + step]])
        spec = np.abs(np.fft.rfft(fr * win, axis=1)).astype(np.float32) + 1e-9
        col = np.empty((len(fr), height), dtype=np.float32)
        for r in range(height):
            col[:, r] = spec[:, lo[r]:hi[r]].max(axis=1)
        out[:, s:s + len(fr)] = 20 * np.log10(col.T)
    top = float(np.percentile(out, 99.7))
    img = np.clip((out - (top - 90.0)) / 90.0, 0, 1)
    if img.shape[1] != width:
        xi = np.linspace(0, img.shape[1] - 1, width)
        img = img[:, np.round(xi).astype(int)]
    return (img * 255).astype(np.uint8), [float(rows[-1]), float(rows[0])]


def reference_bands(cur, ref):
    """31 band EQ that brings the long term spectrum of cur towards ref (both from file_stats)."""
    lc, lr = np.asarray(cur["ltas"]), np.asarray(ref["ltas"])
    mid = (GRID >= 150) & (GRID <= 5000)
    d = (lr - lr[mid].mean()) - (lc - lc[mid].mean())
    d[(GRID < 25) | (GRID > 18000)] = 0
    d = np.convolve(np.pad(d, 2, mode="edge"), np.ones(5) / 5, "valid")
    d = np.clip(d * 0.8, -6, 6)
    v = np.interp(np.log2(EQ_FREQS), np.log2(GRID), d)
    return [float(round(x * 2) / 2) for x in v]
