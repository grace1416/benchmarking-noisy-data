#!/usr/bin/env python3
"""
Mix real-world noise into clean call recordings so it sounds like it was
recorded in that environment (not pasted on top), for ASR robustness testing.

The clean input folder is only ever READ. Everything is written to --out-dir:

    <out-dir>/
        snr_20dB/<file>.wav
        snr_15dB/<file>.wav
        ...
        noise_mix_metadata.csv      # one row per noisy file (used by the benchmark)
        noise_mix_metadata.jsonl    # same, with full details

What makes the mix sound natural
--------------------------------
* Continuous background bed: several random noise clips are chained with
  equal-power crossfades so the noise covers the entire call without loops,
  gaps or audible seams.
* Slow level drift: a smooth random gain envelope (+/- a few dB over several
  seconds) so the ambience breathes like a real room/street instead of being
  perfectly constant.
* Foreground events: short excerpts (door, cough, traffic, clatter...) dropped
  in at random times with soft fades, a few dB above the bed.
* Channel matching: the noise is band-limited to the same bandwidth as the
  speech (e.g. if the call is telephone-band, the noise is too), so both
  sound like they passed through the same microphone/channel.
* SNR is set against the ACTIVE speech level (silent parts of the call are
  ignored), which is how speech SNR is normally defined.
* Same noise realisation per file across all SNR levels, only the level
  changes - so WER differences between SNRs are due to the level alone.
* Fully reproducible with --seed.

Example
-------
python3 scripts/add_realistic_noise.py \
    --clean-dir raw_wavs \
    --noise-dir /path/to/noise_dataset \
    --out-dir data/noisy_wavs \
    --snrs 20 15 10 5 0 \
    --variants 1 --seed 1234
"""
import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}
EPS = 1e-12


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #
def db_to_amp(db):
    return 10.0 ** (db / 20.0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def load_mono(path, target_sr=None):
    """Load any audio file as float32 mono, optionally resampled."""
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        import librosa  # fallback for mp3/m4a etc.
        x, sr = librosa.load(str(path), sr=None, mono=True)
        x = x.astype(np.float32)
    if target_sr and sr != target_sr:
        g = np.gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    x = x - float(np.mean(x)) if x.size else x  # remove DC offset
    return x, sr


def active_speech_power(x, sr, frame_ms=30.0):
    """Mean power over frames that contain speech (simple energy VAD)."""
    n = max(1, int(sr * frame_ms / 1000))
    usable = (len(x) // n) * n
    if usable == 0:
        return float(np.mean(x ** 2) + EPS), 1.0
    frames = x[:usable].reshape(-1, n).astype(np.float64)
    p = np.mean(frames ** 2, axis=1) + EPS
    pdb = 10 * np.log10(p)
    loud = np.percentile(pdb, 95)
    floor = np.percentile(pdb, 10)
    thr = max(loud - 35.0, floor + 6.0)
    active = pdb > thr
    if active.sum() < 0.05 * len(active):  # degenerate case
        active = pdb > np.percentile(pdb, 50)
    return float(np.mean(p[active])), float(active.mean())


def speech_bandwidth(x, sr, low_frac=0.003, high_frac=0.995):
    """Estimate the band that contains the speech energy (for channel matching)."""
    nper = min(len(x), 2048)
    if nper < 256:
        return None, None
    f, pxx = welch(x, fs=sr, nperseg=nper)
    c = np.cumsum(pxx)
    c /= c[-1] + EPS
    lo = float(f[np.searchsorted(c, low_frac)])
    hi = float(f[min(np.searchsorted(c, high_frac), len(f) - 1)])
    return lo, hi


def band_limit(x, sr, lo_hz, hi_hz):
    nyq = sr / 2.0
    applied_lo = applied_hi = None
    if hi_hz is not None and hi_hz < 0.9 * nyq:
        applied_hi = min(hi_hz * 1.05, 0.95 * nyq)
        x = sosfiltfilt(butter(6, applied_hi, btype="low", fs=sr, output="sos"), x)
    if lo_hz is not None and lo_hz > 60.0:
        applied_lo = max(lo_hz * 0.9, 40.0)
        x = sosfiltfilt(butter(4, applied_lo, btype="high", fs=sr, output="sos"), x)
    return x.astype(np.float32), applied_lo, applied_hi


def fade_curves(n):
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.sin(t), np.cos(t)  # equal-power fade-in / fade-out


# --------------------------------------------------------------------------- #
# Noise pool
# --------------------------------------------------------------------------- #
class NoisePool:
    """
    Deals noise clips like a shuffled deck: every usable clip is used once
    before any clip repeats, shared across ALL clean files and sample rates,
    so the whole noise dataset gets spread over the output.
    """

    def __init__(self, files, seed, cache_size=128, min_dur=0.3):
        self.files = list(files)
        self.deck_rng = np.random.default_rng(seed)
        self.deck = []
        self.cache = {}            # (idx, sr) -> audio
        self.cache_size = cache_size
        self.min_dur = min_dur
        self.bad = set()
        self.use_count = {}        # idx -> times used

    def _refill(self):
        good = [i for i in range(len(self.files)) if i not in self.bad]
        if not good:
            raise RuntimeError("No usable noise clips (all are silent/short/unreadable).")
        self.deck = list(self.deck_rng.permutation(good))

    def draw(self, sr, tries=200):
        """Return (name, audio at sr) of the next usable clip in the deck."""
        for _ in range(tries):
            if not self.deck:
                self._refill()
            idx = int(self.deck.pop())
            if idx in self.bad:
                continue
            key = (idx, sr)
            if key not in self.cache:
                path = self.files[idx]
                try:
                    x, _ = load_mono(path, sr)
                except Exception as e:
                    print(f"[warn] cannot read noise {path}: {e}", file=sys.stderr)
                    self.bad.add(idx)
                    continue
                if len(x) < int(self.min_dur * sr) or rms(x) < 1e-4:
                    self.bad.add(idx)  # too short or silent
                    continue
                if len(self.cache) >= self.cache_size:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = x
            self.use_count[idx] = self.use_count.get(idx, 0) + 1
            return self.files[idx].name, self.cache[key]
        raise RuntimeError("Could not find a usable noise clip.")

    def view(self, sr):
        return _PoolView(self, sr)


class _PoolView:
    """Binds the shared pool to one sample rate."""

    def __init__(self, pool, sr):
        self.pool, self.sr = pool, sr

    def get(self, rng=None):
        return self.pool.draw(self.sr)


def build_bed(n, sr, pool, rng, seg_range_s=(4.0, 10.0), xfade_range_s=(0.4, 1.2), seg_gain_db=2.0):
    """Continuous noise bed from crossfaded random clip segments (unit RMS)."""
    out = np.zeros(n + int(seg_range_s[1] * sr) + sr, dtype=np.float32)
    used = []
    end = 0        # end of the previously placed segment
    prev_len = 0
    while end < n:
        name, clip = pool.get(rng)
        want = int(rng.uniform(*seg_range_s) * sr)
        seg_len = min(len(clip), want)
        start = int(rng.integers(0, len(clip) - seg_len + 1))
        seg = clip[start:start + seg_len].copy()
        seg *= db_to_amp(rng.uniform(-seg_gain_db, seg_gain_db)) / rms(seg)

        if prev_len == 0:
            place = 0
        else:
            # one crossfade length shared by both sides of this boundary
            xf = min(int(rng.uniform(*xfade_range_s) * sr), prev_len // 3, seg_len // 3)
            if xf > 0:
                fin, fout = fade_curves(xf)
                out[end - xf:end] *= fout   # fade out tail of previous segment
                seg[:xf] *= fin             # fade in head of this one
            place = end - xf
        out[place:place + seg_len] += seg
        end = place + seg_len
        prev_len = seg_len
        used.append(name)
    out = out[:n]
    return out / rms(out), used


def gain_envelope(n, sr, rng, depth_db=3.0, period_range_s=(3.0, 10.0)):
    """Smooth random level drift in dB, returned as linear gain."""
    pts_t = [0.0]
    while pts_t[-1] < n / sr:
        pts_t.append(pts_t[-1] + rng.uniform(*period_range_s))
    pts_v = rng.uniform(-depth_db, depth_db, size=len(pts_t))
    t = np.arange(n, dtype=np.float64) / sr
    # cosine interpolation between control points -> smooth, no corners
    idx = np.clip(np.searchsorted(pts_t, t, side="right") - 1, 0, len(pts_t) - 2)
    t0, t1 = np.asarray(pts_t)[idx], np.asarray(pts_t)[idx + 1]
    v0, v1 = pts_v[idx], pts_v[idx + 1]
    w = (1 - np.cos(np.pi * (t - t0) / (t1 - t0))) / 2
    env_db = v0 + (v1 - v0) * w
    return db_to_amp(env_db).astype(np.float32)


def add_events(n, sr, pool, rng, rate_per_min, boost_db_range, dur_range_s=(0.4, 3.0)):
    """Sparse foreground noise events, levels relative to a unit-RMS bed."""
    ev = np.zeros(n, dtype=np.float32)
    count = int(rng.poisson(rate_per_min * n / sr / 60.0)) if rate_per_min > 0 else 0
    names = []
    for _ in range(count):
        name, clip = pool.get(rng)
        L = min(len(clip), int(rng.uniform(*dur_range_s) * sr), n)
        s = int(rng.integers(0, len(clip) - L + 1))
        seg = clip[s:s + L].copy()
        seg *= db_to_amp(rng.uniform(*boost_db_range)) / rms(seg)
        f = min(int(rng.uniform(0.03, 0.15) * sr), L // 3)
        if f > 0:
            fin, fout = fade_curves(f)
            seg[:f] *= fin
            seg[-f:] *= fout
        p = int(rng.integers(0, n - L + 1))
        ev[p:p + L] += seg
        names.append(name)
    return ev, names


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def find_audio(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("."))


def is_inside(child, parent):
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def snr_dirname(snr):
    return f"snr_{snr:g}dB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-dir", default="raw_wavs", help="Folder of clean recordings (read-only).")
    ap.add_argument("--noise-dir", required=True, help="Folder with noise-only audio (searched recursively).")
    ap.add_argument("--out-dir", default="data/noisy_wavs", help="Where noisy copies are written.")
    ap.add_argument("--snrs", type=float, nargs="+", default=[20, 15, 10, 5, 0], help="Target SNRs in dB.")
    ap.add_argument("--variants", type=int, default=1, help="Different noise realisations per file.")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--bed-seconds", type=float, nargs=2, default=[4.0, 10.0],
                    help="Min/max length of each background clip segment. Shorter = more different noise clips used.")
    ap.add_argument("--events-per-min", type=float, default=3.0, help="Avg foreground noise events per minute (0 = off).")
    ap.add_argument("--event-boost-db", type=float, nargs=2, default=[0.0, 8.0],
                    help="Event level range in dB relative to the background bed.")
    ap.add_argument("--drift-db", type=float, default=3.0, help="Max slow level drift of the bed, +/- dB.")
    ap.add_argument("--no-channel-match", action="store_true", help="Do not band-limit noise to the speech bandwidth.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing noisy files.")
    args = ap.parse_args()

    clean_dir, noise_dir, out_dir = Path(args.clean_dir), Path(args.noise_dir), Path(args.out_dir)
    if not clean_dir.is_dir():
        sys.exit(f"Clean dir not found: {clean_dir}")
    if not noise_dir.is_dir():
        sys.exit(f"Noise dir not found: {noise_dir}")
    if is_inside(out_dir, clean_dir) or out_dir.resolve() == clean_dir.resolve():
        sys.exit("Refusing: --out-dir must not be inside --clean-dir (raw data must stay untouched).")

    clean_files = find_audio(clean_dir)
    noise_files = find_audio(noise_dir)
    print(f"[info] clean files: {len(clean_files)} | noise files: {len(noise_files)}")
    if not clean_files or not noise_files:
        sys.exit("No audio found.")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pool = NoisePool(noise_files, args.seed)

    for cf in clean_files:
        speech, sr = load_mono(cf)
        info = sf.info(str(cf))
        subtype = info.subtype if info.subtype in sf.available_subtypes("WAV") else "PCM_16"
        n = len(speech)
        sp_pow, active_frac = active_speech_power(speech, sr)
        lo, hi = speech_bandwidth(speech, sr)
        pview = pool.view(sr)
        rel = cf.relative_to(clean_dir)
        print(f"[file] {rel} | {n / sr:.1f}s @ {sr} Hz | speech active {active_frac * 100:.0f}% "
              f"| speech band ~{lo:.0f}-{hi:.0f} Hz")

        for v in range(1, args.variants + 1):
            # deterministic per (seed, file, variant), independent of file order
            key = zlib.crc32(f"{args.seed}|{rel.as_posix()}|{v}".encode())
            rng = np.random.default_rng(key)

            bed, bed_names = build_bed(n, sr, pview, rng, seg_range_s=tuple(args.bed_seconds))
            bed *= gain_envelope(n, sr, rng, depth_db=args.drift_db)
            events, ev_names = add_events(n, sr, pview, rng, args.events_per_min, tuple(args.event_boost_db))
            noise = bed + events

            lp = hp = None
            if not args.no_channel_match:
                noise, hp, lp = band_limit(noise, sr, lo, hi)
            # tiny fades at the file edges to avoid clicks
            edge = min(int(0.05 * sr), n // 4)
            if edge > 0:
                fin, fout = fade_curves(edge)
                noise[:edge] *= fin
                noise[-edge:] *= fout
            noise_pow = float(np.mean(noise.astype(np.float64) ** 2) + EPS)

            for snr in args.snrs:
                stem = cf.stem if args.variants == 1 else f"{cf.stem}__v{v}"
                out_rel = Path(snr_dirname(snr)) / rel.parent / f"{stem}.wav"
                out_path = out_dir / out_rel
                g = np.sqrt(sp_pow / (noise_pow * 10 ** (snr / 10.0)))
                scaled_noise = noise * g
                mix = speech + scaled_noise
                peak = float(np.max(np.abs(mix))) if n else 0.0
                clip_scale = 1.0
                if peak > 0.99:  # scale whole mix down; SNR is preserved
                    clip_scale = 0.99 / peak
                    mix *= clip_scale
                measured = 10 * np.log10(sp_pow / (np.mean(scaled_noise.astype(np.float64) ** 2) + EPS))

                if out_path.exists() and not args.overwrite:
                    print(f"  [skip] exists: {out_rel}")
                else:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_path), mix.astype(np.float32), sr, subtype=subtype)
                    print(f"  [write] {out_rel} (SNR {measured:.1f} dB, {len(ev_names)} events)")

                rows.append({
                    "noisy_path": out_rel.as_posix(),
                    "source_file": rel.as_posix(),
                    "condition": snr_dirname(snr),
                    "target_snr_db": snr,
                    "measured_snr_db": round(float(measured), 2),
                    "variant": v,
                    "seed": args.seed,
                    "duration_s": round(n / sr, 3),
                    "sample_rate": sr,
                    "speech_active_frac": round(active_frac, 3),
                    "channel_highpass_hz": round(hp, 1) if hp else "",
                    "channel_lowpass_hz": round(lp, 1) if lp else "",
                    "clip_scale": round(clip_scale, 4),
                    "num_bed_clips": len(bed_names),
                    "num_events": len(ev_names),
                    "bed_clips": ";".join(bed_names),
                    "event_clips": ";".join(ev_names),
                })

    meta_csv = out_dir / "noise_mix_metadata.csv"
    with meta_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "noise_mix_metadata.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({**r, "args": vars(args)}) + "\n")
    used = len(pool.use_count)
    usable = len(noise_files) - len(pool.bad)
    print(f"\n[coverage] used {used} of {len(noise_files)} noise clips "
          f"({100.0 * used / len(noise_files):.1f}%); {len(pool.bad)} skipped as silent/short/unreadable")
    if used < usable:
        print(f"[coverage] to use more clips: increase --variants (now {args.variants}), "
              f"lower --bed-seconds, or raise --events-per-min")
    with (out_dir / "noise_clip_usage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise_file", "times_used"])
        for i, p in enumerate(noise_files):
            w.writerow([p.relative_to(noise_dir).as_posix(), "skipped" if i in pool.bad else pool.use_count.get(i, 0)])
    print(f"\n[done] {len(rows)} noisy files -> {out_dir}\n[done] metadata -> {meta_csv}")


if __name__ == "__main__":
    main()
