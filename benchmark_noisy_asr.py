#!/usr/bin/env python3
"""
Benchmark ASR quality on clean vs. noisy audio and collect metrics.

Inputs
------
* --clean-dir     original recordings (e.g. raw_wavs/)           -> condition "clean"
* --noisy-dir     output of scripts/add_realistic_noise.py        -> one condition per SNR
* --transcripts   ground truth CSV (use_case,transcript)

Each audio file is matched to its ground-truth row by file name
(e.g. "withdraw_money.wav" -> "Withdraw Money", "bank_issue.wav" ->
"Account Not Found / Bank Issue"). Use --mapping file.csv (columns:
file,use_case) to override if a name is ambiguous.

ASR backends
------------
* http  (default) - the project's OpenAI-compatible server endpoint
                    POST {url} with file/model/language (start the server first:
                    ./03_run_finetuned_server.sh or ./04_run_base_server.sh)
* nemo            - load a .nemo model directly (needs NeMo + GPU, run in container)

Metrics (per file and per condition)
------------------------------------
WER, CER, substitution/deletion/insertion rates, MER, WIL, WIP,
WER without number normalisation, numeric-entity accuracy (IDs, SSN digits,
phone endings, amounts), domain keyword recall, empty outputs, latency,
real-time factor, and degradation vs. clean (absolute and relative).

Outputs (in --out-dir)
----------------------
predictions.jsonl  per_file_metrics.csv  summary_by_condition.csv
summary.json       report.md

Example
-------
python3 scripts/benchmark_noisy_asr.py \
    --clean-dir raw_wavs --noisy-dir data/noisy_wavs \
    --transcripts data/inspira_transcripts.csv \
    --backend http --url http://localhost:8003/v1/audio/transcriptions \
    --tag finetuned --out-dir results/noise_benchmark/finetuned
"""
import argparse
import csv
import json
import re
import statistics
import sys
import time
import unicodedata
import urllib.request
import uuid
from pathlib import Path

import soundfile as sf

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}

DEFAULT_KEYWORDS = [
    "inspira", "financial", "member id", "social security", "debit card", "card",
    "withdraw", "verify", "verification", "code", "cobra", "coverage", "bank",
    "account", "profile", "address", "phone number", "email", "delivery",
    "secure link", "business days",
]

DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
               "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
def basic_norm(text):
    """Lowercase, unify quotes, drop punctuation (apostrophes merged)."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"<[a-z]{2}-[a-z]{2}>", " ", text)          # leaked language tags
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"(\w)'(\w)", r"\1\2", text)                 # that's -> thats
    text = text.replace("%", " percent ").replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def number_norm(text):
    """basic_norm + digits as single tokens, so 'two zero four three' == '2043' == '2 0 4 3'."""
    toks = []
    for t in basic_norm(text).split():
        if t in DIGIT_WORDS:
            toks.append(DIGIT_WORDS[t])
        elif t.isdigit():
            toks.extend(list(t))
        else:
            # split mixed tokens like 'abc123' -> 'abc 1 2 3'
            for part in re.findall(r"[a-z]+|\d", t):
                toks.append(part)
    return toks


def numeric_entities(tokens, min_len=3):
    """Runs of >= min_len consecutive digit tokens (member IDs, SSN-4, phone endings...)."""
    runs, cur = [], []
    for t in tokens + [""]:
        if t.isdigit():
            cur.append(t)
        else:
            if len(cur) >= min_len:
                runs.append("".join(cur))
            cur = []
    return runs


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def levenshtein(ref, hyp):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(ref, hyp)
    except ImportError:
        prev = list(range(len(hyp) + 1))
        for i in range(1, len(ref) + 1):
            cur = [i] + [0] * len(hyp)
            ri = ref[i - 1]
            for j in range(1, len(hyp) + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
            prev = cur
        return prev[-1]


def align_counts(ref, hyp):
    """Return (hits, substitutions, deletions, insertions) for token lists."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri, row, prow = ref[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prow[j] + 1, row[j - 1] + 1, prow[j - 1] + (ri != hyp[j - 1]))
    i, j, H, S, D, I = n, m, 0, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                H += 1
            else:
                S += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return H, S, D, I


def score(ref_text, hyp_text, keywords):
    r, h = number_norm(ref_text), number_norm(hyp_text)
    H, S, D, I = align_counts(r, h)
    N = max(len(r), 1)
    rb, hb = basic_norm(ref_text).split(), basic_norm(hyp_text).split()
    rc, hc = "".join(r), "".join(h)
    char_err = levenshtein(rc, hc)

    ref_ents = numeric_entities(r)
    # entity counts as correct only if it appears inside a contiguous digit run of the hypothesis
    hyp_runs = numeric_entities(h, min_len=1)
    ent_hit = sum(1 for e in ref_ents if any(e in run for run in hyp_runs))

    rj, hj = " " + " ".join(r) + " ", " " + " ".join(h) + " "
    kw_ref = [k for k in keywords if f" {k} " in rj]
    kw_hit = [k for k in kw_ref if f" {k} " in hj]

    return {
        "ref_words": len(r), "hyp_words": len(h),
        "hits": H, "subs": S, "dels": D, "ins": I,
        "wer": 100.0 * (S + D + I) / N,
        "sub_rate": 100.0 * S / N, "del_rate": 100.0 * D / N, "ins_rate": 100.0 * I / N,
        "mer": 100.0 * (S + D + I) / max(H + S + D + I, 1),
        "wil": 100.0 * (1 - (H / max(len(r), 1)) * (H / max(len(h), 1))) if h else 100.0,
        "wip": 100.0 * (H / max(len(r), 1)) * (H / max(len(h), 1)) if h else 0.0,
        "wer_no_numnorm": 100.0 * levenshtein(rb, hb) / max(len(rb), 1),
        "cer": 100.0 * char_err / max(len(rc), 1),
        "ref_chars": len(rc), "char_errors": char_err,
        "num_entities": len(ref_ents), "num_entities_correct": ent_hit,
        "num_entity_acc": (100.0 * ent_hit / len(ref_ents)) if ref_ents else None,
        "keywords_ref": len(kw_ref), "keywords_hit": len(kw_hit),
        "keyword_recall": (100.0 * len(kw_hit) / len(kw_ref)) if kw_ref else None,
        "missed_keywords": ";".join(k for k in kw_ref if k not in kw_hit),
        "empty_output": int(len(h) == 0),
    }


# --------------------------------------------------------------------------- #
# Ground truth matching
# --------------------------------------------------------------------------- #
def tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def match_use_case(stem, use_cases, mapping):
    stem = re.sub(r"__v\d+$", "", stem)
    if stem in mapping:
        return mapping[stem]
    st = tokens(stem.replace("_", " "))
    best, best_key = None, None
    for uc in use_cases:
        ut = tokens(uc)
        overlap = len(st & ut)
        if overlap == 0:
            continue
        key = (overlap / len(st), -len(ut - st))
        if best_key is None or key > best_key:
            best, best_key = uc, key
    if best is None or best_key[0] < 0.5:
        return None
    return best


# --------------------------------------------------------------------------- #
# ASR backends
# --------------------------------------------------------------------------- #
class HttpASR:
    def __init__(self, url, model, language, timeout):
        self.url, self.model, self.language, self.timeout = url, model, language, timeout

    def transcribe(self, path):
        boundary = uuid.uuid4().hex
        parts = []
        for k, v in (("model", self.model), ("language", self.language), ("response_format", "json")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{Path(path).name}"\r\n'
            f"Content-Type: audio/wav\r\n\r\n".encode() + Path(path).read_bytes() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.url, data=b"".join(parts), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        try:
            return json.loads(body).get("text", "")
        except json.JSONDecodeError:
            return body


class NemoASR:
    def __init__(self, model_path, language, device):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch
        import nemo.collections.asr as nemo_asr
        from evaluate_manifest import get_text, patch_prompt
        patch_prompt(language)
        self.torch, self.get_text, self.language = torch, get_text, language
        self.model = nemo_asr.models.ASRModel.restore_from(model_path, map_location=device).to(device).eval()
        for fn in ("set_default_prompt", "set_inference_prompt"):
            try:
                getattr(self.model, fn)(language)
            except Exception:
                pass

    def transcribe(self, path):
        with self.torch.no_grad():
            return self.get_text(self.model.transcribe([str(path)], batch_size=1, verbose=False))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def collect_jobs(args):
    jobs = []
    if not args.skip_clean:
        for p in sorted(Path(args.clean_dir).rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("."):
                jobs.append({"condition": "clean", "snr_db": None, "audio": p,
                             "source_file": p.relative_to(args.clean_dir).as_posix(), "measured_snr_db": None})
    if args.noisy_dir:
        nd = Path(args.noisy_dir)
        meta = nd / "noise_mix_metadata.csv"
        if meta.exists():
            for r in csv.DictReader(meta.open()):
                jobs.append({"condition": r["condition"], "snr_db": float(r["target_snr_db"]),
                             "audio": nd / r["noisy_path"], "source_file": r["source_file"],
                             "measured_snr_db": float(r["measured_snr_db"])})
        else:  # fallback: every sub-folder is a condition
            for p in sorted(nd.rglob("*")):
                if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("."):
                    cond = p.relative_to(nd).parts[0]
                    m = re.search(r"(-?\d+(?:\.\d+)?)dB", cond)
                    jobs.append({"condition": cond, "snr_db": float(m.group(1)) if m else None, "audio": p,
                                 "source_file": p.name, "measured_snr_db": None})
    if args.conditions:
        jobs = [j for j in jobs if j["condition"] in set(args.conditions)]
    return jobs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["condition"], []).append(r)

    def order(c):
        snr = groups[c][0]["snr_db"]
        return (0, 0) if c == "clean" else (1, -(snr if snr is not None else -999))

    summary = []
    for cond in sorted(groups, key=order):
        g = groups[cond]
        N = sum(r["ref_words"] for r in g) or 1
        S, D, I = (sum(r[k] for r in g) for k in ("subs", "dels", "ins"))
        ents, ents_ok = sum(r["num_entities"] for r in g), sum(r["num_entities_correct"] for r in g)
        kws, kws_ok = sum(r["keywords_ref"] for r in g), sum(r["keywords_hit"] for r in g)
        audio_s, proc_s = sum(r["duration_s"] for r in g), sum(r["latency_s"] for r in g)
        wers = [r["wer"] for r in g]
        summary.append({
            "condition": cond,
            "snr_db": g[0]["snr_db"],
            "measured_snr_db": mean([r["measured_snr_db"] for r in g]),
            "files": len(g),
            "errors": sum(1 for r in g if r.get("error")),
            "corpus_wer": 100.0 * (S + D + I) / N,
            "mean_wer": statistics.fmean(wers),
            "median_wer": statistics.median(wers),
            "worst_wer": max(wers),
            "sub_rate": 100.0 * S / N, "del_rate": 100.0 * D / N, "ins_rate": 100.0 * I / N,
            "corpus_cer": 100.0 * sum(r["char_errors"] for r in g) / (sum(r["ref_chars"] for r in g) or 1),
            "mean_mer": mean([r["mer"] for r in g]),
            "mean_wil": mean([r["wil"] for r in g]),
            "corpus_wer_no_numnorm": mean([r["wer_no_numnorm"] for r in g]),
            "num_entity_acc": (100.0 * ents_ok / ents) if ents else None,
            "keyword_recall": (100.0 * kws_ok / kws) if kws else None,
            "empty_outputs": sum(r["empty_output"] for r in g),
            "audio_hours": audio_s / 3600.0,
            "rtf": proc_s / audio_s if audio_s else None,
            "mean_latency_s": statistics.fmean(r["latency_s"] for r in g),
        })
    clean = next((s for s in summary if s["condition"] == "clean"), None)
    for s in summary:
        if clean:
            s["delta_wer_abs"] = s["corpus_wer"] - clean["corpus_wer"]
            s["delta_wer_rel_pct"] = (100.0 * s["delta_wer_abs"] / clean["corpus_wer"]) if clean["corpus_wer"] else None
        else:
            s["delta_wer_abs"] = s["delta_wer_rel_pct"] = None
    return summary


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_outputs(out_dir, rows, summary, args):
    per_file_cols = ["condition", "snr_db", "measured_snr_db", "source_file", "use_case", "audio", "duration_s",
                     "latency_s", "rtf", "wer", "cer", "sub_rate", "del_rate", "ins_rate", "mer", "wil", "wip",
                     "wer_no_numnorm", "ref_words", "hyp_words", "hits", "subs", "dels", "ins",
                     "num_entities", "num_entities_correct", "num_entity_acc", "keywords_ref", "keywords_hit",
                     "keyword_recall", "missed_keywords", "empty_output", "error"]
    with (out_dir / "per_file_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_file_cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    with (out_dir / "summary_by_condition.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    (out_dir / "summary.json").write_text(json.dumps(
        {"tag": args.tag, "backend": args.backend, "url": args.url if args.backend == "http" else None,
         "nemo_model": args.nemo_model, "language": args.language, "summary": summary}, indent=2))

    cols = [("condition", "Condition"), ("measured_snr_db", "SNR"), ("files", "Files"),
            ("corpus_wer", "WER%"), ("delta_wer_abs", "dWER"), ("corpus_cer", "CER%"),
            ("sub_rate", "Sub%"), ("del_rate", "Del%"), ("ins_rate", "Ins%"),
            ("num_entity_acc", "NumAcc%"), ("keyword_recall", "KW%"), ("empty_outputs", "Empty"), ("rtf", "RTF")]
    lines = [f"# ASR noise robustness benchmark - {args.tag}", "",
             f"- Backend: `{args.backend}` {args.url if args.backend == 'http' else args.nemo_model}",
             f"- Language: `{args.language}`", "",
             "| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for s in summary:
        lines.append("| " + " | ".join(fmt(s[k], 3 if k == "rtf" else 2) for k, _ in cols) + " |")
    lines += ["", "WER = corpus WER (total errors / total reference words) with number normalisation "
              "(\"two zero four three\" == \"2043\"). dWER = absolute WER increase vs clean. "
              "NumAcc = numeric entities (IDs, SSN digits, phone endings, amounts with >=3 digits) "
              "recognised exactly. KW = domain keyword recall.", "",
              "## Worst files per condition", ""]
    for s in summary:
        g = sorted((r for r in rows if r["condition"] == s["condition"]), key=lambda r: -r["wer"])[:3]
        lines.append(f"- **{s['condition']}**: " + ", ".join(f"{Path(r['source_file']).stem} ({r['wer']:.1f}%)" for r in g))
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-dir", default="raw_wavs")
    ap.add_argument("--noisy-dir", default="data/noisy_wavs")
    ap.add_argument("--transcripts", default="data/inspira_transcripts.csv")
    ap.add_argument("--mapping", help="Optional CSV with columns file,use_case to override name matching.")
    ap.add_argument("--backend", choices=["http", "nemo"], default="http")
    ap.add_argument("--url", default="http://localhost:8003/v1/audio/transcriptions")
    ap.add_argument("--model-name", default="nemotron-3.5-asr-streaming-0.6b", help="'model' field for the HTTP API.")
    ap.add_argument("--nemo-model", help="Path to .nemo file (backend=nemo).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--language", default="en-US")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--keywords", nargs="*", default=DEFAULT_KEYWORDS)
    ap.add_argument("--conditions", nargs="*", help="Only run these conditions, e.g. clean snr_10dB.")
    ap.add_argument("--skip-clean", action="store_true")
    ap.add_argument("--tag", default="asr", help="Name for this run (e.g. base / finetuned).")
    ap.add_argument("--out-dir", help="Default: results/noise_benchmark/<tag>")
    ap.add_argument("--no-resume", action="store_true", help="Re-transcribe even if predictions exist.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"results/noise_benchmark/{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = {r["use_case"].strip(): r["transcript"] for r in csv.DictReader(open(args.transcripts, encoding="utf-8-sig"))}
    mapping = {}
    if args.mapping:
        mapping = {Path(r["file"]).stem: r["use_case"].strip() for r in csv.DictReader(open(args.mapping))}
    keywords = [basic_norm(k) for k in args.keywords]
    keywords = [" ".join(number_norm(k)) for k in keywords]

    jobs = collect_jobs(args)
    if not jobs:
        sys.exit("No audio files found.")
    for j in jobs:
        j["use_case"] = match_use_case(Path(j["source_file"]).stem, gt.keys(), mapping)
    unmatched = sorted({j["source_file"] for j in jobs if not j["use_case"]})
    if unmatched:
        print(f"[warn] no ground truth for {unmatched} - skipped (use --mapping)", file=sys.stderr)
    jobs = [j for j in jobs if j["use_case"]]
    print("[info] file -> ground truth:")
    for sf_, uc in sorted({(j["source_file"], j["use_case"]) for j in jobs}):
        print(f"   {sf_:35s} -> {uc}")
    print(f"[info] {len(jobs)} jobs over conditions: {sorted({j['condition'] for j in jobs})}")

    pred_path = out_dir / "predictions.jsonl"
    cache = {}
    if pred_path.exists() and not args.no_resume:
        for line in pred_path.read_text().splitlines():
            if line.strip():
                p = json.loads(line)
                if not p.get("error"):
                    cache[p["audio"]] = p
        print(f"[info] resuming: {len(cache)} cached predictions")

    asr = HttpASR(args.url, args.model_name, args.language, args.timeout) if args.backend == "http" \
        else NemoASR(args.nemo_model, args.language, args.device)

    rows = []
    with pred_path.open("a") as pf:
        for i, j in enumerate(jobs, 1):
            audio = str(j["audio"])
            dur = sf.info(audio).duration
            if audio in cache:
                hyp, lat, err = cache[audio]["prediction"], cache[audio]["latency_s"], None
            else:
                t0 = time.perf_counter()
                try:
                    hyp, err = asr.transcribe(audio), None
                except Exception as e:
                    hyp, err = "", f"{type(e).__name__}: {e}"
                lat = time.perf_counter() - t0
                pf.write(json.dumps({"audio": audio, "condition": j["condition"], "prediction": hyp,
                                     "latency_s": lat, "error": err}, ensure_ascii=False) + "\n")
                pf.flush()
            m = score(gt[j["use_case"]], hyp, keywords)
            row = {**j, "audio": audio, "duration_s": dur, "latency_s": lat, "rtf": lat / dur if dur else None,
                   "prediction": hyp, "error": err, **m}
            rows.append(row)
            print(f"[{i}/{len(jobs)}] {j['condition']:>10s} {Path(audio).name:35s} "
                  f"WER {m['wer']:6.2f}% CER {m['cer']:6.2f}% RTF {row['rtf']:.3f}" + (f"  ERROR {err}" if err else ""))

    summary = summarise(rows)
    lines = write_outputs(out_dir, rows, summary, args)
    print("\n" + "\n".join(lines[:len(summary) + 7]))
    print(f"\n[done] results in {out_dir}/")


if __name__ == "__main__":
    main()
