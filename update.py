python3 /Users/nikita/Documents/nemotron_finetuned_updated/scripts/add_realistic_noise.py \
  --noise-dir . \
  --clean-dir /Users/nikita/Documents/nemotron_finetuned_updated/raw_wavs \
  --out-dir /Users/nikita/Documents/nemotron_finetuned_updated/data/noisy_wavs \
  --snrs 20 15 10 5 0 --seed 1234

pip install numpy scipy soundfile

