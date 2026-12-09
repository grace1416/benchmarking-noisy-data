python3 /Users/nikita/Documents/nemotron_finetuned_updated/scripts/add_realistic_noise.py \
  --noise-dir . \
  --clean-dir /Users/nikita/Documents/nemotron_finetuned_updated/raw_wavs \
  --out-dir /Users/nikita/Documents/nemotron_finetuned_updated/data/noisy_wavs \
  --snrs 20 15 10 5 0 --seed 1234

pip install numpy scipy soundfile


python "C:\path\to\nemotron_finetuned_updated\scripts\benchmark_noisy_asr.py" --clean-dir "C:\path\to\nemotron_finetuned_updated\raw_wavs" --noisy-dir "C:\path\to\nemotron_asr_new\noisy_wav" --transcripts "C:\path\to\nemotron_finetuned_updated\data\inspira_transcripts.csv" --conditions clean snr_10dB --tag smoke --out-dir "C:\path\to\nemotron_asr_new\results\smoke"
python "C:\path\to\nemotron_finetuned_updated\scripts\benchmark_noisy_asr.py" --clean-dir "C:\path\to\nemotron_finetuned_updated\raw_wavs" --noisy-dir "C:\path\to\nemotron_asr_new\noisy_wav" --transcripts "C:\path\to\nemotron_finetuned_updated\data\inspira_transcripts.csv" --tag finetuned --out-dir "C:\path\to\nemotron_asr_new\results\finetuned"
