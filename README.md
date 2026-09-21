# AMCPy — Automatic Modulation Classification in Python

Classify BPSK, QPSK, 8PSK, 16QAM, 64QAM and WGN using 18 statistical
signal features and a PyTorch classifier. Read siggen binary batches directly,
reuse extracted features, and reproduce a saved model's preprocessing and split.

## Setup

Python 3.10 or newer is required. On Linux, create a separate environment if
this checkout already contains a Windows `.venv`:

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

The commands below run from the AMCPy project root. No new dependencies are
needed for binary input, feature caching or multiprocessing.

## Generate and run a siggen dataset

Use the sibling siggen project's existing headless executable, or substitute
the path to your own build. See siggen's README for its CMake build presets.
The batch output directory must not already exist.

```bash
../../siggen/build/headless/bin/siggen batch \
  --modulations BPSK QPSK 8-PSK 16-QAM 64-QAM WGN \
  --seeds 42 --snrs-db=-10,10,20 \
  --frame-size 2048 --frames-per-point 20 \
  --output-dir datasets/demo --format cf32

amcpy full --manifest datasets/demo/manifest.jsonl \
  --root runs/demo --epochs 3 --batch-size 32 --device cpu
```

This is an execution example, not an accuracy benchmark. Use more independent
frames and seeds for experiments. By default, training uses SNR >= 10 dB plus
WGN; evaluation uses all SNRs in the held-out frame groups.

Run stages separately to avoid repeating generation and extraction:

```bash
amcpy extract --manifest datasets/demo/manifest.jsonl --root runs/demo
amcpy plot --root runs/demo
amcpy train --root runs/demo --epochs 21 --optimizer adam --lr 0.001
amcpy eval --root runs/demo
amcpy quantize --root runs/demo
```

`eval` and `quantize` select the newest model unless an ID is supplied:

```bash
amcpy eval MODEL_ID --root runs/demo --device cpu
amcpy eval MODEL_ID --root runs/demo --mode training
amcpy quantize MODEL_ID --root runs/demo
```

`--mode training` evaluates only held-out SNRs matching the saved training
selection. Its reports use a `-training` suffix, preserving all-SNR reports.
Evaluation always reuses the saved scaler and split, and rejects a different
dataset. Copy the feature cache together with the checkpoint to relocate a run.
Re-extracting identical source data with the same feature version also preserves
its content-based identity, regardless of source paths.

## Binary input and cached features

siggen `--format cf32` writes headerless, interleaved I/Q IEEE-754 float32
components in little-endian order. Each complex sample occupies eight bytes.
The version-one batch manifest calls this wire format `cf32_le`.

```python
samples = np.fromfile(path, dtype="<c8")
```

The reader validates the manifest header, completion summary, frame records,
paths, byte counts, sample finiteness and labels. Linear frames need an explicit
finite SNR: generate them with `--snrs-db`. WGN has a null SNR and is generated
once per seed/frame, independent of the SNR list. It appears separately in
feature plots and evaluation metrics.

The manifest supplies labels and frame identities. Names such as `16-QAM` are
normalized to `16QAM`. The current classifier supports the six classes above;
unknown modulations are rejected rather than silently relabeled.

Extraction streams frames and saves:

```text
runs/demo/
├── calculated-features/
│   ├── features.npy       # (samples, 18), float32
│   └── metadata.json      # Classes, SNRs, groups, sample IDs, provenance, hashes
├── ann/model-ID.pt        # Weights, architecture, scaler, features and saved split
├── figures/              # Feature plots, training curves and held-out reports
└── arm-data/             # Quantized weights, graph and preprocessing metadata
```

Features are computed with complex128 intermediate values and cached as float32.
The loader opens `.npy` using memory mapping and validates its checksum. The
metadata completion marker detects interrupted replacements; extraction errors
before publishing leave the previous cache intact. Inputs containing nonfinite
values, zero-power frames or undefined feature values are rejected explicitly.
Exactly constant amplitude/frequency can make kurtosis undefined; these frames
are not silently assigned fabricated values.

Existing MAT files are already binary. The improvement is direct interoperability,
frame-wise access and avoiding six processes each loading the entire raw dataset.
A large number of small CF32 files can still incur filesystem overhead; measure
before adding a consolidated raw-signal cache.

## Training and reproducibility

- Features use public IDs **1 through 18**; the default is `2 4 6 8 12 14`.
  Use `--features 2 4 12` on `train`, `full` or `plot` to choose a subset.
- Split frame groups independently per class before fitting `StandardScaler`.
  siggen variants sharing `(waveform, seed, frame_index)` stay together across
  SNRs. At least two independent groups per present class are required.
- Fit the scaler only on eligible training rows. Use `--min-snr-db VALUE` or
  `--all-snrs` to control training SNRs. Held-out groups retain every SNR.
- Weight cross entropy inversely by training class frequency so WGN does not
  require duplicated samples to balance classes. The network returns logits.
- `--epochs`, `--batch-size`, `--lr`, `--dropout`, `--optimizer`, `--activation`,
  `--seed` and `--test-size` apply equally to `train` and `full`.
- `--device auto|cpu|cuda` controls training/evaluation. Saved architecture,
  scaler, class order and feature order are restored, not inferred from current
  defaults. Checkpoints use tensors and plain metadata with safe loading.
- The held-out split is reported during training and reused for SNR evaluation.
  If using those scores to tune hyperparameters, reserve a separate final test
  dataset in your experiment design. Bitwise training reproducibility across
  different hardware/PyTorch versions is not guaranteed.

Older checkpoints lack the required preprocessing contract and must be retrained.
Legacy MAT feature caches remain readable.

## Legacy MAT compatibility

Without `--manifest`, extraction reads `mat-data/all_modulations.mat` beneath
`--root` (the current directory by default). Each variable has shape
`(n_snr, n_frames, frame_size)`:

| Variable | Class |
|---|---|
| `signal_bpsk` | BPSK |
| `signal_qpsk` | QPSK |
| `signal_8psk` | 8PSK |
| `signal_qam16` | 16QAM |
| `signal_qam64` | 64QAM |
| `signal_noise` | WGN |

Defaults in `src/amcpy/config.py` are 16 SNR levels (-10 through 20 dB in steps
of two), 1,000 frames and 2,048 samples per frame. Each modulation variable is
loaded separately. Existing per-modulation feature MATs with shape
`(n_snr, n_frames, 18)` are accepted when no flat cache exists, including the
historical lowercase `wgn_features.mat` filename. For these files, matching
frame indices across SNRs are conservatively grouped together; original seed
provenance cannot be recovered. Historical WGN rows are preserved with null SNR.

```bash
amcpy train --epochs 3 --device cpu  # Reuse existing calculated-features/*.mat
amcpy full --epochs 3 --device cpu  # Re-extract from mat-data/all_modulations.mat
```

## Extraction performance

The default is sequential extraction. Add `--workers 4` to `extract` or `full`
to use one process pool with bounded batches. Worker exceptions propagate to
the CLI. Small datasets can be faster sequentially because process startup and
serialization cost more than the feature calculations.

Instantaneous quantities and higher-order moments are computed once per frame
and shared across the requested features. Existing feature formulas are retained;
this refactor does not constitute a new mathematical validation of cumulants.

## Fixed-point export

`quantize` uses only the saved, scaled training rows for calibration. It folds
BatchNorm into preceding Linear layers on an evaluation copy, removes Dropout,
and calibrates the remaining activation graph. Outputs are signed int16 weights
and biases in `w_and_b.mat`, operation order/ranges/Q formats in `w_and_b.json`,
and scaler/class/feature metadata in `preprocessing.json`.

Q formats use `M + N + 1 = 16`, with M excluding the sign bit. Values outside the
supported range are rejected instead of silently clipped. Python tests verify
folding parity and export ranges; firmware inference, accumulator arithmetic and
accuracy after fixed-point deployment have not been validated.

## Validation

```bash
python -m pytest
```

Tests cover CF32 integrity, cache identity, legacy layouts, sequential/parallel
parity, feature calculations, plots, grouped splits, saved inference, CLI options
and quantization. Set `SIGGEN_EXECUTABLE` to include real siggen interoperability;
the sibling `siggen/build/headless/bin/siggen` is also detected automatically.

## License

See [LICENSE](LICENSE).
