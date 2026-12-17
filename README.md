# IceDreamer and DPSI

Code and data for four-month Arctic sea-ice concentration forecasting.
The repository contains the forecasting implementation, DPSI process descriptions,
cached language features, response-training code and one real test example.

## Repository contents

| Path | Contents |
| --- | --- |
| `model.py`, `Model/` | IceDreamer forecasting model with uniform regional aggregation. |
| `train.py`, `predict.py`, `evaluation.py` | Training, inference and forecast evaluation. |
| `prepare_numerical.py` | Numerical preprocessing with training-period normalization. |
| `response_model.py`, `response_train.py` | Observation/semantic response training. |
| `data/` | DPSI text and structured records, cached features, masks and coordinates. |
| `examples/` | Actual input, observation and expected four-month forecast. |
| `native/` | Selective-scan CUDA source and the tested runtime-specific binary. |
| `reproduction/`, `results/` | Original study scripts and recorded experiment results. |

DPSI covers January 1979 through December 2022: 528 months and 4,224 cards,
with a pan-Arctic record and seven regional records per month.

## Setup

The verified runtime uses Python 3.10, PyTorch 2.1.2 and CUDA 11.8.

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install ./native/selective_scan
```

`environment.txt` records the original environment. The bundled prebuilt scan
binary is specific to the runtime recorded in `native/prebuilt/runtime.json`.

## Weights and packaged downloads

Download the weights from [release v0.2.0](https://github.com/cqh798/IceDreamer/releases/tag/v0.2.0).
All three original-format ZIP packages are also provided there:

- [IceDreamer_code.zip](https://github.com/cqh798/IceDreamer/releases/download/v0.2.0/IceDreamer_code.zip)
- [DPSI_data.zip](https://github.com/cqh798/IceDreamer/releases/download/v0.2.0/DPSI_data.zip)
- [IceDreamer_seed42_weights.zip](https://github.com/cqh798/IceDreamer/releases/download/v0.2.0/IceDreamer_seed42_weights.zip)

For a cloned repository, extract the weights ZIP separately and copy its
`IceDreamer_JSTARS_20261207/checkpoints/` directory into the repository root.
Alternatively, extract all three ZIPs together and work inside their shared folder.

## Run the example

```bash
python predict.py --input examples/input.npz --output forecast.npz
```

Input: 41 numerical channels on a 448 by 304 grid, with 12 monthly text-history
indices. Output: four monthly SIC fields on the same grid. Cached text features
support inference without downloading the original language encoder.

See `README.txt` for numerical-data preparation and training commands.
`replay_validation.json` records the original release's exact example replay.
The raw gridded SIC, ERA5 and ORAS5 fields and the full language-model weights
are obtained separately; `data/` contains the derived corpus and example inputs.

Third-party implementations and observation products are listed in
`THIRD_PARTY_NOTICES.txt`; their original notices are retained.
