# CodeSpec

Code for three-stage spectrum-to-molecule generation with a molecular VQ tokenizer, a spectral VQ encoder, and a spectrum-to-molecular-token translator.

## Setup

```bash
conda create -n codespec python=3.12 -y
conda activate codespec
pip install -r requirements.txt
```

Install the CUDA build of PyTorch appropriate for your system when GPU support is required.

## Data

Prepare a pandas pickle containing:

- `smiles`: molecular SMILES strings;
- `ir` and/or `raman`: one-dimensional float spectra.

The dataset is split deterministically into 90%/5%/5% train/validation/test partitions with seed 42. Dataset files and checkpoints are not included in this repository.

## Run

Replace the example paths and modality as needed.

```bash
# Stage 1: molecular tokenizer-assembler
python models/mol_vqvae/train.py \
  --data_path data/dataset.pkl \
  --cache_path data/cache/graph_cache.pt \
  --save_dir checkpoints/stage1

# Stage 2: spectral VQ-VAE
python models/spec2mol_three_stage/stage2_train.py \
  --data_path data/dataset.pkl \
  --spectra_modalities ir \
  --save_dir checkpoints/stage2

# Stage 3: spectrum-to-molecular-token translator
python models/spec2mol_three_stage/stage3_train.py \
  --data_path data/dataset.pkl \
  --spectra_modalities ir \
  --mol_ckpt checkpoints/stage1/best.pt \
  --stage2_ckpt checkpoints/stage2/best.pt \
  --mol_token_cache_path data/cache/mol_tokens.pt \
  --save_dir checkpoints/stage3

# Evaluation
python models/spec2mol_three_stage/stage3_evaluate.py \
  --data_path data/dataset.pkl \
  --spectra_modalities ir \
  --mol_ckpt checkpoints/stage1/best.pt \
  --stage2_ckpt checkpoints/stage2/best.pt \
  --mol_token_cache_path data/cache/mol_tokens.pt \
  --stage3_ckpt checkpoints/stage3/best.pt \
  --topk_values 1,3,5
```

## License

MIT
