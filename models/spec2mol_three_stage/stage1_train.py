# Paper Section 3.2: Stage 1 - Molecular Graph Tokenization.
from __future__ import annotations

# Stage1 directly reuses the existing mol VQ-VAE training implementation.
from models.mol_vqvae.train import main


if __name__ == "__main__":
    main()
