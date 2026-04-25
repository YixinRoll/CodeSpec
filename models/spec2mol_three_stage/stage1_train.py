from __future__ import annotations

# Stage1 directly reuses the existing mol VQ-VAE training implementation.
from models.mol_vqvae.train import main


if __name__ == "__main__":
    main()
