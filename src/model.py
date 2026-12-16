import torch
from torch import nn


class ReseauMOF(nn.Module):
    """Un membre du deep ensemble : prédit une moyenne mu et une variance sigma²."""

    def __init__(self, n_entrees, couches=(128, 64), plancher_variance=1e-4):
        super().__init__()
        # Le "corps" du réseau : deux couches cachées avec activation ReLU
        self.corps = nn.Sequential(
            nn.Linear(n_entrees, couches[0]), nn.ReLU(),
            nn.Linear(couches[0], couches[1]), nn.ReLU(),
        )
        # Deux "têtes" de sortie : une pour mu, une pour la variance
        self.sortie_mu = nn.Linear(couches[1], 1)
        self.sortie_var = nn.Linear(couches[1], 1)
        self.plancher = plancher_variance

    def forward(self, x):
        h = self.corps(x)
        mu = self.sortie_mu(h).squeeze(-1)
        # softplus rend la variance toujours positive ; le plancher évite une variance égale à 0
        var = nn.functional.softplus(self.sortie_var(h)).squeeze(-1) + self.plancher
        return mu, var


def perte_nll(mu, var, y):
    """Log-vraisemblance gaussienne négative (NLL), moyennée sur les MOFs."""
    return 0.5 * (torch.log(var) + (y - mu) ** 2 / var).mean()


