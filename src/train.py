"""Train selected members of the G6 Deep Ensemble on CPU."""
import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

from model import ReseauMOF, perte_nll

ROOT = Path(__file__).resolve().parent.parent
CONFIG = dict(epoques=50, taille_lot=1024, lr=1e-3, weight_decay=1e-4,
              graines=(101, 102, 103, 104, 105, 106), graine_melange=2026)
N_RESEAUX = len(CONFIG['graines'])


def entrainer_membre(numero, graine, X, Y, Y_ech, y_moy, y_et, dossier_modeles):
    """Train one independent network and save its best validation checkpoint."""
    torch.manual_seed(graine)
    reseau = ReseauMOF(X['entrainement'].shape[1])
    opt = torch.optim.AdamW(reseau.parameters(), lr=CONFIG['lr'],
                            weight_decay=CONFIG['weight_decay'])
    melange = torch.Generator().manual_seed(CONFIG['graine_melange'])
    n = len(X['entrainement'])
    meilleure_nll, meilleur_etat, meilleure_epoque = float('inf'), None, 0
    historique = []
    processus = psutil.Process()
    debut, cpu_debut = time.perf_counter(), processus.cpu_times()
    ram_max = processus.memory_info().rss

    for epoque in range(1, CONFIG['epoques'] + 1):
        reseau.train()
        ordre = torch.randperm(n, generator=melange)
        for i in range(0, n, CONFIG['taille_lot']):
            idx = ordre[i:i + CONFIG['taille_lot']]
            mu, var = reseau(X['entrainement'][idx])
            perte = perte_nll(mu, var, Y_ech['entrainement'][idx])
            opt.zero_grad()
            perte.backward()
            opt.step()

        reseau.eval()
        with torch.no_grad():
            mu_v, var_v = reseau(X['validation'])
            nll_v = perte_nll(mu_v, var_v, Y_ech['validation']).item()
            mae_v = ((mu_v * y_et + y_moy) - Y['validation']).abs().mean().item()
        historique.append(dict(membre=numero, epoque=epoque,
                               nll_validation=nll_v, mae_validation=mae_v))
        ram_max = max(ram_max, processus.memory_info().rss)
        if nll_v < meilleure_nll:
            meilleure_nll, meilleure_epoque = nll_v, epoque
            meilleur_etat = copy.deepcopy(reseau.state_dict())
        if epoque == 1 or epoque % 10 == 0:
            print(f'Reseau {numero}/{N_RESEAUX} | epoque {epoque:02d} | '
                  f'NLL validation {nll_v:.4f} | MAE validation {mae_v:.3f}', flush=True)

    duree = time.perf_counter() - debut
    cpu_fin = processus.cpu_times()
    temps_cpu = (cpu_fin.user - cpu_debut.user) + (cpu_fin.system - cpu_debut.system)
    if meilleur_etat is None:
        raise RuntimeError(f'Membre {numero}: aucune NLL de validation finie; verifier les donnees.')
    reseau.load_state_dict(meilleur_etat)
    torch.save(meilleur_etat, dossier_modeles / f'membre_{numero:02d}.pt')
    print(f'Reseau {numero} termine en {duree:.1f} s, meilleure epoque : {meilleure_epoque}', flush=True)
    resume = dict(membre=numero, graine=graine, meilleure_epoque=meilleure_epoque,
                  nll_validation=meilleure_nll, duree_s=duree,
                  coeurs_cpu_moyens=temps_cpu / duree, ram_max_mo=ram_max / 1e6)
    return resume, historique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--members', nargs='+', type=int, choices=range(1, 7),
                        default=list(range(1, 7)))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prepared', type=Path, default=ROOT / 'results' / 'jeux_prepares.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.members)) != len(args.members):
        parser.error('Threads positifs et numeros de membres distincts requis.')
    torch.set_num_threads(args.threads)
    print(f'Appareil: cpu | threads_torch: {torch.get_num_threads()} | membres: {args.members}', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    dossier_modeles = args.output / 'modeles'
    dossier_modeles.mkdir(exist_ok=True)

    # Load exactly the same prepared arrays in every container.
    with np.load(args.prepared, allow_pickle=False) as jeux:
        X = {p: torch.from_numpy(jeux[f'X_{p}']) for p in ('entrainement', 'validation')}
        Y = {p: torch.from_numpy(jeux[f'y_{p}']) for p in ('entrainement', 'validation')}
    # Preserve the notebook's target normalization (PyTorch std, correction=1).
    y_moy, y_et = float(Y['entrainement'].mean()), float(Y['entrainement'].std())
    if not np.isfinite(y_et) or y_et <= 0:
        raise ValueError('Ecart-type de la cible invalide.')
    for p in X:
        if not torch.isfinite(X[p]).all() or not torch.isfinite(Y[p]).all():
            raise ValueError(f'Donnees non finies dans {p}. Verifier prepare.py.')
    Y_ech = {p: (Y[p] - y_moy) / y_et for p in Y}

    debut_total = time.perf_counter()
    resumes, historiques = [], []
    for numero in args.members:
        resume, hist = entrainer_membre(numero, CONFIG['graines'][numero - 1],
                                        X, Y, Y_ech, y_moy, y_et, dossier_modeles)
        resumes.append(resume)
        historiques.extend(hist)
    duree_totale = time.perf_counter() - debut_total
    debit = 60 * len(args.members) / duree_totale
    resumes, historiques = pd.DataFrame(resumes), pd.DataFrame(historiques)
    print(resumes.round(3).to_string(index=False))
    print(f'Duree totale : {duree_totale:.1f} s | debit : {debit:.2f} reseaux/minute')
    resumes.to_csv(args.output / 'entrainement_resume.csv', index=False)
    historiques.to_csv(args.output / 'entrainement_historique.csv', index=False)
    (args.output / 'entrainement_total.json').write_text(json.dumps(dict(
        membres=args.members, threads=args.threads, duree_totale_s=duree_totale,
        debit_reseaux_min=debit, y_moy=y_moy, y_et=y_et, config=CONFIG), indent=2), encoding='utf-8')
    plt.figure(figsize=(7, 3.5))
    for m, h in historiques.groupby('membre'):
        plt.plot(h['epoque'], h['nll_validation'], label=f'Reseau {m}')
    plt.xlabel('Epoque'); plt.ylabel('NLL de validation'); plt.legend(); plt.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(args.output / 'courbes_apprentissage.png', dpi=150); plt.close()


if __name__ == '__main__':
    main()
