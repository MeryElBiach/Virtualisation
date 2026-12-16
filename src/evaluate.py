"""Evaluate all six checkpoints using the notebook's Deep Ensemble methodology."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import ReseauMOF

ROOT = Path(__file__).resolve().parent.parent


def predire(reseau, x, y_moy, y_et, taille=8192):
    reseau.eval()
    mus, vs = [], []
    with torch.no_grad():
        for i in range(0, len(x), taille):
            m, v = reseau(x[i:i+taille])
            mus.append(m)
            vs.append(v)
    return torch.cat(mus).numpy()*y_et+y_moy, torch.cat(vs).numpy()*y_et**2


def metriques(y, mu, var):
    err = mu - y
    denom = ((y-y.mean())**2).sum()
    return dict(mae=np.abs(err).mean(),
                rmse=np.sqrt((err**2).mean()),
                r2=1-(err**2).sum()/denom if denom else np.nan,
                couverture_95=(np.abs(err)<=1.96*np.sqrt(var)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=ROOT/'results'/'jeux_prepares.npz')
    parser.add_argument('--models-dir', type=Path, action='append', required=True,
                        help='Repeat for each directory containing .pt files.')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1: parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.prepared, allow_pickle=False) as z:
        y_train = torch.from_numpy(z['y_entrainement'])
        y_moy, y_et = float(y_train.mean()), float(y_train.std())
        if not np.isfinite(y_et) or y_et <= 0: raise ValueError('Invalid target scale')
        jeux = {p: (torch.from_numpy(z[f'X_{p}']), z[f'y_{p}'].astype('float64'), z[f'ids_{p}']) for p in ('interne','externe')}
        n_features = z['X_entrainement'].shape[1]
    membres = []
    for k in range(1,7):
        paths = [d/f'membre_{k:02d}.pt' for d in args.models_dir if (d/f'membre_{k:02d}.pt').is_file()]
        if len(paths)!=1: raise ValueError(f'Membre {k}: expected exactly one checkpoint, found {paths}')
        reseau = ReseauMOF(n_features)
        reseau.load_state_dict(torch.load(paths[0],map_location='cpu',weights_only=True))
        membres.append(reseau)
    lignes, predictions, corrections = [], {}, []
    for p,(x,y,ids) in jeux.items():
        res = [predire(r,x,y_moy,y_et) for r in membres]
        mus = np.stack([m for m,v in res]).astype('float64')
        vars_ = np.stack([v for m,v in res]).astype('float64')
        for k in range(6):
            lignes.append(dict(test=p, modele=f'Réseau {k+1}', **metriques(y,mus[k],vars_[k])))
        mu_ens = mus.mean(axis=0)
        var_alea = vars_.mean(axis=0)
        var_epi = mus.var(axis=0)
        var_tot = var_alea+var_epi
        lignes.append(dict(test=p,modele='Ensemble',**metriques(y,mu_ens,var_tot),desaccord=mus.std(axis=0).mean()))
        corr = np.maximum(mu_ens,0)
        corrections.append(dict(test=p,n_negatives=int((mu_ens<0).sum()),**metriques(y,corr,var_tot)))
        d = pd.DataFrame(dict(mof=ids,y_vrai=y,y_pred=mu_ens,ecart_type=np.sqrt(var_tot),
                              variance_aleatoire=var_alea,variance_epistemique=var_epi,y_pred_corrige=corr))
        predictions[p] = d
        d.to_csv(args.output/f'predictions_{p}.csv',index=False)
    metr = pd.DataFrame(lignes)
    metr.to_csv(args.output/'metriques.csv',index=False)
    pd.DataFrame(corrections).to_csv(args.output/'metriques_corrigees.csv',index=False)
    print(metr.round(3).to_string(index=False))
    print(pd.DataFrame(corrections).round(3).to_string(index=False))
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for ax,p in zip(axes,['interne','externe']):
        d=predictions[p]
        ax.scatter(d.y_vrai,d.y_pred,s=3,alpha=.3,color='#1F4E79')
        lim=[min(0,d.y_pred.min(),d.y_vrai.min()),max(d.y_vrai.max(),d.y_pred.max())]
        ax.plot(lim,lim,color='grey',lw=1)
        ax.set(title=f'Test {p}',xlabel='Valeur vraie (mmol/g)',ylabel='Valeur prédite (mmol/g)')
    fig.tight_layout();fig.savefig(args.output/'predictions_vs_verite.png',dpi=150);plt.close(fig)
    ext=predictions['externe'].copy()
    ext['valeur_prudente']=ext['y_pred_corrige']-1.96*ext['ecart_type']
    ext['mof_base']=ext['mof'].str.replace(r'_(clean|freeONLY|SL|manual|h|auto|b|neutral|min)$','',regex=True)
    classement=ext.sort_values('valeur_prudente',ascending=False).drop_duplicates('mof_base').reset_index(drop=True)
    classement.index+=1
    classement.to_csv(args.output/'classement_externe.csv',index_label='rang')
    vrai_ordre=classement.sort_values('y_vrai',ascending=False)['mof_base']
    ranks=[]
    for k in (10,50):
        n=min(k,len(classement))
        commun=len(set(classement['mof_base'].head(n)) & set(vrai_ordre.head(n)))
        ranks.append(dict(k=n,communs=commun))
        print(f'Top {n}: {commun}/{n}')
    pd.DataFrame(ranks).to_csv(args.output/'classement_topk.csv',index=False)

if __name__=='__main__': main()
