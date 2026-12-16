"""Préparation des données G6, adaptée du notebook g6_deep_ensemble(1).ipynb."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")

# Les chemins sont relatifs à la racine du projet, même depuis src/.
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


# --- charger et fusionner les 3 fichiers ---
import numpy as np

ID = "MOF Name"

# 1) Lire les 3 fichiers en entier
geo  = pd.read_csv(RAW / "Geometry Descriptors Data.csv")
chem = pd.read_csv(RAW / "Chemical Descriptors Data.csv")
ads  = pd.read_csv(RAW / "Adsorption Labels Data.csv")

# 2) Vérifier qu'aucun MOF n'apparaît deux fois dans un même fichier
for nom, df in [("Géométrie", geo), ("Chimie", chem), ("Adsorption", ads)]:
    print(f"{nom:10s} | lignes : {len(df):,} | identifiants en double : {df[ID].duplicated().sum()}")

# 3) Repérer les colonnes présentes à la fois dans Géométrie et dans Chimie
communes = sorted((set(geo.columns) & set(chem.columns)) - {ID})
print("\nColonnes communes aux deux fichiers de descripteurs :", len(communes))

# 4) Vérifier que ces colonnes communes ont les mêmes valeurs dans les deux fichiers
if communes:
    g = geo.set_index(ID)[communes].apply(pd.to_numeric, errors="coerce")
    c = chem.set_index(ID).reindex(g.index)[communes].apply(pd.to_numeric, errors="coerce")
    identiques = np.isclose(g.to_numpy(), c.to_numpy(), equal_nan=True).all()
    print("Valeurs identiques dans les colonnes communes :", identiques)

# 5) Fusionner les 3 fichiers sur l'identifiant (en ne gardant qu'une fois les colonnes communes)
data = (geo
        .merge(chem.drop(columns=communes), on=ID, how="inner")
        .merge(ads, on=ID, how="inner"))

# 6) Donner des noms courts aux deux colonnes de méthane
data = data.rename(columns={
    "Methane Adsorption Performance under 5.8 Bar (mmol/g)": "q_5_8",
    "Methane Adsorption Performance under 65 Bar (mmol/g)": "q_65",
})

# 7) Résumé du tableau fusionné
n_desc = data.shape[1] - 3   # on retire l'identifiant et les 2 colonnes de méthane
print(f"\nTableau fusionné : {len(data):,} MOFs | {n_desc} descripteurs")
print("Mémoire utilisée :", round(data.memory_usage(deep=True).sum() / 1e9, 2), "Go")

# 8) Sauvegarder le tableau fusionné (plus rapide à recharger qu'un CSV)
data.to_parquet((RESULTS / "donnees_fusionnees.parquet"), index=False)
print("Sauvegardé dans results/donnees_fusionnees.parquet")

# Libérer la mémoire occupée par les 3 tableaux d'origine
del geo, chem, ads

# --- supprimer les colonnes vides ---
# 1) Repérer les colonnes "Unnamed" et vérifier qu'elles sont vraiment vides
vides = [c for c in data.columns if c.startswith("Unnamed")]
non_vides = [c for c in vides if data[c].notna().any()]
print("Colonnes 'Unnamed' :", len(vides), "| dont non vides :", len(non_vides))

# 2) Les supprimer
data = data.drop(columns=vides)
desc = [c for c in data.columns if c not in (ID, "q_5_8", "q_65")]
print("Descripteurs restants :", len(desc))

# 3) Réécrire le fichier Parquet, cette fois propre
data.to_parquet((RESULTS / "donnees_fusionnees.parquet"), index=False)
print("Fichier Parquet mis à jour.")

# --- calculer la cible et nettoyer ---
import matplotlib.pyplot as plt

# 1) Calculer la cible : la capacité de travail (en mmol/g)
data["y"] = data["q_65"] - data["q_5_8"]

# 2) Repérer les lignes incorrectes
cible_manquante = data[["q_5_8", "q_65"]].isna().any(axis=1)
negatives = (data["q_5_8"] < 0) | (data["q_65"] < 0) | (data["y"] < 0)
print("Cible manquante :", cible_manquante.sum())
print("Adsorption ou capacité négative :", negatives.sum())

# 3) Retirer ces lignes
data = data[~(cible_manquante | negatives)].reset_index(drop=True)
print(f"MOFs restants : {len(data):,}")

# 4) Vérifier les descripteurs : valeurs manquantes ou infinies
non_finies = (~np.isfinite(data[desc].to_numpy(dtype="float64"))).sum()
print("Cellules de descripteurs manquantes ou infinies :", non_finies)

# 5) Résumé de la cible
print("\nCapacité de travail (mmol/g) :")
print(data["y"].describe().round(3))

# 6) Graphique : répartition des capacités de travail
plt.figure(figsize=(7, 3.5))
plt.hist(data["y"], bins=60, color="#1F4E79")
plt.xlabel("Capacité de travail (mmol/g)")
plt.ylabel("Nombre de MOFs")
plt.title("Répartition de la cible")
plt.tight_layout()
plt.savefig((RESULTS / "repartition_cible.png"), dpi=150)
plt.close()

# 7) Sauvegarder les données nettoyées
data.to_parquet((RESULTS / "donnees_nettoyees.parquet"), index=False)
print("Sauvegardé dans results/donnees_nettoyees.parquet")

# --- diviser les données ---
# 1) Repérer les vrais MOFs (CoRE-MOF) grâce à la fin de leur nom
SUFFIXES_CORE = ("clean", "freeONLY", "SL", "manual", "h", "auto", "b", "neutral", "min")
suffixe = data[ID].str.extract(r"_([A-Za-z]+)$")[0]
data["origine"] = np.where(suffixe.isin(SUFFIXES_CORE), "CoRE-MOF", "hypothétique")
print(data["origine"].value_counts(), "\n")

# 2) Donner un même numéro de groupe aux MOFs qui ont exactement les mêmes descripteurs
data["groupe"] = pd.util.hash_pandas_object(data[desc], index=False).to_numpy()
taille_groupe = data.groupby("groupe")[ID].transform("size")
print("MOFs qui partagent leurs descripteurs avec un autre MOF :", int((taille_groupe > 1).sum()))

# 3) Écarter les MOFs hypothétiques identiques à un vrai MOF
groupes_core = set(data.loc[data["origine"] == "CoRE-MOF", "groupe"])
conflit = (data["origine"] == "hypothétique") & data["groupe"].isin(groupes_core)
print("Hypothétiques identiques à un vrai MOF (écartés) :", int(conflit.sum()))
data = data[~conflit].reset_index(drop=True)

# 4) Les vrais MOFs forment le test externe
data["partition"] = np.where(data["origine"] == "CoRE-MOF", "externe", "")

# 5) Les MOFs hypothétiques : répartition 80 / 10 / 10, groupe par groupe
SPLIT_SEED = 2026
hypo = data["origine"] == "hypothétique"
tailles = data.loc[hypo].groupby("groupe").size()
rng = np.random.default_rng(SPLIT_SEED)
ordre = rng.permutation(tailles.index.to_numpy())
cumul = (tailles.loc[ordre].cumsum() / tailles.sum()).to_numpy()
part = np.select([cumul <= 0.8, cumul <= 0.9], ["entrainement", "validation"], default="interne")
data.loc[hypo, "partition"] = data.loc[hypo, "groupe"].map(pd.Series(part, index=ordre)).to_numpy()

# 6) Vérifications
ordre_parts = ["entrainement", "validation", "interne", "externe"]
resume = data.groupby("partition")["y"].agg(n="size", moyenne="mean", ecart_type="std",
                                            minimum="min", maximum="max")
print(resume.loc[ordre_parts].round(3).to_string())
fuites = int(data.groupby("groupe")["partition"].nunique().gt(1).sum())
print("Groupes présents dans plusieurs partitions (doit être 0) :", fuites)

# 7) Sauvegarder
data.to_parquet((RESULTS / "donnees_partitionnees.parquet"), index=False)
print("Sauvegardé dans results/donnees_partitionnees.parquet")

# --- préparer les features ---
# 1) Retirer les colonnes constantes (même valeur pour tous les MOFs de l'entraînement)
train = data[data["partition"] == "entrainement"]
ecarts = train[desc].std()
constantes = ecarts[ecarts == 0].index.tolist()
features = [c for c in desc if c not in constantes]
print("Colonnes constantes retirées :", len(constantes))
print("Descripteurs retenus :", len(features))

# 2) Calculer la moyenne et l'écart-type de chaque colonne, UNIQUEMENT sur l'entraînement
moyennes = train[features].mean()
ecarts_types = train[features].std()

# 3) Standardiser chaque groupe avec ces mêmes valeurs
def preparer(partition):
    sous = data[data["partition"] == partition]
    X = ((sous[features] - moyennes) / ecarts_types).to_numpy(dtype="float32")
    y = sous["y"].to_numpy(dtype="float32")
    ids = sous[ID].to_numpy().astype(str)
    return X, y, ids

parties = ["entrainement", "validation", "interne", "externe"]
jeux = {p: preparer(p) for p in parties}
for p, (X, y, ids) in jeux.items():
    print(f"{p:13s} | X : {X.shape} | y : {y.shape}")

# 4) Vérification : dans l'entraînement, moyenne ≈ 0 et écart-type ≈ 1
X_tr = jeux["entrainement"][0]
print("\nMoyenne des colonnes (entraînement) :", round(float(X_tr.mean()), 4))
print("Écart-type moyen des colonnes (entraînement) :", round(float(X_tr.std(axis=0).mean()), 4))

# 5) Sauvegarder les tableaux prêts pour l'entraînement (ils serviront aussi dans Docker)
np.savez_compressed(
    (RESULTS / "jeux_prepares.npz"),
    **{f"X_{p}": jeux[p][0] for p in parties},
    **{f"y_{p}": jeux[p][1] for p in parties},
    **{f"ids_{p}": jeux[p][2] for p in parties},
)
pd.DataFrame({"descripteur": features,
              "moyenne": moyennes.values,
              "ecart_type": ecarts_types.values}).to_csv((RESULTS / "standardisation.csv"), index=False)
print("Sauvegardé : results/jeux_prepares.npz et results/standardisation.csv")
