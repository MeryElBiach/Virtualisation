import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"


def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def main():

    # Charger les résultats des deux scénarios
    seq = load_json(ROOT / "sequential/benchmark.json")
    par = load_json(ROOT / "parallel/benchmark.json")

    # Vérifier que les conditions sont identiques
    for key in [
        "image_id",
        "prepared_sha256",
        "cpu_budget",
        "ram_budget_gib"
    ]:
        if seq[key] != par[key]:
            raise ValueError(f"Conditions différentes : {key}")

    t_seq = seq["wall_seconds"]
    t_par = par["wall_seconds"]

    # Comparaison de l'infrastructure
    resultats = pd.DataFrame([
        {
            "scenario": "Sequential",
            "duree_s": t_seq,
            "speedup": 1.0,
            "throughput_models_min": 6 * 60 / t_seq
        },
        {
            "scenario": "Parallel",
            "duree_s": t_par,
            "speedup": t_seq / t_par,
            "throughput_models_min": 6 * 60 / t_par
        }
    ])

    resultats.to_csv(
        ROOT / "comparaison_infrastructure.csv",
        index=False
    )

    print("\nComparaison infrastructure :")
    print(resultats.round(3))

    # Comparaison des performances prédictives
    seq_ml = pd.read_csv(
        ROOT / "evaluation/sequential/metriques.csv"
    )

    par_ml = pd.read_csv(
        ROOT / "evaluation/parallel/metriques.csv"
    )

    comparaison = seq_ml.merge(
        par_ml,
        on=["test", "modele"],
        suffixes=("_seq", "_par"),
        validate="one_to_one"
    )

    comparaison.to_csv(
        ROOT / "comparaison_ia.csv",
        index=False
    )

    print("\nComparaison Deep Ensemble :")
    print(comparaison[comparaison["modele"] == "Ensemble"])


if __name__ == "__main__":
    main()