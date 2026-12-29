import argparse, os, sqlite3, sys, time
from datetime import datetime, timezone
from pathlib import Path

RACINE = Path(__file__).resolve().parent
TABLES = ["mesures", "comptages", "detections", "alertes", "anomalies"]


def afficher_table(cx: sqlite3.Connection, nom: str, n: int):
    """Affiche les n dernières lignes d'une table sous forme de texte."""
    total = cx.execute(f"SELECT COUNT(*) FROM {nom}").fetchone()[0]
    lignes = cx.execute(f"SELECT * FROM {nom} ORDER BY rowid DESC LIMIT ?", (n,)).fetchall()
    
    print(f"\n--- {nom} ({total} lignes au total, {len(lignes)} affichées) ---")
    if not lignes:
        print("    (vide)")
        return

    # Affiche chaque ligne proprement
    for ligne in lignes:
        valeurs = []
        for k in ligne.keys():
            v = ligne[k]
            # Conversion du timestamp 'ts' en date UTC lisible
            if k == "ts" and isinstance(v, int):
                v = f"{v} ({datetime.fromtimestamp(v, timezone.utc):%d/%m %H:%M} UTC)"
            valeurs.append(f"{k}={v}")
        print("  | ".join(valeurs))


def afficher(base: Path, tables: list, n: int):
    """Ouvre la base en lecture seule (mode ro) et parcourt les tables."""
    if not base.exists():
        print(f"Base introuvable : {base}")
        return False
    
    # URI ?mode=ro garantit le mode lecture seule strict sans risque de modification
    uri = f"{base.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as cx:
        cx.row_factory = sqlite3.Row  # Accès aux colonnes par leur nom
        print(f"Base : {base.name} | Heure : {datetime.now():%H:%M:%S}")
        for nom in tables:
            afficher_table(cx, nom, n)
    return True


def main():
    """Gère la ligne de commande et le mode live optionnel (--suivi)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=RACINE / "sorties" / "donnees.sqlite")
    parser.add_argument("--table", choices=TABLES, action="append")
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--suivi", action="store_true", help="Rafraîchissement live toutes les 2s")
    args = parser.parse_args()

    tables = args.table or TABLES

    if not args.suivi:
        return 0 if afficher(args.base, tables, args.n) else 1

    # Boucle de suivi en temps réel (Mode Live)
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            afficher(args.base, tables, args.n)
            print("\n[Ctrl+C pour quitter]")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nArrêt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())