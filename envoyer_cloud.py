"""Envoie vers ThingsBoard Cloud :
  - les mesures capteurs et comptages depuis sorties/donnees.sqlite (courbes existantes, inchangées) ;
  - les pourcentages de maladie depuis sorties/resultats.csv (pourcentage_bon_etat, pourcentage_malade).

Un point par requête HTTPS. Token dans .env (TB_TOKEN), jamais dans le code.

Usage :
  python envoyer_cloud.py --verifier    # affiche sans envoyer
  python envoyer_cloud.py --test        # envoie seulement le premier point
  python envoyer_cloud.py               # envoie tout
"""
import csv
import json
import os
import sqlite3
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ------------------------------------------------------------- 1. ATTRIBUTS
RACINE = Path(__file__).resolve().parent
FICHIER_BASE = RACINE / "sorties" / "donnees.sqlite"
FICHIER_CSV = RACINE / "sorties" / "resultats.csv"
CHAMPS_MALADIE = ["pourcentage_bon_etat", "pourcentage_malade"]
TENTATIVES = 3


# ------------------------------------------------------------- 2. FONCTIONS
def charger_env():
    """Lit TB_TOKEN dans .env. N'affiche jamais la valeur."""
    chemin = RACINE / ".env"
    if not chemin.exists():
        return
    for ligne in chemin.read_text(encoding="utf-8-sig").splitlines():
        ligne = ligne.strip()
        if ligne and not ligne.startswith("#") and "=" in ligne:
            cle, valeur = ligne.split("=", 1)
            os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def messages_capteurs():
    """Mesures et comptages de la base SQLite (courbes existantes)."""
    if not FICHIER_BASE.exists():
        return []
    requete = """
        SELECT m.ts, m.temp_c, m.hum_pct, m.sol_pct,
               c.vert, c.tournant, c.mur
        FROM mesures m
        LEFT JOIN comptages c ON c.site = m.site AND c.ts = m.ts
        ORDER BY m.ts
    """
    messages = []
    with sqlite3.connect(FICHIER_BASE) as con:
        for ts, temp, hum, sol, vert, tournant, mur in con.execute(requete):
            valeurs = {"temp_c": temp, "hum_pct": hum, "sol_pct": sol}
            if vert is not None:
                valeurs.update({"fruits_verts": vert, "fruits_tournants": tournant, "fruits_murs": mur})
            valeurs = {k: float(v) for k, v in valeurs.items() if v is not None}
            if valeurs:
                messages.append({"ts": int(ts) * 1000, "values": valeurs})
    return messages


def messages_maladies():
    """Pourcentages de maladie du CSV. Une case vide n'est jamais envoyée."""
    if not FICHIER_CSV.exists():
        return []
    messages = []
    with FICHIER_CSV.open(encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            valeurs = {c: float(ligne[c]) for c in CHAMPS_MALADIE if ligne.get(c, "").strip() != ""}
            if valeurs:
                messages.append({"ts": int(float(ligne["ts"])) * 1000, "values": valeurs})
    return messages


def url_telemetrie(hote: str, token: str) -> str:
    """mqtt.eu.thingsboard.cloud -> https://eu.thingsboard.cloud/api/v1/<token>/telemetry"""
    site = hote[len("mqtt."):] if hote.startswith("mqtt.") else hote
    return f"https://{site}/api/v1/{token}/telemetry"


def contexte_tls():
    contexte = ssl.create_default_context()
    ca = RACINE / "tb-cloud-root-ca.pem"
    if ca.exists():
        contexte.load_verify_locations(cafile=str(ca))
    return contexte


def envoyer_point(url, contexte, message) -> bool:
    """Envoie un point. Réessaie jusqu'à TENTATIVES fois. False si échec."""
    corps = json.dumps(message).encode("utf-8")
    for essai in range(1, TENTATIVES + 1):
        requete = urllib.request.Request(url, data=corps,
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(requete, timeout=30, context=contexte) as rep:
                if 200 <= rep.status < 300:
                    return True
        except urllib.error.HTTPError as erreur:
            if erreur.code in (401, 403):
                print(f"Refusé (HTTP {erreur.code}) : vérifiez TB_TOKEN dans .env.")
                sys.exit(1)
            print(f"  erreur HTTP {erreur.code} (essai {essai}/{TENTATIVES})")
        except (urllib.error.URLError, OSError) as erreur:
            print(f"  erreur réseau (essai {essai}/{TENTATIVES}) : {erreur}")
        time.sleep(3)
    return False


# ------------------------------------------------------------- 3. MAIN
def main():
    args = sys.argv[1:]

    messages = messages_capteurs() + messages_maladies()
    messages.sort(key=lambda m: m["ts"])
    if not messages:
        print("Aucune donnée à envoyer (ni base, ni CSV).")
        return 1
    if "--maladies" in args:
        messages = messages_maladies()
    if "--test" in args:
        messages = messages[:1]

    print(f"{len(messages)} point(s) préparé(s). Exemple : {json.dumps(messages[0])}")
    if "--verifier" in args:
        print("Mode vérification : rien n'a été envoyé.")
        return 0

    charger_env()
    token = os.environ.get("TB_TOKEN", "").strip()
    if not token:
        print("TB_TOKEN absent ou vide dans .env.")
        return 1

    with (RACINE / "config.json").open(encoding="utf-8") as f:
        hote = json.load(f)["cloud"]["hote"]
    url = url_telemetrie(hote, token)
    contexte = contexte_tls()

    for i, message in enumerate(messages, 1):
        if not envoyer_point(url, contexte, message):
            print(f"Échec au point {i}/{len(messages)} : {json.dumps(message)}")
            return 1
        time.sleep(0.2)
    print(f"{len(messages)} point(s) envoyé(s) à ThingsBoard Cloud.")
    return 0


if __name__ == "__main__":
    sys.exit(main())