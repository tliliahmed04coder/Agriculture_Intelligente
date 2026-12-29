"""Entraîne un classifieur sain / malade par espèce.

Dossiers attendus :
  dataset/olive/sain, dataset/olive/malade
  dataset/tomate/sain, dataset/tomate/malade

Sorties : modele/classifieur_olive.joblib, modele/classifieur_tomate.joblib
Usage : python entrainer.py
"""
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parent
DOSSIER_DATASET = RACINE / "images"
DOSSIER_MODELE = RACINE / "modele"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
ESPECES = ("olive", "tomate")
TAILLE = 128  # toutes les photos  ramenées à 128 x 128


def lire_image(chemin: Path):
    """Lit l'image même si le chemin contient des accents (Windows)."""
    donnees = np.fromfile(str(chemin), dtype=np.uint8)
    img = cv2.imdecode(donnees, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.resize(img, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA)


def caracteristiques(img):
    """Résume une image de fruit en nombres : couleur (HSV) et texture."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pixels = hsv.reshape(-1, 3)
    moyennes = pixels.mean(axis=0)
    ecarts = pixels.std(axis=0)
    histo_teinte = np.histogram(hsv[:, :, 0], bins=18, range=(0, 180))[0] / hsv[:, :, 0].size
    contours = cv2.Canny(gris, 50, 150).mean() / 255
    variance = cv2.Laplacian(gris, cv2.CV_64F).var()
    return np.concatenate([moyennes, ecarts, histo_teinte, [contours, variance]])


def charger_espece(espece: str):
    """Retourne X (caractéristiques) et y (0 = sain, 1 = malade) pour une espèce."""
    X, y = [], []
    for etiquette, dossier in ((0, "sain"), (1, "malade")):
        for chemin in sorted((DOSSIER_DATASET / espece / dossier).rglob("*")):
            if chemin.suffix.lower() not in EXTENSIONS:
                continue
            img = lire_image(chemin)
            if img is None:
                print(f"  illisible : {chemin.name}")
                continue
            X.append(caracteristiques(img))
            y.append(etiquette)
    return np.array(X), np.array(y)


def entrainer_espece(espece: str) -> bool:
    print(f"\n=== {espece} ===")
    X, y = charger_espece(espece)
    if len(X) < 10 or len(set(y)) < 2:
        print("Pas assez de photos : il faut au moins 10 photos, dans sain/ ET malade/.")
        return False
    print(f"{len(X)} photos : {np.sum(y == 0)} saines, {np.sum(y == 1)} malades")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y)
    modele = RandomForestClassifier(n_estimators=300, random_state=0, class_weight="balanced")
    modele.fit(X_train, y_train)

    print("Résultat sur des photos jamais vues pendant l'entraînement :")
    print(classification_report(y_test, modele.predict(X_test),
                                target_names=["sain", "malade"], zero_division=0))

    DOSSIER_MODELE.mkdir(exist_ok=True)
    chemin = DOSSIER_MODELE / f"classifieur_{espece}.joblib"
    joblib.dump(modele, chemin)
    print(f"Modèle sauvegardé : {chemin.name}")
    return True


def main():
    resultats = {espece: entrainer_espece(espece) for espece in ESPECES}
    print("\nBilan :", ", ".join(f"{e} {'OK' if ok else 'NON'}" for e, ok in resultats.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())