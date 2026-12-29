"""Pour chaque image d'un dossier, dit si les fruits sont VERTS, TOURNANTS ou MÛRS.

Analyse seulement la couleur (maturité). Ce script ne détecte PAS les maladies.

Utilisation :
  python verdict_maturite.py              # analyse les images du dossier DOSSIER_IMAGES
  python verdict_maturite.py mes_photos   # ou un autre dossier

Résultat : une ligne par image + copies annotées dans le dossier 'resultats'.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

DOSSIER_IMAGES = Path("train")         # dossier des images à analyser
DOSSIER_RESULTATS = Path("resultats")  # copies des images avec les fruits entourés
EXTENSIONS = {".jpg", ".jpeg", ".png"}

AIRE_MIN_PX = 30          # une tache plus petite n'est pas un fruit
AIRE_MAX_FRACTION = 0.05  # une tache plus grande que 5 % de l'image n'est pas un fruit (feuillage)
CIRCULARITE_MIN = 0.4     # une tache trop allongée n'est pas un fruit

# Plages de couleur HSV (teinte, saturation, luminosité) : celles de l'olivier dans config.json.
# Elles sont choisies pour NE PAS attraper le feuillage. Si vos photos sont différentes, ajustez-les.
PLAGES = {
    "vert":     [((35, 100, 120), (70, 255, 255))],
    "tournant": [((5, 120, 120), (25, 255, 255))],
    "mur":      [((0, 0, 0), (179, 255, 62))],
}
COULEUR_CERCLE = {"vert": (0, 255, 0), "tournant": (0, 165, 255), "mur": (0, 0, 255)}
NOM_VERDICT = {"vert": "VERT", "tournant": "TOURNANT", "mur": "MÛR"}


def trouver_fruits(image):
    """Retourne la liste des fruits trouvés : (classe, centre x, centre y, rayon)."""
    hauteur, largeur = image.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2HSV)
    noyau = np.ones((3, 3), np.uint8)
    fruits = []

    for classe, plages in PLAGES.items():
        masque = np.zeros((hauteur, largeur), np.uint8)
        for bas, haut in plages:
            masque |= cv2.inRange(hsv, np.array(bas, np.uint8), np.array(haut, np.uint8))
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)
        contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            aire = cv2.contourArea(contour)
            perimetre = cv2.arcLength(contour, True)
            if aire < AIRE_MIN_PX or aire > AIRE_MAX_FRACTION * largeur * hauteur or perimetre == 0:
                continue
            if 4 * np.pi * aire / perimetre ** 2 < CIRCULARITE_MIN:
                continue
            (cx, cy), rayon = cv2.minEnclosingCircle(contour)
            fruits.append((classe, int(cx), int(cy), int(rayon)))
    return fruits


def verdict(fruits):
    """La classe la plus nombreuse décide. Retourne (classe ou None, comptes par classe)."""
    comptes = {classe: sum(1 for f in fruits if f[0] == classe) for classe in PLAGES}
    if sum(comptes.values()) == 0:
        return None, comptes
    return max(comptes, key=comptes.get), comptes


def main():
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else DOSSIER_IMAGES
    if not dossier.is_dir():
        print(f"Dossier introuvable : {dossier}")
        return

    images = sorted(p for p in dossier.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not images:
        print(f"Aucune image dans '{dossier}'.")
        return

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    for chemin in images:
        image = cv2.imread(str(chemin))
        if image is None:
            print(f"{chemin.name} : image illisible")
            continue

        fruits = trouver_fruits(image)
        classe, comptes = verdict(fruits)
        resultat = "aucun fruit détecté" if classe is None else NOM_VERDICT[classe]
        print(f"{chemin.name} : {resultat}  "
              f"(vert={comptes['vert']}, tournant={comptes['tournant']}, mur={comptes['mur']})")

        for classe_fruit, cx, cy, rayon in fruits:
            cv2.circle(image, (cx, cy), rayon, COULEUR_CERCLE[classe_fruit], 2)
        cv2.imwrite(str(DOSSIER_RESULTATS / chemin.name), image)

    print(f"\n{len(images)} image(s) analysée(s). Images annotées dans '{DOSSIER_RESULTATS}'.")


if __name__ == "__main__":
    main()
