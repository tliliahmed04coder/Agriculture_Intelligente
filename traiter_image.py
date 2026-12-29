"""Détection de la maturité des fruits sur une photo.

Pour chaque image :
  - détecte les fruits par couleur (HSV) et forme (cercle) ;
  - classe chaque fruit en vert, tournant ou mûr ;
  - écrit une image annotée (une couleur par classe) et un résultat JSON.

Usage :
  python traiter_image.py photo.jpg --fruit olive
  python traiter_image.py dossier_photos --fruit tomate --sortie sorties
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
CLASSES = ("vert", "tournant", "mur")
COULEURS_AFFICHAGE = {"vert": (0, 200, 0), "tournant": (0, 165, 255), "mur": (0, 0, 255)}
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def charger_config(chemin: Path = RACINE / "config.json") -> Dict:
    return json.loads(chemin.read_text(encoding="utf-8"))


def redimensionner(image: np.ndarray, largeur_max: int) -> np.ndarray:
    """Réduit l'image si elle est trop large (plus rapide, moins de bruit)."""
    h, w = image.shape[:2]
    if w <= largeur_max:
        return image
    echelle = largeur_max / w
    return cv2.resize(image, (largeur_max, int(h * echelle)), interpolation=cv2.INTER_AREA)


def masque_classe(hsv: np.ndarray, plages: List) -> np.ndarray:
    """Pixels dont la couleur est dans l'une des plages HSV de la classe."""
    masque = np.zeros(hsv.shape[:2], np.uint8)
    for bas, haut in plages:
        masque |= cv2.inRange(hsv, np.array(bas, np.uint8), np.array(haut, np.uint8))
    noyau = np.ones((3, 3), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)
    return cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)


def trouver_fruits(image: np.ndarray, plages_fruit: Dict, detection: Dict) -> List[Dict]:
    """Retourne la liste des fruits : classe, centre (cx, cy) et rayon."""
    if image is None or image.size == 0:
        raise ValueError("image vide")
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2HSV)
    aire_max = detection["aire_max_fraction"] * w * h
    fruits = []
    for classe in CLASSES:
        masque = masque_classe(hsv, plages_fruit[classe])
        contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            aire = cv2.contourArea(c)
            perimetre = cv2.arcLength(c, True)
            if aire < detection["aire_min_px"] or aire > aire_max or perimetre == 0:
                continue
            if 4 * math.pi * aire / perimetre ** 2 < detection["circularite_min"]:
                continue
            (cx, cy), rayon = cv2.minEnclosingCircle(c)
            fruits.append({"classe": classe, "cx": float(cx), "cy": float(cy), "rayon": float(rayon)})
    return supprimer_doublons(fruits, detection["distance_doublon_fraction"])


def supprimer_doublons(fruits: List[Dict], fraction: float) -> List[Dict]:
    """Si deux cercles se chevauchent, on garde le plus grand."""
    gardes: List[Dict] = []
    for f in sorted(fruits, key=lambda x: x["rayon"], reverse=True):
        proche = any(math.hypot(f["cx"] - g["cx"], f["cy"] - g["cy"]) < fraction * max(f["rayon"], g["rayon"])
                     for g in gardes)
        if not proche:
            gardes.append(f)
    return gardes


def compter(fruits: List[Dict]) -> Dict[str, int]:
    return {c: sum(1 for f in fruits if f["classe"] == c) for c in CLASSES}


def verdict(comptes: Dict[str, int], recolte: Dict) -> Dict:
    """Décision de récolte. Recommandation seulement si assez de fruits et assez de fruits mûrs."""
    total = sum(comptes.values())
    ratio = comptes["mur"] / total if total else 0.0
    if total < recolte["min_fruits"]:
        decision = "pas assez de fruits pour décider"
    elif ratio >= recolte["ratio_mur"]:
        decision = "récolte à envisager (vérifier sur le terrain)"
    else:
        decision = "pas encore mûr"
    return {"total": total, "ratio_mur": round(ratio, 3), "decision": decision}


def annoter(image: np.ndarray, fruits: List[Dict]) -> np.ndarray:
    """Copie de l'image avec un cercle coloré par classe de maturité."""
    sortie = image.copy()
    for f in fruits:
        centre = (int(round(f["cx"])), int(round(f["cy"])))
        cv2.circle(sortie, centre, int(round(f["rayon"])), COULEURS_AFFICHAGE[f["classe"]], 2)
        cv2.putText(sortie, f["classe"], (centre[0] - 15, centre[1] - int(f["rayon"]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COULEURS_AFFICHAGE[f["classe"]], 1)
    return sortie


def traiter(chemin: Path, fruit: str, cfg: Dict, sortie: Path) -> Dict:
    """Traite une image : écrit l'image annotée et retourne le résultat."""
    image = cv2.imread(str(chemin))
    if image is None:
        raise ValueError(f"image illisible : {chemin.name}")
    image = redimensionner(image, cfg["detection"]["largeur_max_px"])
    fruits = trouver_fruits(image, cfg["fruits"][fruit], cfg["detection"])
    comptes = compter(fruits)
    resultat = {
        "image": chemin.name,
        "fruit": fruit,
        "comptes": comptes,
        **verdict(comptes, cfg["recolte"]),
    }
    sortie.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sortie / f"{chemin.stem}_annotee.jpg"), annoter(image, fruits))
    (sortie / f"{chemin.stem}_resultat.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")
    return resultat


def lister_images(cible: Path) -> List[Path]:
    if cible.is_file():
        return [cible]
    return sorted(p for p in cible.iterdir() if p.suffix.lower() in EXTENSIONS)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Maturité des fruits sur photo.")
    parser.add_argument("cible", type=Path, help="une image ou un dossier d'images")
    parser.add_argument("--fruit", choices=["olive", "tomate"], required=True)
    parser.add_argument("--sortie", type=Path, default=RACINE / "sorties")
    args = parser.parse_args(argv)

    if not args.cible.exists():
        print(f"Introuvable : {args.cible}")
        return 1
    cfg = charger_config()
    resultats = []
    for chemin in lister_images(args.cible):
        try:
            r = traiter(chemin, args.fruit, cfg, args.sortie)
        except ValueError as e:
            print(f"[ignoré] {e}")
            continue
        resultats.append(r)
        print(f"{r['image']} : vert={r['comptes']['vert']} tournant={r['comptes']['tournant']} "
              f"mur={r['comptes']['mur']} -> {r['decision']}")
    (args.sortie / "resultats.json").write_text(
        json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(resultats)} image(s) traitée(s). Résultats dans {args.sortie}")
    return 0 if resultats else 1


if __name__ == "__main__":
    sys.exit(main())
