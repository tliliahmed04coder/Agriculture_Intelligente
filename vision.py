from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np


CLASSES_MALADIES = ("saine", "tache_brune", "chlorose", "necrose")


def detecter_maladies(
    image_bgr: np.ndarray,
    aire_feuille_min: float = 5000.0,
    aire_lesion_min: float = 30.0,
    circularite_min: float = 0.15,
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Détecte les zones malades sur une feuille d'olivier.

    Retourne :
    - une liste de lésions détectées ;
    - un dictionnaire de mesures globales (surface feuille, surface malade, sévérité).
    """

    if image_bgr is None:
        raise ValueError("Image invalide")

    # 1. Prétraitement : réduction du bruit + HSV
    image_floue = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(image_floue, cv2.COLOR_BGR2HSV)

    # 2. Masque de feuille verte
    bas_vert = np.array([30, 40, 40], dtype=np.uint8)
    haut_vert = np.array([90, 255, 255], dtype=np.uint8)
    masque_feuille = cv2.inRange(hsv, bas_vert, haut_vert)

    # Nettoyage du masque de feuille
    noyau = np.ones((5, 5), dtype=np.uint8)
    masque_feuille = cv2.morphologyEx(
        masque_feuille, cv2.MORPH_CLOSE, noyau
    )
    masque_feuille = cv2.morphologyEx(
        masque_feuille, cv2.MORPH_OPEN, noyau
    )

    aire_feuille = float(cv2.countNonZero(masque_feuille))

    if aire_feuille < aire_feuille_min:
        return [], {
            "aire_feuille": aire_feuille,
            "aire_malade": 0.0,
            "severite": 0.0,
            "nombre_lesions": 0.0,
        }

    # 3. Masques de symptômes
    plages_symptomes = {
        "tache_brune": [
            ([5, 80, 40], [25, 255, 200]),       # brun / brun clair
        ],
        "necrose": [
            ([0, 0, 0], [180, 255, 70]),         # zones très sombres / noires
        ],
        "chlorose": [
            ([20, 40, 180], [35, 160, 255]),      # jaune pâle / jaune
        ],
    }

    lesions = []

    for classe, plages in plages_symptomes.items():
        masque_maladie = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for bas, haut in plages:
            masque_partiel = cv2.inRange(
                hsv,
                np.array(bas, dtype=np.uint8),
                np.array(haut, dtype=np.uint8),
            )
            masque_maladie |= masque_partiel

        # On ne garde que les symptômes situés sur la feuille
        masque_maladie = cv2.bitwise_and(
            masque_maladie, masque_feuille
        )

        # 4. Nettoyage morphologique
        masque_maladie = cv2.morphologyEx(
            masque_maladie, cv2.MORPH_OPEN, noyau
        )
        masque_maladie = cv2.morphologyEx(
            masque_maladie, cv2.MORPH_CLOSE, noyau
        )

        contours, _ = cv2.findContours(
            masque_maladie,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            aire = cv2.contourArea(contour)

            if aire < aire_lesion_min:
                continue

            perimetre = cv2.arcLength(contour, True)

            if perimetre == 0:
                continue

            circularite = 4 * np.pi * aire / (perimetre ** 2)

            if circularite < circularite_min:
                continue

            x, y, largeur, hauteur = cv2.boundingRect(contour)

            # 5. Caractéristiques de la lésion
            masque_contour = np.zeros(
                masque_maladie.shape, dtype=np.uint8
            )
            cv2.drawContours(
                masque_contour, [contour], -1, 255, -1
            )

            pixels_lesion = hsv[masque_contour == 255]

            teinte_moyenne = float(np.mean(pixels_lesion[:, 0]))
            saturation_moyenne = float(np.mean(pixels_lesion[:, 1]))
            valeur_moyenne = float(np.mean(pixels_lesion[:, 2]))

            lesions.append(
                {
                    "classe": classe,
                    "aire": float(aire),
                    "circularite": float(circularite),
                    "x": int(x),
                    "y": int(y),
                    "largeur": int(largeur),
                    "hauteur": int(hauteur),
                    "teinte_moyenne": teinte_moyenne,
                    "saturation_moyenne": saturation_moyenne,
                    "valeur_moyenne": valeur_moyenne,
                }
            )

    # 6. Indicateurs globaux
    aire_malade = float(
        sum(lesion["aire"] for lesion in lesions)
    )

    severite = 0.0

    if aire_feuille > 0:
        severite = min(1.0, aire_malade / aire_feuille)

    mesures = {
        "aire_feuille": aire_feuille,
        "aire_malade": aire_malade,
        "severite": severite,
        "nombre_lesions": float(len(lesions)),
    }

    return lesions, mesures


def classifier_severite(severite: float) -> str:
    """Convertit la proportion de surface malade en niveau de sévérité."""

    if severite < 0.02:
        return "saine"

    if severite < 0.10:
        return "faible"

    if severite < 0.25:
        return "moderee"

    return "elevee"


def compter_lesions(lesions: List[Dict]) -> Dict[str, int]:
    """Compte les lésions par type de symptôme."""

    return {
        classe: sum(
            1 for lesion in lesions if lesion["classe"] == classe
        )
        for classe in CLASSES_MALADIES
        if classe != "saine"
    }


def visualiser_maladies(
    image_bgr: np.ndarray,
    lesions: List[Dict],
    mesures: Dict[str, float],
) -> np.ndarray:
    """Dessine les lésions détectées sur l'image."""

    image_resultat = image_bgr.copy()

    couleurs = {
        "tache_brune": (0, 165, 255),   # orange
        "necrose": (0, 0, 255),         # rouge
        "chlorose": (0, 255, 255),      # jaune
    }

    for lesion in lesions:
        couleur = couleurs.get(
            lesion["classe"], (255, 255, 255)
        )

        x = lesion["x"]
        y = lesion["y"]
        largeur = lesion["largeur"]
        hauteur = lesion["hauteur"]

        cv2.rectangle(
            image_resultat,
            (x, y),
            (x + largeur, y + hauteur),
            couleur,
            2,
        )

        texte = (
            f"{lesion['classe']} "
            f"{lesion['aire']:.0f}px"
        )

        cv2.putText(
            image_resultat,
            texte,
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            couleur,
            1,
            cv2.LINE_AA,
        )

    niveau = classifier_severite(mesures["severite"])

    cv2.putText(
        image_resultat,
        f"Severite: {mesures['severite'] * 100:.1f}% ({niveau})",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return image_resultat


# ==========================================
# TEST DIRECT
# ==========================================

if __name__ == "__main__":
    nom_image = "train/train_olive_feuille_0001.jpg"

    image = cv2.imread(nom_image)

    if image is None:
        print(f"[ERREUR] Image introuvable : {nom_image}")
    else:
        lesions, mesures = detecter_maladies(
            image,
            aire_feuille_min=5000,
            aire_lesion_min=30,
            circularite_min=0.15,
        )

        print("Lésions détectées :")
        print(lesions)

        print("\nMesures globales :")
        print(mesures)

        print("\nComptage des lésions :")
        print(compter_lesions(lesions))

        print(
            "\nNiveau de sévérité :",
            classifier_severite(mesures["severite"]),
        )

        image_annotee = visualiser_maladies(
            image, lesions, mesures
        )

        cv2.imshow("Detection Maladies", image_annotee)
        cv2.waitKey(0)
        cv2.destroyAllWindows()