"""Pourcentage de fruits en bon état et malades par image (olive / tomate).     # Docstring : décrit à quoi sert le script
                                                                                # (ligne vide : aucun effet sur le programme)
Méthode : découpe les fruits, puis compte la part de taches brun foncé sur chacun.   # Principe : chaque fruit est isolé, puis on mesure ses taches
Pas d'entraînement nécessaire.                                                  # Aucun modèle n'est appris : on utilise des seuils de couleur fixes

Le nom du dossier 'sain' ou 'malade' sert d'étiquette réelle : à la fin,        # Le nom du dossier donne la bonne réponse, pour mesurer le score
le script affiche le pourcentage de photos bien classées (évaluation honnête).  # Score = photos où la décision du script = la réponse du dossier
"""                                                                             # Fin de la docstring
import csv                                                                      # Importe le module csv pour écrire le fichier de résultats
import time                                                                     # Importe time pour obtenir l'horodatage (secondes depuis 1970)
from pathlib import Path                                                        # Importe Path pour manipuler les chemins de fichiers proprement

import cv2                                                                      # Importe OpenCV : traitement d'images (lecture, couleurs, formes)
import numpy as np                                                              # Importe NumPy : calcul sur tableaux (les images sont des tableaux)

# ------------------------------------------------------------- 1. ATTRIBUTS    # Séparateur visuel : section des constantes de configuration
RACINE = Path(__file__).resolve().parent                                        # Dossier où se trouve ce script (chemin absolu)
DOSSIER_IMAGES = RACINE / "images"                                              # Dossier qui contient les photos à analyser
FICHIER_SORTIE = RACINE / "sorties" / "resultats.csv"                           # Fichier CSV de sortie : dossier "sorties", fichier "resultats.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}                                  # Extensions d'images acceptées (en minuscules)
ESPECES = {"olive": "olive", "olives": "olive", "tomate": "tomate", "tomates": "tomate"}  # Traduit les noms de dossiers (singulier ou pluriel) vers l'espèce
DOSSIERS_ETAT = {"sain": "sain", "malade": "malade"}                            # Noms de dossiers reconnus comme étiquette d'état
COLONNES = ["site", "ts", "espece", "chemin_image", "pourcentage_bon_etat", "pourcentage_malade"]  # Ordre des colonnes du CSV

LARGEUR_TRAITEMENT = 640                                                        # Largeur à laquelle on réduit chaque image (plus rapide à traiter)
SATURATION_FRUIT = 70                                                           # Seuil de saturation : au-dessus, le pixel est considéré comme coloré (fruit, pas fond gris)
VALEUR_FRUIT_MIN = 50                                                           # Seuil de luminosité minimale : en dessous, le pixel est trop sombre pour être un fruit
SURFACE_MINI = 800                                                              # Surface minimale (en pixels) d'une zone pour qu'elle soit comptée comme un fruit (évite le bruit)
SEUIL_TACHES = 0.15          # part de pixels brun foncé au-delà de laquelle le fruit est malade   # Si plus de 15 % des pixels du fruit sont bruns, il est malade
TEINTE_TACHE_MIN = 3                                                            # Teinte minimale (échelle OpenCV 0-179) pour une tache brune
TEINTE_TACHE_MAX = 22                                                           # Teinte maximale pour une tache brune (rouge-orangé à brun)
SATURATION_TACHE_MIN = 60                                                       # Saturation minimale : une tache doit être assez colorée
VALEUR_TACHE_MAX = 110                                                          # Luminosité maximale : une tache doit être sombre (brun foncé)


# ----------------------------------------------------------- 2. FONCTIONS    # Séparateur visuel : section des fonctions utilitaires
def lire_image(chemin: Path):                                                   # Définit la fonction qui charge une image et la réduit
    donnees = np.fromfile(str(chemin), dtype=np.uint8)                          # Lit le fichier en octets (fonctionne avec les accents dans les chemins)
    img = cv2.imdecode(donnees, cv2.IMREAD_COLOR)                               # Décode les octets en image couleur (BGR, trois canaux)
    if img is None:                                                             # Si le décodage échoue (fichier corrompu ou non image)...
        return None                                                             # ...on renvoie None pour que l'appelant l'ignore
    hauteur = int(LARGEUR_TRAITEMENT * img.shape[0] / img.shape[1])             # Calcule la hauteur qui garde les proportions de l'image
    return cv2.resize(img, (LARGEUR_TRAITEMENT, hauteur), interpolation=cv2.INTER_AREA)  # Redimensionne l'image à 640 px de large (interpolation adaptée à la réduction)


def espece_et_site(chemin: Path):                                               # Définit la fonction qui déduit l'espèce et le site depuis le chemin
    """images/oliveraie-01/olive/malade/x.jpg -> ('olive', 'oliveraie-01')      # Exemple 1 : le site est le dossier au-dessus de l'espèce
    images/olive/sain/x.jpg                   -> ('olive', 'olive')"""          # Exemple 2 : pas de site distinct, le site prend le nom de l'espèce
    for partie in (chemin.parent.name, chemin.parent.parent.name, chemin.stem): # Cherche l'espèce dans le nom du dossier, du grand-dossier, puis du fichier
        for mot in partie.lower().replace("-", "_").replace(" ", "_").split("_"):  # Met en minuscules, remplace tirets et espaces par "_", découpe en mots
            if mot in ESPECES:                                                  # Si le mot est un nom d'espèce connu (olive, tomates...)...
                espece = ESPECES[mot]                                           # ...on prend son nom normalisé ("olive" ou "tomate")
                dossier = chemin.parent                                         # Dossier qui contient directement l'image
                if dossier.name.lower() in DOSSIERS_ETAT:                       # Si ce dossier est "sain" ou "malade"...
                    dossier = dossier.parent                                    # ...on remonte d'un niveau pour atteindre le dossier de l'espèce ou du site
                if dossier.name.lower() in ESPECES:                             # Si ce dossier porte le nom d'une espèce (cas oliveraie-01/olive)...
                    site = dossier.parent.name                                  # ...le site est le dossier au-dessus (ici "oliveraie-01")
                else:                                                           # Sinon (cas olive/sain)...
                    site = dossier.name                                         # ...le site est simplement ce dossier
                return espece, site                                             # Renvoie l'espèce et le site trouvés
    return None, None                                                           # Aucune espèce reconnue : renvoie deux valeurs vides


def etiquette_reelle(chemin: Path):                                             # Définit la fonction qui lit la vraie réponse dans le nom du dossier
    """True = malade, False = sain, None = pas dans un dossier sain/malade."""  # Explication des trois valeurs possibles renvoyées
    for dossier in (chemin.parent.name.lower(), chemin.parent.parent.name.lower()):  # Regarde le dossier direct puis le grand-dossier, en minuscules
        if dossier in DOSSIERS_ETAT:                                            # Si ce dossier s'appelle "sain" ou "malade"...
            return dossier == "malade"                                          # ...renvoie True pour "malade", False pour "sain"
    return None                                                                 # Aucun dossier d'état trouvé : pas de réponse connue pour cette image


def analyser_image(img):                                                        # Définit la fonction principale d'analyse d'une image
    """Retourne une liste de booléens, un par fruit : True = malade."""         # Le résultat : une valeur par fruit détecté
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)                                  # Convertit l'image en HSV (teinte, saturation, valeur) : plus simple pour les couleurs
    teinte, saturation, valeur = cv2.split(hsv)                                 # Sépare les trois canaux H, S et V en trois tableaux distincts

    masque_fruit = ((saturation > SATURATION_FRUIT) & (valeur > VALEUR_FRUIT_MIN)).astype(np.uint8)  # Masque 0/1 : pixels colorés et assez lumineux = fruit
    masque_fruit = cv2.morphologyEx(masque_fruit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # Nettoie le masque (ouverture) : supprime les petits points parasites
    masque_tache = ((teinte >= TEINTE_TACHE_MIN) & (teinte <= TEINTE_TACHE_MAX)  # Masque des taches : teinte dans la plage brune...
                    & (saturation > SATURATION_TACHE_MIN) & (valeur < VALEUR_TACHE_MAX))  # ...assez saturée et assez sombre

    nb, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque_fruit)   # Trouve chaque zone connexe du masque fruit (chaque fruit) et ses statistiques
    resultats = []                                                              # Liste qui contiendra un booléen par fruit
    for i in range(1, nb):                                                      # Parcourt les zones trouvées (la zone 0 est le fond, on la saute)
        if stats[i, cv2.CC_STAT_AREA] < SURFACE_MINI:                           # Si la zone est trop petite pour être un fruit...
            continue                                                            # ...on passe à la suivante
        zone = etiquettes == i                                                  # Masque booléen qui ne garde que les pixels de cette zone (ce fruit)
        part = (masque_tache & zone).sum() / zone.sum()                         # Part des pixels du fruit qui sont des taches brunes
        resultats.append(bool(part > SEUIL_TACHES))                             # Ajoute True si la part dépasse 15 % (fruit malade), sinon False
    return resultats                                                            # Renvoie la liste des décisions, un booléen par fruit


def calculer_pourcentages(fruits):                                              # Définit la fonction qui transforme la liste de fruits en pourcentages
    if not fruits:                                                              # Si aucun fruit n'a été trouvé...
        return None                                                             # ...on ne peut pas calculer de pourcentage
    malade = round(100 * sum(fruits) / len(fruits), 1)                          # Pourcentage de fruits malades (True compte 1), arrondi à 0,1 près
    return round(100 - malade, 1), malade                                       # Renvoie (pourcentage bon état, pourcentage malade)


# ------------------------------------------------------------- 3. MAIN         # Séparateur visuel : programme principal
def main():                                                                     # Définit la fonction principale qui pilote tout le traitement
    images = sorted(p for p in DOSSIER_IMAGES.rglob("*") if p.suffix.lower() in EXTENSIONS)  # Liste triée de toutes les images du dossier et de ses sous-dossiers
    if not images:                                                              # Si la liste est vide...
        print(f"Aucune image dans {DOSSIER_IMAGES}")                            # ...on affiche un message d'erreur
        return -1                                                               # ...et on arrête avec le code -1

    FICHIER_SORTIE.parent.mkdir(parents=True, exist_ok=True)                    # Crée le dossier "sorties" s'il n'existe pas encore
    lignes = []                                                                 # Liste qui contiendra une ligne (dictionnaire) par image analysée
    total_evalue = bonnes = 0                                                   # Compteurs : nombre d'images évaluables et nombre de bonnes décisions

    for i, chemin in enumerate(images):                                         # Parcourt chaque image avec son numéro d'ordre i
        espece, site = espece_et_site(chemin)                                   # Déduit l'espèce et le site à partir du chemin
        if espece is None:                                                      # Si ni olive ni tomate n'est reconnue...
            print(f"ignorée (ni olive ni tomate) : {chemin.name}")              # ...on signale l'image ignorée
            continue                                                            # ...et on passe à l'image suivante
        img = lire_image(chemin)                                                # Charge et réduit l'image
        if img is None:                                                         # Si l'image n'a pas pu être lue...
            print(f"illisible : {chemin.name}")                                 # ...on le signale
            continue                                                            # ...et on passe à la suivante
        pourcentages = calculer_pourcentages(analyser_image(img))               # Analyse les fruits puis calcule les deux pourcentages
        if pourcentages is None:                                                # Si aucun fruit n'a été détecté...
            print(f"aucun fruit détecté : {chemin.name}")                       # ...on le signale
            continue                                                            # ...et on passe à la suivante

        bon, malade = pourcentages                                              # Sépare le couple en deux variables : bon état et malade
        lignes.append({                                                         # Ajoute une ligne de résultat à la liste (un dictionnaire)
            "site": site,                                                       # Nom du site (ex. oliveraie-01)
            "ts": int(time.time()) + i,   # +i : un point distinct par photo    # Horodatage ; on ajoute i pour que deux photos n'aient jamais le même horodatage
            "espece": espece,                                                   # Espèce : olive ou tomate
            "chemin_image": str(chemin.relative_to(RACINE)),                    # Chemin de l'image, relatif au dossier du script
            "pourcentage_bon_etat": bon,                                        # Pourcentage de fruits en bon état
            "pourcentage_malade": malade,                                       # Pourcentage de fruits malades
        })                                                                      # Fin du dictionnaire ajouté
        print(f"ok : {chemin.name} -> bon état {bon} %, malade {malade} %")     # Affiche le résultat de cette image

        # Évaluation : on compare la décision majoritaire à l'étiquette du dossier  # Commentaire : la partie suivante sert à mesurer la qualité
        verite = etiquette_reelle(chemin)                                       # Lit la vraie réponse (malade, sain, ou None) depuis le nom du dossier
        if verite is not None:                                                  # Si l'image est dans un dossier sain ou malade...
            total_evalue += 1                                                   # ...on compte une image évaluable de plus
            if (malade >= 50) == verite:                                        # Si la décision majoritaire (≥ 50 % malades) correspond à la vraie réponse...
                bonnes += 1                                                     # ...on compte une bonne décision

    with FICHIER_SORTIE.open("w", newline="", encoding="utf-8") as f:           # Ouvre le fichier CSV en écriture (UTF-8, sans lignes vides parasites)
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)                       # Crée un écrivain CSV qui utilise les noms de colonnes définis plus haut
        ecrivain.writeheader()                                                  # Écrit la ligne d'en-tête (noms des colonnes)
        ecrivain.writerows(lignes)                                              # Écrit toutes les lignes de résultats

    print(f"{len(lignes)} ligne(s) écrite(s) dans {FICHIER_SORTIE}")            # Affiche le nombre de lignes écrites et l'emplacement du fichier
    if total_evalue:                                                            # Si au moins une image était évaluable...
        print(f"Évaluation : {bonnes}/{total_evalue} photos bien classées "     # ...affiche le nombre de bonnes décisions sur le total évaluable
              f"({round(100 * bonnes / total_evalue)} %)")                      # ...et le pourcentage correspondant
    return 0                                                                    # Fin normale du programme : code 0


if __name__ == "__main__":                                                      # Si on lance ce fichier directement (et non en l'important)...
    raise SystemExit(main())                                                    # ...exécute main() et quitte avec son code de retour