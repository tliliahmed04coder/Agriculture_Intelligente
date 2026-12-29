# Maturité des fruits (olive, tomate) + envoi vers ThingsBoard Cloud

## Fichiers
| Fichier | Rôle |
|---|---|
| `traiter_image.py` | Détecte les fruits sur une photo, les classe (vert / tournant / mûr), écrit l'image annotée et le résultat JSON |
| `envoyer_cloud.py` | Envoie les résultats directement à ThingsBoard Cloud (MQTT, TLS, port 8883) |
| `config.json` | Plages de couleur HSV, seuils de détection et de récolte, adresse du cloud |
| `tests/test_projet.py` | Tests automatiques |

## Installation
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation
1. Traiter une photo (ou un dossier) :
```
python traiter_image.py photo.jpg --fruit olive
python traiter_image.py dossier_photos --fruit tomate
```
Résultats dans `sorties/` : `<nom>_annotee.jpg` (cercles colorés : vert, orange = tournant, rouge = mûr), `<nom>_resultat.json`, `resultats.json`.

2. Envoyer au cloud (token dans une variable d'environnement, jamais dans le code) :
```
$env:TB_TOKEN="votre_token_thingsboard"
python envoyer_cloud.py sorties/resultats.json --site oliveraie-01
```

3. Tests :
```
pytest -q tests
```

## Avant utilisation réelle
- Les plages de couleur (`config.json`) sont réglées sur des images synthétiques : **il faut les recalibrer sur de vraies photos** du verger et de la serre. Les plages de la tomate sont des valeurs de départ.
- Le token ThingsBoard doit être révoqué s'il a été affiché, et régénéré.
- Ne jamais publier le token ni les photos réelles.
