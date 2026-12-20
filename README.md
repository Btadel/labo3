# Laboratoires de physique : analyse de données

Scripts Python d'analyse de données pour des laboratoires de physique expérimentale à l'Université de Montréal, réalisés en équipe. Chaque script lit les mesures brutes, ajuste un modèle physique (régression linéaire ou `curve_fit`), propage les incertitudes et produit les graphiques du rapport.

## Contenu

| Fichier | Expérience | Méthodes |
| --- | --- | --- |
| `Lab04_1.py`, `Labo4.py` | Écoulement de gaz dans un tube (air, argon, CO₂) et viscosité | Lecture des séries de pression (`ecoulement/`), ajustement exponentiel avec `curve_fit` |
| `Labo5.py` | Réfraction, loi de Snell-Descartes et coefficients de Fresnel | Calcul vectorisé sur une plage d'angles |
| `Labo8.py` | Spectroscopie avec un réseau de diffraction (raies spectrales, doublet jaune) | Régression linéaire, pas du réseau et incertitudes |
| `analyse/Labo3.py` | Vitesse du son dans un tube | Moyenne et écart-type |
| `analyse/SelectCourbe.py`, `analyse/labo62.py` | Interférence et diffraction (une et deux fentes) | Extraction d'un profil d'intensité depuis des images de caméra (`.tif`), soustraction du bruit de fond, comparaison au modèle théorique |
| `analyse/CircuitRlc.py` | Circuit RLC en régime sinusoïdal | Réponse en fréquence |
| `analyse/pente.py`, `analyse/pente-err.py` | Outils | Régression linéaire pondérée (formules de Bevington) |
| `pdf/` | Rapports | Rapports finaux en PDF |

Le dossier `old/` contient les premières versions de certains scripts.

## Utilisation

```bash
pip install -r requirements.txt
python Labo5.py
```

Les scripts lisent leurs données avec des chemins relatifs : lance-les depuis leur propre dossier, par exemple `cd analyse && python pente.py`.
