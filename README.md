# Reconnaissance de zones lumineuses

Cet outil détecte les zones lumineuses dans des images, mesure leurs caractéristiques et crée des aperçus annotés.

## Installation

### Étape 0 (facultative) : créer un environnement Anaconda

Cette étape est facultative, mais recommandée pour isoler les dépendances Python du projet.

Si Anaconda n'est pas déjà installé, vous pouvez le télécharger depuis [anaconda.com/download](https://www.anaconda.com/download). Créez ensuite un environnement et activez-le :

```bash
conda create -n reconnaissance python
conda activate reconnaissance
```

### Étape 1 : installer les dépendances

Depuis la racine du projet, installez les dépendances :

```bash
python -m pip install -r requirements.txt
```

Tout ce qui nécéssaire pour faire tourner le logiciel est normalement installé.

Vous avez désormais le choix entre utiliser l'interface graphique ou utiliser le logiciel directement en ligne de commande.

## Étape 2.1 : utiliser l'interface graphique

Lancez l'interface graphique :

```bash
python image_recognition_gui.py
```

Choisissez les dossiers d'images et de sortie, puis cliquez sur **Lancer la reconnaissance et la visualisation**. Par défaut, les dossiers `images` et `visualizations` sont utilisés. Les aperçus affichent l'image originale et le résultat ; utilisez la molette pour zoomer et le tableau repliable pour consulter les mesures des zones.

## Étape 2.2 : utiliser la ligne de commande

Placez les images dans `images`, puis lancez :

```bash
python run_all.py
```

Les dossiers par défaut sont `images` (entrée), `output` (mesures) et `visualizations` (aperçus). Pour les remplacer :

```bash
python run_all.py --input chemin/images --output chemin/resultats --visualizations chemin/aperçus
```

Les formats pris en charge sont BMP, JPEG, PNG et TIFF. Les résultats comprennent un fichier CSV de mesures et un masque de zones PNG par image, ainsi qu'une visualisation annotée. Les sous-dossiers de l'entrée sont conservés et repliqués dans la sortie.
