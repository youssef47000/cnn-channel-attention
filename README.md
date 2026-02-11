# 🚀 CNN Channel Attention

Étude et comparaison de mécanismes d'**attention par canal** pour la classification d'images avec PyTorch.

## 📊 Datasets
* **CIFAR-10** : Images $32 \times 32$ en couleur (activé par défaut).
* **FashionMNIST** : Images $28 \times 28$ en niveaux de gris (disponible en option dans le code).

## 🧠 Architectures & Attention
Le projet compare deux méthodes pour filtrer et prioriser l'information des convolutions :

* **SEBlock (Squeeze-and-Excitation)** : Met en avant les **canaux** les plus riches en information en leur attribuant un poids dynamique (via Global Average Pooling + MLP).
* **Multi-Head Attention** : Analyse les corrélations entre les **canaux** pour comprendre quelles combinaisons de filtres (caractéristiques) fonctionnent le mieux ensemble.

## Lancement Rapide

### 1. Installation
```bash
pip install torch torchvision matplotlib
```

### 2. Exécution

```bash
python tp2_channel_attention.py
```
