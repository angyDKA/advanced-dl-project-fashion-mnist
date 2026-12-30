"""Sauvegarde 10 images du jeu de test Fashion-MNIST dans data/ pour tester l'application.

"""
from torchvision.datasets import FashionMNIST

ds = FashionMNIST("data", train=False, download=True)  # télécharge le jeu au premier lancement
for i in range(10):
    image, label = ds[i]
    nom_classe = ds.classes[label].replace("/", "_")  # "T-shirt/top" contient un "/" interdit dans un nom de fichier
    image.save(f"data/sample_{i}_{nom_classe}.png")
    print("Enregistré :", f"data/sample_{i}_{nom_classe}.png")