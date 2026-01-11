# evaluate_custom.py
import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

# importa dalla tua implementazione
from train_refactored import CustomImageDataset, load_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# percorsi - modifica se serve
base_dir = r"C:\Users\Simon\Downloads\FungiTastic"
csv_path = os.path.join(base_dir, "my_test/my_test_labels.csv")   # il tuo csv
img_dir = os.path.join(base_dir, "my_test")               # cartella con le 50 immagini
model_path = os.path.join(base_dir, "my_test/model_bs32_lr0.0001_do0.3.pth")  # o best_model.pth

# trasformazioni di test (stesse del training)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# dataset e loader
my_test_dataset = CustomImageDataset(img_dir=img_dir, csv_file=csv_path, transform=test_transforms)
test_loader = DataLoader(my_test_dataset, batch_size=16, shuffle=False, num_workers=0)

# carica checkpoint (usa la funzione aggiunta sopra)
model, ckpt, classes, class_to_idx = load_checkpoint(model_path, device=device)

# se classes non erano salvate nella checkpoint, proviamo a usare quelle del dataset
if classes is None:
    classes = my_test_dataset.classes

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# report
accuracy = (sum([int(p == l) for p, l in zip(all_preds, all_labels)]) / len(all_labels))
print(f"accuracy sul tuo dataset personale: {accuracy:.4f}\n")
print("classification report:")
print(classification_report(all_labels, all_preds, target_names=classes))

# confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, xticklabels=classes, yticklabels=classes, fmt='d', cmap='viridis')
plt.xlabel("predicted")
plt.ylabel("true")
plt.title("confusion matrix - custom test set")
plt.tight_layout()
plt.show()

