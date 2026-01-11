import os
import time
import numpy as np
import pandas as pd
from PIL import Image
from enum import Enum, auto
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import (
    resnet18, ResNet18_Weights,
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


class DatasetType(Enum):
    TRAIN = auto()
    VAL = auto()
    TEST = auto()


class CustomImageDataset(Dataset):
    def __init__(self, img_dir, csv_file=None, main_csv_path=None, dataset_type=None,
                 transform=None, test_size=0.2, val_size=0.25, random_state=42):
        self.img_dir = img_dir
        self.transform = transform
        self.csv_path = csv_file

        if csv_file:
            self.df = pd.read_csv(csv_file)
        elif main_csv_path:
            self._generate_splits(main_csv_path, dataset_type, test_size, val_size, random_state)
        else:
            raise ValueError("Specificare csv_file o main_csv_path")

        self.df = self.df.reset_index(drop=True)
        self._remove_missing_images()
        self._setup_classes()

    @staticmethod
    def combined_distribution(train_df, val_df, test_df, class_col='scientificName'):
        dist = pd.DataFrame({
            'train': train_df[class_col].value_counts(),
            'val':   val_df[class_col].value_counts(),
            'test':  test_df[class_col].value_counts(),
        }).fillna(0).astype(int)
        return dist

    def _generate_splits(self, main_csv_path, dataset_type, test_size, val_size, random_state):
        full_df = pd.read_csv(main_csv_path)
        filtered_df = self._filter_top_classes(full_df, top_k=5)

        train_val_df, test_df = train_test_split(
            filtered_df, test_size=test_size, stratify=filtered_df['scientificName'], random_state=random_state
        )

        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size, stratify=train_val_df['scientificName'], random_state=random_state
        )

        dist = self.combined_distribution(train_df, val_df, test_df)
        print(dist)

        base_dir = os.path.dirname(main_csv_path)
        paths = {
            DatasetType.TRAIN: os.path.join(base_dir, "train_labels.csv"),
            DatasetType.VAL: os.path.join(base_dir, "val_labels.csv"),
            DatasetType.TEST: os.path.join(base_dir, "test_labels.csv"),
        }

        train_df.to_csv(paths[DatasetType.TRAIN], index=False)
        val_df.to_csv(paths[DatasetType.VAL], index=False)
        test_df.to_csv(paths[DatasetType.TEST], index=False)

        self.df = {
            DatasetType.TRAIN: train_df,
            DatasetType.VAL: val_df,
            DatasetType.TEST: test_df,
        }[dataset_type]

        self.csv_path = paths[dataset_type]

    def _filter_top_classes(self, df, top_k):
        top_classes = df['scientificName'].value_counts().nlargest(top_k).index
        df = df[df['scientificName'].isin(top_classes)]
        min_count = df['scientificName'].value_counts().min()
        return pd.concat(
            [df[df['scientificName'] == cls].sample(min_count, random_state=42) for cls in top_classes],
            ignore_index=True
        )

    def _setup_classes(self):
        self.classes = sorted(self.df['scientificName'].unique())
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

    def _remove_missing_images(self):
        valid_indices = []
        for idx, row in self.df.iterrows():
            path = os.path.join(self.img_dir, row['filename'])
            try:
                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    continue
                with Image.open(path) as img:
                    img.verify()
                valid_indices.append(idx)
            except:
                continue
        self.df = self.df.iloc[valid_indices].reset_index(drop=True)
        if self.csv_path:
            self.df.to_csv(self.csv_path, index=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if idx >= len(self.df):
            idx = np.random.randint(0, len(self.df))

        for _ in range(3):
            try:
                row = self.df.iloc[idx]
                path = os.path.join(self.img_dir, row['filename'])

                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    raise OSError

                image = Image.open(path).convert('RGB')
                image.load()

                label = self.class_to_idx[row['scientificName']]
                if self.transform:
                    image = self.transform(image)
                return image, label

            except:
                idx = np.random.randint(0, len(self.df))

        raise RuntimeError("Impossibile caricare immagini valide")

    def get_class_counts(self):
        return self.df['scientificName'].value_counts()


base_dir = r"C:\Users\Simon\Downloads\FungiTastic"
main_csv = os.path.join(base_dir, "FungiTastic-Train.csv")

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = CustomImageDataset(
    img_dir=os.path.join(base_dir, "train/500p"),
    main_csv_path=main_csv,
    dataset_type=DatasetType.TRAIN,
    transform=train_transform
)

val_dataset = CustomImageDataset(
    img_dir=os.path.join(base_dir, "train/500p"),
    csv_file=os.path.join(base_dir, "val_labels.csv"),
    transform=transform
)

test_dataset = CustomImageDataset(
    img_dir=os.path.join(base_dir, "train/500p"),
    csv_file=os.path.join(base_dir, "test_labels.csv"),
    transform=transform
)

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Sequential(
    nn.Dropout(p=0.6),
    nn.Linear(model.fc.in_features, 5)
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001, patience=10, min_delta=0.001):
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
    }

    best_val_loss = float('inf')
    epochs_no_improve = 0
    epoch_times = []

    for epoch in range(num_epochs):
        start_time = time.time()

        model.train()
        train_loss, train_correct = 0.0, 0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            train_loss += loss.item() * inputs.size(0)
            train_correct += torch.sum(preds == labels.data)

        train_loss /= len(train_loader.dataset)
        train_acc = train_correct.float() / len(train_loader.dataset)

        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validating", leave=False):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_correct += torch.sum(preds == labels.data)

        val_loss /= len(val_loader.dataset)
        val_acc = val_correct.float() / len(val_loader.dataset)

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc.cpu().item())
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc.cpu().item())

        epoch_times.append(time.time() - start_time)
        est_time_left = (num_epochs - epoch - 1) * (sum(epoch_times) / len(epoch_times))

        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f} | Time: {epoch_times[-1]:.2f}s | Est Remaining: {est_time_left:.2f}s")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"Epochs no improve: {epochs_no_improve}")
            if epochs_no_improve == patience:
                print("Early stopping")
                break

    return history


def evaluate_model(model, test_loader):
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    print(f'Test Accuracy: {accuracy:.4f}')
    print(classification_report(all_labels, all_preds, target_names=train_dataset.classes))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=train_dataset.classes, yticklabels=train_dataset.classes, cmap="Blues", fmt='g')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    return all_preds, all_labels


from itertools import product
import uuid

def hyperparameter_tuning():
    batch_sizes = [64, 128]
    learning_rates = [1e-4, 5e-5, 1e-5]
    dropouts = [0.4, 0.5, 0.6]
    epochs = 30

    all_combinations = list(product(batch_sizes, learning_rates, dropouts))

    for i, (batch_size, lr, dropout) in enumerate(all_combinations, 1):
        print(f"\n--- Run {i}/{len(all_combinations)} ---")
        print(f"Batch Size: {batch_size} | LR: {lr} | Dropout: {dropout}")

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.fc.in_features, 5)
        )

        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)

        history = train_model(
            model, train_loader, val_loader,
            num_epochs=epochs,
            learning_rate=lr,
            patience=7
        )

        config_id = f"bs{batch_size}_lr{lr}_do{dropout}_{uuid.uuid4().hex[:6]}"
        save_plot(history, config_id, params={'Batch Size': batch_size, 'Learning Rate': lr, 'Dropout': dropout})

        final_val_acc = history['val_acc'][-1]
        final_train_acc = history['train_acc'][-1]
        print(f"Train Acc: {final_train_acc:.4f} | Val Acc: {final_val_acc:.4f} | Config: {config_id}")


def plot_training_history(history):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    
    final_train_loss = history['train_loss'][-1]
    final_val_loss = history['val_loss'][-1]
    plt.text(len(history['train_loss']) - 1, final_train_loss, f'{final_train_loss:.4f}', 
             ha='right', va='bottom', fontsize=9, color='blue')
    plt.text(len(history['val_loss']) - 1, final_val_loss, f'{final_val_loss:.4f}', 
             ha='right', va='bottom', fontsize=9, color='orange')

    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    plt.plot(history['val_acc'], label='Validation Accuracy', linewidth=2)

    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]
    plt.text(len(history['train_acc']) - 1, final_train_acc, f'{final_train_acc:.4f}', 
             ha='right', va='bottom', fontsize=9, color='blue')
    plt.text(len(history['val_acc']) - 1, final_val_acc, f'{final_val_acc:.4f}', 
             ha='right', va='bottom', fontsize=9, color='orange')

    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def save_plot(history, config_name, params=None):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    plt.plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    final_val_acc = history['val_acc'][-1]
    text_lines = [f"Final Val Accuracy: {final_val_acc:.4f}"]
    if params:
        for key, value in params.items():
            text_lines.append(f"{key}: {value}")
    full_text = '\n'.join(text_lines)

    plt.gcf().text(0.75, 0.5, full_text, fontsize=10,
                   bbox=dict(facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(f"training_plot_{config_name}.png")
    plt.close()

def initialize_model(num_classes=5, dropout=0.3, pretrained=True):
    if pretrained:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        m = resnet18(weights=None)
    m.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(m.fc.in_features, num_classes)
    )
    return m

def load_checkpoint(path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device)

    state_dict = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))

    num_classes = ckpt.get('num_classes', None)
    dropout = ckpt.get('dropout', 0.3)

    if num_classes is None:
        for k in state_dict.keys():
            if k.endswith('fc.1.weight') or k.endswith('fc.1.bias'):
                num_classes = state_dict[k].shape[0]
                break
        if num_classes is None:
            num_classes = 5

    model = initialize_model(num_classes=num_classes, dropout=dropout, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    classes = ckpt.get('classes', None)
    class_to_idx = ckpt.get('class_to_idx', None)

    return model, ckpt, classes, class_to_idx

if __name__ == "__main__":
    batch_size = 32
    learning_rate = 0.0001
    dropout = 0.3
    num_epochs = 50
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, 5)
    )
    
    history = train_model(model, train_loader, val_loader, num_epochs=num_epochs, learning_rate=learning_rate)
    
    test_preds, test_labels = evaluate_model(model, test_loader)
    
    model_save_path = f"model_bs{batch_size}_lr{learning_rate}_do{dropout}.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_to_idx': train_dataset.class_to_idx,
        'classes': train_dataset.classes,
        'num_classes': len(train_dataset.classes),
        'dropout': dropout,
        'model_architecture': 'resnet18',
        'history': history,
        'config': {
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'dropout': dropout,
            'num_epochs': num_epochs
        }
    }, model_save_path)
    print(f"\nModel saved to: {model_save_path}")

    plot_training_history(history)

