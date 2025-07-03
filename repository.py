import os
import numpy as np
import pandas as pd
import logging
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.utils as utils
import torch.nn.functional as F
from collections import defaultdict
import random
import seaborn as sn
import matplotlib
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, cohen_kappa_score
from rdkit.Chem import MolFromMolFile, rdFingerprintGenerator
import umap
from captum.attr import IntegratedGradients

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

class Kinase:
    def __init__(self, log_filename, radius, n_bits, chirality):
        self.logger = self._setup_logger(log_filename=log_filename)
        self.log_info(f"Initializing Kinase")

        self.radius = radius
        self.n_bits = n_bits
        self.chirality = chirality
        self.all_atoms, self.backbones = self.all_atoms_backbone_concat()
        self.log_info("---------------------------------")

    def _setup_logger(self, log_filename):
        """
        Sets up a logger for the Kinase class.
        """
        # Ensure the directory exists
        os.makedirs('textinfo', exist_ok=True)

        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)

        # Create a file handler
        file_handler = logging.FileHandler("textinfo/{}.log".format(log_filename), mode='a')
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)

        # Add handler to the logger
        if not logger.hasHandlers():  # Prevents duplicate handlers
            logger.addHandler(file_handler)

        return logger
    
    def log_info(self, message):
        """Logs a message with INFO level."""
        self.logger.info(message)

    def log_warning(self, message):
        """Logs a message with WARNING level."""
        self.logger.warning(message)

    def log_error(self, message):
        """Logs a message with ERROR level."""
        self.logger.error(message)

    def read_data(self, class_files):
        """
        Reads all CSV files from the specified directory.

        Args:
            - path_files: Path to the directory containing CSV files.

        Returns:
            - A list of DataFrames read from the CSV files.
            - A list of corresponding file names without the '_MD_data.csv' suffix.
        """
        
        path_files = f"Data/{class_files}/MD_data"
        file_list = [filename for filename in os.listdir(path_files) if filename.endswith(".csv")]
        if not file_list:
            self.log_warning(f"No CSV files found in the directory: {path_files}")
            return [], []
        
        data = []
        file_names = []
        for filename in file_list:
            file_path = os.path.join(path_files, filename)
            try:
                data.append(pd.read_csv(file_path))
                clean_name = filename.replace('_MD_data.csv', '')
                file_names.append(clean_name)
            except Exception as e:
                self.log_error(f"Failed to read file '{filename}': {e}")
        
        self.log_info(f"Read {len(data)} CSV files from the directory: {path_files}")
        return data, file_names

    def all_atoms_backbone_split(self, data):
        """
        Splits the given data into "all_atoms" and "backbone" based on column names.

        Args:
            - data: List of pandas DataFrames.

        Returns:
            - A list of DataFrames with "_all_atoms" columns.
            - A list of DataFrames with "_backbone" columns.
        """
        
        data_all_atoms = []
        data_backbone = []
        
        for df in data:
            all_atoms_cols = [col for col in df.columns if '_all_atoms' in col]
            backbone_cols = [col for col in df.columns if '_backbone' in col]
            
            if all_atoms_cols:
                data_all_atoms.append(df[all_atoms_cols])
            else:
                self.log_warning("No '_all_atoms' columns found in one DataFrame.")
            
            if backbone_cols:
                data_backbone.append(df[backbone_cols])
            else:
                self.log_warning("No '_backbone' columns found in one DataFrame.")
        
        self.log_info(f"Split data into {len(data_all_atoms)} 'all_atoms' and {len(data_backbone)} 'backbone' DataFrames.")

        return data_all_atoms, data_backbone
  
    def stack_data(self, data, name, data_name):
        """
        Stacks the columns of each DataFrame in a list and combines them into a new DataFrame.

        Args:
            - data: A list of pandas DataFrames.

        Returns:
            - A DataFrame where each column corresponds to the stacked values of a DataFrame.

        Raises:
            TypeError: If 'data' is not a list of DataFrames.
        """
        if not isinstance(data, list) or not all(isinstance(df, pd.DataFrame) for df in data):
            raise TypeError("Expected 'data' to be a list of pandas DataFrames.")
        
        stacked_data = {}
        for i, df in enumerate(data):
            try:
                stacked_data[name[i]] = df.T.stack().reset_index(drop=True)
            except Exception as e:
                self.log_error(f"Failed to stack DataFrame at index {i}: {e}")
                stacked_data[name[i]] = pd.Series(dtype=float)
        
        stacked_data = pd.DataFrame(stacked_data)
        self.log_info(f"Stacked {len(data)} {data_name} DataFrames successfully.")
        
        return stacked_data.T
    
    def read_mol_data(self, class_files):
        path_files = f"Data/{class_files}/ligands/Mol_files"
        file_list = [filename for filename in os.listdir(path_files) if filename.endswith(".mol")]
        fingerprints = {}
        mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.n_bits, includeChirality=self.chirality)
        for filename in file_list:
            file_path = os.path.join(path_files, filename)
            try:
                mol = MolFromMolFile(file_path)
                data = mfgen.GetFingerprintAsNumPy(mol)
                clean_name = filename.split("_", 1)[1].split(".", 1)[0]
                fingerprints[clean_name] = data
            except Exception as e:
                self.log_error(f"Failed to read file '{filename}': {e}")
        fingerprints = pd.DataFrame(fingerprints).T
        self.log_info(f"Read {fingerprints.shape[0]} mol files from the directory: {path_files}")
        return fingerprints
    
    def merge_features(self, data, fingerprints):
        df1 = fingerprints.reset_index().rename(columns={'index': 'fingerprints'})
        df2 = data.reset_index().rename(columns={'index': 'kinase'})

        matches = []
        for idx1 in df1['fingerprints']:
            for idx2 in df2['kinase']:
                if idx1 in idx2:
                    matches.append((idx2, idx1))

        mapping_df = pd.DataFrame(matches, columns=['kinase', 'fingerprints'])
        df_merged = mapping_df.merge(df2, on='kinase', how='right').merge(df1, on='fingerprints', how='left')
        df_merged.set_index(['kinase', 'fingerprints'], inplace=True)
        self.log_info(f"Final merged DataFrame: {df_merged.shape}")
        return df_merged.reset_index(level=1, drop=True)
    
    def pipeline(self, class_files):
        class_data, protein = self.read_data(class_files)
        fingerprints = self.read_mol_data(class_files)
        class_data_all_atoms, class_data_backbones = self.all_atoms_backbone_split(class_data)
        class_data_all_atoms = self.stack_data(class_data_all_atoms, protein, "'all atoms'")
        class_data_all_atoms = self.merge_features(class_data_all_atoms, fingerprints)
        class_data_backbones = self.stack_data(class_data_backbones, protein, "'backbone'")
        class_data_backbones = self.merge_features(class_data_backbones, fingerprints)
        return class_data_all_atoms, class_data_backbones
    
    def all_atoms_backbone_concat(self):
        allosteric_all_atoms, allosteric_backbones = self.pipeline('Allosteric')
        allosteric_all_atoms.insert(0, 'Label', 'Allosteric')
        allosteric_backbones.insert(0, 'Label', 'Allosteric')
        orthosteric_all_atoms, orthosteric_backbones = self.pipeline('Orthosteric')
        orthosteric_all_atoms.insert(0, 'Label', 'Orthosteric')
        orthosteric_backbones.insert(0, 'Label', 'Orthosteric')
        
        all_atoms = pd.concat([allosteric_all_atoms, orthosteric_all_atoms], axis=0).sample(frac=1, random_state=42)
        backbones = pd.concat([allosteric_backbones, orthosteric_backbones], axis=0).sample(frac=1, random_state=42)

        return all_atoms, backbones
    
def split_by_replica_and_frames(data, n_frame = 80):
    n_features = 16
    total_frames_per_feature = 8000
    replicas = 4
    total_frames_per_replica = total_frames_per_feature // replicas
    period = (total_frames_per_feature // replicas) // n_frame

    dataset_sampled_list = []

    for replica in range(replicas):    
        for init_frame in range(period):
            chosen_index = [
                int(init_frame + frame * period + feature * total_frames_per_feature + replica * total_frames_per_replica)
                for feature in range(n_features)
                for frame in range(n_frame)
            ]
            chosen_index = list(np.sort(chosen_index) + 1)

            dataset_sampled_list.append(
                data.iloc[:, [0] + chosen_index + list(range(-1024, 0))]
            )

            dataset_sampled_list[-1].columns = ([dataset_sampled_list[-1].columns[0]] + list(map(str, range(len(chosen_index)))) + list(dataset_sampled_list[-1].columns[-1024:]))

    dataset_sampled = pd.concat(dataset_sampled_list).sample(frac=1, random_state=42)
    return dataset_sampled

def extract_samples(all_atoms, backbones, idx, classes_map):
    all_atoms = all_atoms.iloc[idx, :]
    all_atoms = split_by_replica_and_frames(all_atoms, n_frame=80)
    backbones = backbones.iloc[idx, :]
    backbones = split_by_replica_and_frames(backbones, n_frame=80)
    dataset = pd.concat([all_atoms, backbones], axis=0).sample(frac=1, random_state=42)
    X = dataset.drop(columns=['Label'])
    y = dataset['Label'].map(classes_map)
    proteins = dataset.index.to_numpy()
    return X, y, proteins

def custom_predict(probabilities, threshold=0.95):
    predictions = []
    for prob in probabilities:
        if prob[0] > threshold:
            predictions.append(0)  # Class 0
        elif prob[1] > threshold:
            predictions.append(1)  # Class 1
        else:
            predictions.append(2)  # Class 2 (Uncertain)
    return np.array(predictions)

def standardize_data(data):
    data = data.reshape(16, 8000).reshape(16, 4, 2000)
    means = data.mean(axis=2, keepdims=True)
    stds = data.std(axis=2, keepdims=True)
    standardize = (data - means) / stds
    return standardize.reshape(16, 8000).reshape(1, -1)

def transform_row(row, standard):
    class_label = torch.tensor(row["Label"], dtype=torch.long) 
    if standard:
        features = torch.tensor(standardize_data(row.iloc[1:1+16*8000].values), dtype=torch.float32).reshape(16, 8000)
    else:
        features = torch.tensor(row.iloc[1:1+16*8000].values, dtype=torch.float32).reshape(16, 8000)
    fingerprints = torch.tensor(row.iloc[1+16*8000:].values, dtype=torch.float32) 
    
    return class_label, features, fingerprints

def transform_rows(row, protein, replica, normalize):
    n_features = 16 * 4 * 2000
    class_label = torch.tensor(row["Label"], dtype=torch.long)
    features = torch.tensor(row.iloc[1:1+n_features].to_numpy().reshape(16, 4, 2000).swapaxes(0, 1), dtype=torch.float32)[replica]
    if normalize:
        features = (features - features.mean(axis=1, keepdims=True)) / (features.std(axis=1, keepdims=True) + 1e-8)
    fingerprints = torch.tensor(row.iloc[1+n_features:].values, dtype=torch.float32)
    
    return class_label, protein, features, fingerprints

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def split(data, labels, test_size):
    return train_test_split(data, stratify=labels, test_size=test_size, random_state=42)

def train_test_valid_split(all_atom_data, backbone_data, type_structure):
    train_data_all_atoms, test_data_all_atoms = zip(*(split(data, [d[0].item() for d in data], test_size=0.2) for data in all_atom_data))
    train_data_backbones, test_data_backbones = zip(*(split(data, [d[0].item() for d in data], test_size=0.2) for data in backbone_data))

    test_data_all_atoms, valid_data_all_atoms = zip(*(split(data, [d[0].item() for d in data], test_size=0.5) for data in test_data_all_atoms))
    test_data_backbones, valid_data_backbones = zip(*(split(data, [d[0].item() for d in data], test_size=0.5) for data in test_data_backbones))

    # Choose the correct dataset
    if type_structure == 'all_atoms':
        train_data_all_atoms = sum(train_data_all_atoms, [])
        test_data_all_atoms = test_data_all_atoms[0]    #sum(test_data_all_atoms, [])
        valid_data_all_atoms = sum(valid_data_all_atoms, [])
        train_data, test_data, valid_data = train_data_all_atoms, test_data_all_atoms, valid_data_all_atoms
    elif type_structure == 'backbones':
        train_data_backbones = sum(train_data_backbones, [])
        test_data_backbones = test_data_backbones[0]    #sum(test_data_backbones, [])
        valid_data_backbones = sum(valid_data_backbones, [])
        train_data, test_data, valid_data = train_data_backbones, test_data_backbones, valid_data_backbones
    else:
        train_data = sum(train_data_all_atoms, []) + sum(train_data_backbones, [])
        test_data = test_data_all_atoms[0] + test_data_backbones[0]     #sum(test_data_all_atoms, []) + sum(test_data_backbones, [])
        valid_data = sum(valid_data_all_atoms, []) + sum(valid_data_backbones, [])

    # Shuffle each dataset with the same random seed
    random.seed(42)
    for dataset in (train_data, test_data, valid_data):
        random.shuffle(dataset)

    return CustomDataset(train_data), CustomDataset(test_data), CustomDataset(valid_data)

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()

        pt = (probs * targets_one_hot).sum(dim=1).clamp(min=1e-6)
        focal_term = (1 - pt) ** self.gamma
        log_pt = (log_probs * targets_one_hot).sum(dim=1)

        if self.alpha is not None:
            alpha_t = self.alpha.to(targets.device)[targets]
            loss = -alpha_t * focal_term * log_pt
        else:
            loss = -focal_term * log_pt

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def training_phase(model, train_loader, valid_loader, criterion, optimizer, scheduler, num_epochs, epoch_scheduler_act, device, max_norm, patience=20, min_delta=1e-4, lambda_loss=0.2):
    # Store loss values
    train_losses = []
    val_losses = []
    prev_lr = optimizer.param_groups[0]['lr']

    best_loss = float('inf')
    counter = 0  # For early stopping

    for epoch in range(num_epochs):
        
        if isinstance(criterion, FocalLoss) and epoch >= epoch_scheduler_act:
            criterion.gamma = min(2.0, epoch * 0.2)

        model.train()
        total_loss = 0.0  # Track total loss

        for idx, (class_label, _, features, fingerprints) in enumerate(train_loader):
            features, fingerprints, class_label = features.to(device), fingerprints.to(device), class_label.to(device)

            # Forward pass
            outputs = model(features, fingerprints)
            loss = criterion(outputs, class_label)

            probs = F.softmax(outputs, dim=1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
            loss += entropy * lambda_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Apply max-norm constraints
            for module in model.modules():
                if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                    utils.clip_grad_norm_(module.parameters(), max_norm)

            optimizer.step()

            if scheduler.__class__.__name__ == 'CosineAnnealingWarmRestarts':
                if epoch >= epoch_scheduler_act:
                    scheduler.step(epoch + idx / len(train_loader))

            total_loss += loss.item()  # Accumulate batch loss

        epoch_loss = total_loss / len(train_loader)  # Compute average loss per batch
        train_losses.append(epoch_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for class_label, _, features, fingerprints in valid_loader:
                features, fingerprints, class_label = features.to(device), fingerprints.to(device), class_label.to(device)
                outputs = model(features, fingerprints)
                loss = criterion(outputs, class_label)
                probs = F.softmax(outputs, dim=1)
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
                loss += entropy * lambda_loss
                val_loss += loss.item()
            val_loss /= len(valid_loader)
            val_losses.append(val_loss)

        if scheduler.__class__.__name__ == 'ReduceLROnPlateau':
            if epoch >= epoch_scheduler_act:
                scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        if current_lr != prev_lr:
            print(f" *** Epoch {epoch+1}: Learning rate changed from {prev_lr:.3e} to {current_lr:.3e}")
            prev_lr = current_lr

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {epoch_loss:.4e}, Valid Loss: {val_loss:.4e}")

        # ===== Early Stopping Check =====
        if val_loss + min_delta < best_loss:
            best_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (best val loss: {best_loss:.4e})")
                break
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'training_loss': train_losses,
        'validation_loss': val_losses,
        # Optional: any other info (scheduler, metrics, etc.)
    }
    torch.save(checkpoint, 'checkpoint.pth')

    return train_losses, val_losses

def evaluation_phase(model, loader, device, uncertain=False, threshold=0.9, temp_scaler=None):
    model.eval()  # Set model to evaluation mode

    all_preds = []
    all_labels = []

    with torch.no_grad():  # Disable gradient calculations
        for class_label, _, features, fingerprints in loader:
            features, fingerprints = features.to(device), fingerprints.to(device)
            
            # Forward pass
            outputs = model(features, fingerprints)
            
            # Apply temperature scaling if provided
            if temp_scaler is not None:
                outputs = temp_scaler(outputs.to(device))  # Scale logits by learned T

            # Convert logits to predicted class labels
            if uncertain:
                prob = torch.softmax(outputs, dim=1)  # Apply softmax to get probabilities  
                preds = custom_predict(prob.cpu().numpy(), threshold)  # Apply custom prediction function
            else:
                preds = torch.argmax(outputs, dim=1)  

            all_preds.extend(preds.cpu().numpy())  # Store predictions
            all_labels.extend(class_label.numpy())  # Store true labels

    # Now `all_preds` contains predicted labels, and `all_labels` contains actual labels

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Accuracy
    accuracy = accuracy_score(all_labels, all_preds)

    # Precision, Recall, and F1-score (macro/weighted for imbalance)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=('weighted' if uncertain else 'binary'), zero_division=0)

    # Cohen's Kappa
    kappa = cohen_kappa_score(all_labels, all_preds)

    conf_matrix = confusion_matrix(all_labels, all_preds)

    return accuracy, precision, recall, f1, kappa, conf_matrix, all_preds

def custom_predict(probabilities, threshold=0.9):
    predictions = []
    for prob in probabilities:
        if prob[0] > threshold:
            predictions.append(0)  # Class 0
        elif prob[1] > threshold:
            predictions.append(1)  # Class 1
        else:
            predictions.append(2)  # Class 2 (Uncertain)
    return torch.tensor(predictions, dtype=torch.float32)

def smooth_curve_same_length(data, window_size=5):
    pad = window_size // 2
    padded_data = np.pad(data, (pad, pad - 1 + window_size % 2), mode='edge')  # edge padding
    smoothed = np.convolve(padded_data, np.ones(window_size)/window_size, mode='valid')
    return smoothed

def plot_loss(train_losses, val_losses, loss_name):
    train_loss = smooth_curve_same_length(train_losses, window_size=5)
    valid_loss = smooth_curve_same_length(val_losses, window_size=5)
    plt.figure(figsize=(8, 5))
    #plt.scatter(np.arange(1, num_epochs+1)[::zoom], train_losses[::zoom], label="Train Loss", marker='o', alpha=0.3, color='blue')
    #plt.scatter(np.arange(1, num_epochs+1)[::zoom], val_losses[::zoom], label="Validation Loss", marker='o', linestyle='dashed', alpha=0.3, color='orange')
    plt.plot(train_loss, label="Train Loss")
    plt.plot(valid_loss, label="Validation Loss")
    #plt.ylim(-0.05, max(1, max(train_losses[::zoom]) + 0.05, max(val_losses[::zoom]) + 0.05))
    plt.ylim(bottom=-0.05)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(f'{loss_name}.eps', format='eps', bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(cf_train, cf_test, cf_name, uncertain=False):
    # Compute percentages
    conf_matrix_train_percent = cf_train / (cf_train.sum(axis=1, keepdims=True) + 1e-8) * 100
    conf_matrix_test_percent = cf_test / (cf_test.sum(axis=1, keepdims=True) + 1e-8) * 100

    # Labels
    labels = ['Orthosteric', 'Allosteric'] + (['Uncertain'] if uncertain else [])

    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Train Confusion Matrix
    ax1 = sn.heatmap(conf_matrix_train_percent, annot=True, fmt=".2f", cmap="Greens",
                    xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Train Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Add support values under each percentage (diagonal in white)
    for i in range(cf_train.shape[0]):
        for j in range(cf_train.shape[1]):
            color = "white" if i == j else "black"
            ax1.text(j + 0.5, i + 0.6, f"({cf_train[i, j]})",
                    ha='center', va='center', fontsize=10, color=color)

    # Test Confusion Matrix
    ax2 = sn.heatmap(conf_matrix_test_percent, annot=True, fmt=".2f", cmap="Greens",
                    xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Test Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    # Add support values under each percentage (diagonal in white)
    for i in range(cf_test.shape[0]):
        for j in range(cf_test.shape[1]):
            color = "white" if i == j else "black"
            ax2.text(j + 0.5, i + 0.6, f"({cf_test[i, j]})",
                    ha='center', va='center', fontsize=10, color=color)

    # Adjust layout
    plt.tight_layout()
    plt.savefig(f'{cf_name}.eps', format='eps', bbox_inches='tight')
    plt.show()

def print_metrics(accuracy, precision, recall, f1, kappa):
    print("=" * 50)
    print("{:<15} {:>12} {:>12}".format("Metric", "Train (%)", "Test (%)"))
    print("=" * 50)
    print("{:<15} {:>12.2f} {:>12.2f}".format("Accuracy", accuracy[0] * 100, accuracy[1] * 100))
    print("{:<15} {:>12.2f} {:>12.2f}".format("Precision", precision[0] * 100, precision[1] * 100))
    print("{:<15} {:>12.2f} {:>12.2f}".format("Recall", recall[0] * 100, recall[1] * 100))
    print("{:<15} {:>12.2f} {:>12.2f}".format("F1-score", f1[0] * 100, f1[1] * 100))
    print("{:<15} {:>12.2f} {:>12.2f}".format("Cohen's Kappa", kappa[0], kappa[1]))
    print("=" * 50)

class HybridModel(nn.Module):
    def __init__(self, 
                 channels=[16, 32, 64, 128],
                 kernel_sizes=[5, 5, 3],
                 strides=[2, 2, 2],
                 paddings=[2, 2, 1],
                 pool_kernel_sizes=[2, 2, 2],
                 pool_strides=[2, 2, 2],
                 first_branch_hidden_layer_sizes=[256, 128],
                 second_branch_input_layer_size=2048,
                 second_branch_hidden_layer_sizes=[256, 128],
                 common_branch_hidden_layer_sizes=[128],
                 dropout_rate=0.5,
                 batch_norm=False,
                 activation_func='relu'):
        super(HybridModel, self).__init__()

        cnn_layers = []
        for i in range(len(kernel_sizes)):
            cnn_layers.append(nn.Conv1d(in_channels=channels[i], out_channels=channels[i+1], kernel_size=kernel_sizes[i], stride=strides[i], padding=paddings[i])) 
            cnn_layers.append(nn.BatchNorm1d(channels[i+1]) if batch_norm else nn.Identity())
            cnn_layers.append(nn.LeakyReLU(negative_slope=0.01) if activation_func == 'leaky' else nn.ReLU())
            cnn_layers.append(nn.MaxPool1d(kernel_size=pool_kernel_sizes[i], stride=pool_strides[i]))
        self.cnn_first_branch = nn.Sequential(*cnn_layers)

        first_branch_layers_fc = []
        flattening_factor = 2000 // np.prod(np.array(strides) * np.array(pool_strides))
        for i in range(len(first_branch_hidden_layer_sizes)):
            first_branch_layers_fc.append(nn.Linear(channels[-1] * flattening_factor if i == 0 else first_branch_hidden_layer_sizes[i-1], first_branch_hidden_layer_sizes[i]))
            first_branch_layers_fc.append(nn.BatchNorm1d(first_branch_hidden_layer_sizes[i]) if batch_norm else nn.Identity())
            first_branch_layers_fc.append(nn.LeakyReLU(negative_slope=0.01) if activation_func == 'leaky' else nn.ReLU())
            first_branch_layers_fc.append(nn.Dropout(dropout_rate))
        self.fc_first_branch = nn.Sequential(*first_branch_layers_fc)

        second_branch_layers = []
        for i in range(len(second_branch_hidden_layer_sizes)):
            second_branch_layers.append(nn.Linear(second_branch_input_layer_size if i == 0 else second_branch_hidden_layer_sizes[i-1], second_branch_hidden_layer_sizes[i]))
            second_branch_layers.append(nn.BatchNorm1d(second_branch_hidden_layer_sizes[i]) if batch_norm else nn.Identity())
            second_branch_layers.append(nn.LeakyReLU(negative_slope=0.01) if activation_func == 'leaky' else nn.ReLU())
            second_branch_layers.append(nn.Dropout(dropout_rate))
        self.second_branch = nn.Sequential(*second_branch_layers)

        common_branch_layers = []
        for i in range(len(common_branch_hidden_layer_sizes)):
            common_branch_layers.append(nn.Linear(first_branch_hidden_layer_sizes[-1] + second_branch_hidden_layer_sizes[-1] if i == 0 else common_branch_hidden_layer_sizes[i-1], common_branch_hidden_layer_sizes[i]))
            common_branch_layers.append(nn.BatchNorm1d(common_branch_hidden_layer_sizes[i]) if batch_norm else nn.Identity())
            common_branch_layers.append(nn.LeakyReLU(negative_slope=0.01) if activation_func == 'leaky' else nn.ReLU())
            common_branch_layers.append(nn.Dropout(dropout_rate))
        common_branch_layers.append(nn.Linear(common_branch_hidden_layer_sizes[-1], 2))
        self.common_branch = nn.Sequential(*common_branch_layers)

    def forward(self, timeseries, binary_vector):
        # CNN Forward
        cnn_features = self.cnn_first_branch(timeseries)  
        cnn_features = cnn_features.view(cnn_features.size(0), -1)  
        cnn_features = self.fc_first_branch(cnn_features)

        # MLP Forward
        mlp_features = self.second_branch(binary_vector)

        # Concatenate both features
        combined_features = torch.cat((cnn_features, mlp_features), dim=1)

        # Final classification
        output = self.common_branch(combined_features)
        return output
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Kaiming Normal Initialization for Linear layers
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                # Xavier Normal Initialization for Conv layers
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
def plot_test_data(data, prediction, reducer, miscalssified_name):
    X_test = []
    y_test = []
    protein_name = []
    for class_label, protein, _, fingerprints in data:
        X_test.append(fingerprints.numpy())
        y_test.append(class_label.numpy())
        protein_name.append(protein)
    X_test = np.stack(X_test)
    y_test = np.stack(y_test)

    embedding = reducer.transform(X_test)

    # Define appearance
    colors = ['dodgerblue', 'crimson']  # class 0 and 1
    true_classes = np.unique(y_test)
    markers = {
        'Correct': 'o',
        'Wrong': 'x',
        'Uncertain': '^'
    }

    # Plot
    plt.figure(figsize=(10, 6))

    for class_label in true_classes:
        class_name = 'Orthosteric' if class_label == 0 else 'Allosteric'
        mask_class = y_test == class_label

        correct = mask_class & (prediction == y_test)
        misclassified = mask_class & ((prediction != y_test) & (prediction != 2))
        uncertain = mask_class & (prediction == 2)

        for mask, mtype in zip([correct, misclassified, uncertain], ['Correct', 'Wrong', 'Uncertain']):
            if np.any(mask):  # avoid empty legend entries
                plt.scatter(
                    embedding[mask, 0], embedding[mask, 1],
                    c=colors[class_label],
                    marker=markers[mtype],
                    label=f"{class_name} - {mtype}",
                    alpha=0.3 if mtype == 'Correct' else 1.0,
                    s=25 if mtype == 'Correct' else 50,
                )
        
        for i, name in enumerate(protein_name):
            if prediction[i] != y_test[i]:
                x, y_coord = embedding[i]
                plt.text(x, y_coord - 1.5, name, fontsize=6, color='black', ha='center', va='center')

    plt.title("UMAP of Fingerprints with Misclassifications and Uncertain Class")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.legend()
    plt.grid(True)
    # Adjust layout
    plt.tight_layout()
    plt.savefig(f'{miscalssified_name}.eps', format='eps', bbox_inches='tight')
    plt.show()

def extract(data):
        X = []
        y = []
        for class_label, _, _, fingerprints in data:
            X.append(fingerprints.numpy())
            y.append(class_label.numpy())
        return np.stack(X), np.stack(y)

def umap_embedding(data, random_state=42, n_components=2, n_neighbors=20, min_dist=0.1, metric="jaccard", n_epochs=1000, n_jobs=1):
    X, y = extract(data)
    reducer = umap.UMAP(random_state=random_state, n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, n_jobs=n_jobs, n_epochs=n_epochs)
    reducer.fit(X, y)
    return reducer

def plot_dataset(train, test, validation, reducer, dataset_name):
    X_train, y_train = extract(train)
    X_test, y_test = extract(test)
    X_valid, y_valid = extract(validation)
    X_all = np.concatenate([X_train, X_test, X_valid])
    y_all = np.concatenate([y_train, y_test, y_valid])
    embedding = reducer.transform(X_all)

    plt.figure(figsize=(10, 6))
    class_colors = {0: 'dodgerblue', 1: 'crimson'}
    class_names = {0: 'Orthosteric', 1: 'Allosteric'}

    for class_label in [0, 1]:
        mask = y_all == class_label
        plt.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=class_colors[class_label],
            label=class_names[class_label],
            alpha=0.3,
            s=25
        )

    plt.title("UMAP: Orthosteric vs Allosteric")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.legend()
    plt.grid(True)
    # Adjust layout
    plt.tight_layout()
    plt.savefig(f'{dataset_name}.eps', format='eps', bbox_inches='tight')
    plt.show()

# Joint wrapper for multi-input Captum compatibility
class JointHybridWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, matrix_input, vector_input):
        x_matrix = self.model.cnn_first_branch(matrix_input)
        x_matrix = x_matrix.view(x_matrix.size(0), -1)
        x_matrix = self.model.fc_first_branch(x_matrix)

        x_vector = self.model.second_branch(vector_input)

        combined = torch.cat([x_matrix, x_vector], dim=1)
        return self.model.common_branch(combined)

# The feature attribution function
def feature_importance(model, matrix_input, vector_input, device, class_labels=("Class 0", "Class 1"), names=("Tot Dynamics", "Tot Fingerprint", "Avg Dynamics", "Avg Fingerprint")):
    model_wrapper = JointHybridWrapper(model).eval().to(device)

    matrix_input = matrix_input.to(device).requires_grad_()
    vector_input = vector_input.to(device).requires_grad_()

    baseline_matrix = torch.zeros_like(matrix_input)
    baseline_vector = torch.zeros_like(vector_input)

    ig = IntegratedGradients(model_wrapper)
    scores = {}

    for target_class in [0, 1]:
        attr_matrix, attr_vector = ig.attribute(
            inputs=(matrix_input, vector_input),
            baselines=(baseline_matrix, baseline_vector),
            target=target_class,
        )

        matrix_sum = attr_matrix.abs().sum().item()
        vector_sum = attr_vector.abs().sum().item()
        matrix_mean = attr_matrix.abs().mean().item()
        vector_mean = attr_vector.abs().mean().item()

        total_sum = matrix_sum + vector_sum
        total_mean = matrix_mean + vector_mean

        scores[target_class] = {
            "matrix_sum": matrix_sum / total_sum,
            "vector_sum": vector_sum / total_sum,
            "matrix_mean": matrix_mean / total_mean,
            "vector_mean": vector_mean / total_mean
        }

    # Average over both classes
    scores["average"] = {
        "matrix_sum": (scores[0]["matrix_sum"] + scores[1]["matrix_sum"]) / 2,
        "vector_sum": (scores[0]["vector_sum"] + scores[1]["vector_sum"]) / 2,
        "matrix_mean": (scores[0]["matrix_mean"] + scores[1]["matrix_mean"]) / 2,
        "vector_mean": (scores[0]["vector_mean"] + scores[1]["vector_mean"]) / 2
    }

    # Print table
    print("=" * 65)
    print("{:<20} {:<15} {:<15} {:<15}".format("Metric", class_labels[0], class_labels[1], "Average"))
    print("=" * 65)

    def fmt(x): return f"{100 * x:.2f}%"

    print("{:<20} {:<15} {:<15} {:<15}".format(
        names[0], fmt(scores[0]['matrix_sum']), fmt(scores[1]['matrix_sum']), fmt(scores['average']['matrix_sum'])
    ))
    print("{:<20} {:<15} {:<15} {:<15}".format(
        names[1], fmt(scores[0]['vector_sum']), fmt(scores[1]['vector_sum']), fmt(scores['average']['vector_sum'])
    ))
    print("-" * 65)
    print("{:<20} {:<15} {:<15} {:<15}".format(
        names[2], fmt(scores[0]['matrix_mean']), fmt(scores[1]['matrix_mean']), fmt(scores['average']['matrix_mean'])
    ))
    print("{:<20} {:<15} {:<15} {:<15}".format(
        names[3], fmt(scores[0]['vector_mean']), fmt(scores[1]['vector_mean']), fmt(scores['average']['vector_mean'])
    ))
    print("=" * 65)

    return scores  # in case you want to save or use them

def plot_confusion_matrix_2(cf_train=None, cf_test=None, cf_name="confusion_matrix", uncertain=False, fontsize=10):
    # Labels
    labels = ['Orthosteric', 'Allosteric'] + (['Uncertain'] if uncertain else [])

    matrices = []
    titles = []

    if cf_train is not None:
        conf_matrix_train_percent = cf_train / (cf_train.sum(axis=1, keepdims=True) + 1e-8) * 100
        matrices.append((conf_matrix_train_percent, cf_train))
        titles.append("Train Confusion Matrix")

    if cf_test is not None:
        conf_matrix_test_percent = cf_test / (cf_test.sum(axis=1, keepdims=True) + 1e-8) * 100
        matrices.append((conf_matrix_test_percent, cf_test))
        titles.append("Test Confusion Matrix")

    if not matrices:
        raise ValueError("At least one of cf_train or cf_test must be provided.")

    # Create subplots
    fig, axes = plt.subplots(1, len(matrices), figsize=(7 * len(matrices), 6))

    if len(matrices) == 1:
        axes = [axes]  # make iterable

    for ax, (percent_matrix, raw_matrix), title in zip(axes, matrices, titles):
        heatmap = sn.heatmap(percent_matrix, annot=True, fmt=".2f", cmap="Greens",
                             xticklabels=labels, yticklabels=labels, ax=ax, cbar=False, annot_kws={"size": fontsize})
        ax.set_title(title, fontsize=fontsize)
        ax.set_xlabel("Predicted", fontsize=fontsize)
        ax.set_ylabel("Actual", fontsize=fontsize)

        ax.set_xticklabels(labels, fontsize=fontsize-2)
        ax.set_yticklabels(labels, fontsize=fontsize-2, rotation=90)

        for i in range(raw_matrix.shape[0]):
            for j in range(raw_matrix.shape[1]):
                color = "white" if i == j else "black"
                heatmap.text(j + 0.5, i + 0.6, f"({raw_matrix[i, j]})",
                             ha='center', va='center', fontsize=fontsize, color=color)

    plt.tight_layout()
    plt.savefig(f'{cf_name}.eps', format='eps', bbox_inches='tight')
    plt.show()

class FCBranchImputer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(2048, 8),
            nn.ReLU(),
            nn.Dropout(0.8),
            nn.Linear(8, 8)
        )
        
    def forward(self, x):
        return self.model(x)
    
def print_test_classification(testing_data, prediction):
    # Group entries by protein
    protein_entries = defaultdict(list)
    for i, (label, protein, _, _) in enumerate(testing_data):
        true_label = 'Allosteric' if label == 1 else 'Orthosteric'
        pred_label = 'Allosteric' if prediction[i] == 1 else 'Uncertain' if prediction[i] == 2 else 'Orthosteric'
        check = "✔️" if true_label == pred_label else "❌" if pred_label != 'Uncertain' else "❓"
        protein_entries[protein].append((true_label, pred_label, check))

    # Sort protein names
    sorted_proteins = sorted(protein_entries.keys())

    # Print table header
    print("=" * 90)
    print("{:<15} {:<20} {:<30} {:<20}".format("Ligand", "True Class", "Predicted Class(es)", "Check(s)"))
    print("=" * 90)

    for protein in sorted_proteins:
        entries = protein_entries[protein]
        # Assume all entries have the same true label
        true_label = entries[0][0]
        pred_labels = [pred for _, pred, _ in entries]
        checks = [check for _, _, check in entries]

        # Remove duplicates while preserving order
        def dedup(seq):
            seen = set()
            return [x for x in seq if not (x in seen or seen.add(x))]

        pred_labels = dedup(pred_labels)
        checks = dedup(checks)

        pred_str = " / ".join(pred_labels)
        check_str = " / ".join(checks)

        print("{:<15} {:<20} {:<30} {:<20}".format(protein, true_label, pred_str, check_str))

    print("=" * 90)

def training_imputer(model, imputer, optimizer, loss_function, train_loader, valid_loader, epochs, device):
    train_losses = []
    val_losses = []

    model.eval()  # Freeze your main model for now

    for epoch in range(epochs):
        total_loss = 0.0
        for _, _, cnn_input, binary_input in train_loader:
            binary_input = binary_input.to(device)
            cnn_input = cnn_input.to(device)

            # Forward through frozen branches
            cnn_features = model.cnn_first_branch(cnn_input)
            cnn_flat = cnn_features.view(cnn_features.size(0), -1)
            with torch.no_grad():
                target_fc_out = model.fc_first_branch(cnn_flat)  # (batch_size, 8)

            # Train imputer
            imputer_output = imputer(binary_input)
            train_loss = loss_function(imputer_output, target_fc_out)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
            total_loss += train_loss.item()
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        imputer.eval()
        val_loss = 0

        with torch.no_grad():
            for _, _, val_cnn, val_binary in valid_loader:
                val_binary = val_binary.to(device)
                val_cnn = val_cnn.to(device)

                val_cnn_features = model.cnn_first_branch(val_cnn)
                val_cnn_flat = val_cnn_features.view(val_cnn_features.size(0), -1)
                val_target_fc_out = model.fc_first_branch(val_cnn_flat)

                val_imputer_out = imputer(val_binary)
                loss = loss_function(val_imputer_out, val_target_fc_out)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(valid_loader)
        val_losses.append(avg_val_loss)
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': imputer.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'training_loss': train_losses,
        'validation_loss': val_losses,
    }
    torch.save(checkpoint, 'checkpoint_imputer.pth')
    return train_losses, val_losses

def forward_with_imputation(model, imputer, binary_input):
    # binary_input shape: (batch_size, 2048)
    with torch.no_grad():
        imputed_fc = imputer(binary_input)
        second_out = model.second_branch(binary_input)
        concat = torch.cat([imputed_fc, second_out], dim=1)
        out = model.common_branch(concat)
    return out

def evaluation_phase_imputer(model, imputer, loader, device, uncertain=False, threshold=0.9, temp_scaler=None):
    model.eval()  # Set model to evaluation mode
    imputer.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():  # Disable gradient calculations
        for class_label, _, features, fingerprints in loader:
            features, fingerprints = features.to(device), fingerprints.to(device)
            
            # Forward pass
            outputs = forward_with_imputation(model, imputer, fingerprints)
            
            # Apply temperature scaling if provided
            if temp_scaler is not None:
                outputs = temp_scaler(outputs.to(device))  # Scale logits by learned T

            # Convert logits to predicted class labels
            if uncertain:
                prob = torch.softmax(outputs, dim=1)  # Apply softmax to get probabilities  
                preds = custom_predict(prob.cpu().numpy(), threshold)  # Apply custom prediction function
            else:
                preds = torch.argmax(outputs, dim=1)  

            all_preds.extend(preds.cpu().numpy())  # Store predictions
            all_labels.extend(class_label.numpy())  # Store true labels

    # Now `all_preds` contains predicted labels, and `all_labels` contains actual labels

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Accuracy
    accuracy = accuracy_score(all_labels, all_preds)

    # Precision, Recall, and F1-score (macro/weighted for imbalance)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=('weighted' if uncertain else 'binary'), zero_division=0)

    # Cohen's Kappa
    kappa = cohen_kappa_score(all_labels, all_preds)

    conf_matrix = confusion_matrix(all_labels, all_preds)

    return accuracy, precision, recall, f1, kappa, conf_matrix, all_preds