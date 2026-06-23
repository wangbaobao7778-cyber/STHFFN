import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
import os
import logging
import sys
import time
import random
import datetime  
import shutil  
import json  
import matplotlib.pyplot as plt
from torch.nn.functional import dropout
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold

from models.DualBranchModel import DualBranchRecurrentModel
from dataloader.VFTDataLoader import load_raw_data, augment_data_odd_even, DualModalityDataset

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch.nn.functional import dropout, softmax 

# ==========================================
# 1. Utility Functions
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_logger(save_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(message)s')

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if save_path:
        fh = logging.FileHandler(save_path, mode='w', encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger

def close_logger(logger):
    handlers = logger.handlers[:]
    for handler in handlers:
        handler.close()
        logger.removeHandler(handler)


def log_hyperparameters(logger, args):
    logger.info("=" * 30)
    logger.info("Current Configuration (Hyperparameters):")
    args_dict = vars(args)
    logger.info(json.dumps(args_dict, indent=4))
    logger.info("=" * 30)


def plot_loss_curve(train_losses, val_losses, save_path, fold_idx):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Val Loss', color='red', linestyle='--')
    plt.title(f'Fold {fold_idx} Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, f'loss_curve_fold_{fold_idx}.png'))
    plt.close()


# ==========================================
# 3. Early Stopping
# ==========================================
class EarlyStopping:
    def __init__(self, patience=10, verbose=False, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.path = path
        self.counter = 0
        self.early_stop = False

        self.best_acc = -np.Inf
        self.best_loss = np.Inf

    def __call__(self, val_acc, val_loss, model, logger):
        if val_acc > self.best_acc:
            if self.verbose:
                logger.info(f'Validation Acc increased ({self.best_acc:.4f} --> {val_acc:.4f}). Saving model...')
            self.best_acc = val_acc
            self.best_loss = val_loss 
            self.save_checkpoint(model)
            self.counter = 0 

        elif val_acc == self.best_acc:
            if val_loss < self.best_loss:
                if self.verbose:
                    logger.info(
                        f'Acc same ({self.best_acc:.4f}), but Loss decreased ({self.best_loss:.4f} --> {val_loss:.4f}). Saving model...')
                self.best_loss = val_loss
                self.save_checkpoint(model)
                self.counter = 0  
            else:
                self.counter += 1
                if self.verbose:
                    logger.info(
                        f'EarlyStopping counter: {self.counter} out of {self.patience} (Acc same, Loss not improved)')

        else:
            self.counter += 1
            if self.verbose:
                logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience} (Acc decreased)')

        if self.counter >= self.patience:
            self.early_stop = True

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)


def calculate_metrics(all_labels, all_preds, all_probs):
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs[:, 1])
    except:
        auc = 0.5 

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc
    }

# ==========================================
# 4. Training and Evaluation
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    for oxy, dxy, labels in loader:
        oxy, dxy, labels = oxy.to(device), dxy.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(oxy, dxy)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        probs = softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())

    metrics = calculate_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
    return running_loss / len(loader.dataset), metrics


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for oxy, dxy, labels in loader:
            oxy, dxy, labels = oxy.to(device), dxy.to(device), labels.to(device)
            outputs = model(oxy, dxy)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * labels.size(0)

            probs = softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    metrics = calculate_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))
    return running_loss / len(loader.dataset), metrics

# ==========================================
# 5. Main Function
# ==========================================

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='../Dual_Gate_Model/data/VFT')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--hidden_dims', type=int, default=64)
    parser.add_argument('--head', type=int, default=2)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--k_memory', type=int, default=10)
    parser.add_argument('--dropout',type=float,default=0.4)
    parser.add_argument('--attn_drop',type=float,default=0.4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--optim_patience', type=int, default=5, help='Halve learning rate every optim_patience epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--exp_name', type=str, default='dual_branch')
    parser.add_argument('--k_folds', type=int, default=5)
    parser.add_argument('--roi_mode',type=str, default='original',choices=('original', 'full', 'hemi_4_5', 'hemi_5_4','three_columns'),
                        help='original: 6 regions, full: no partition, hemi_4_5: left 4 right 5, three_columns: 3 equal parts')
    parser.add_argument('--special note',type=str,default='Baseline Experiment')
    return parser.parse_args()


def main():
    args = get_args()
    set_seed(args.seed)

    current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    temp_folder_name = f"temp_{args.exp_name}_{current_time}_kfold_5metrics"
    temp_save_path = os.path.join(args.save_dir, temp_folder_name)
    final_folder_name = f"{args.exp_name}_{current_time}_kfold_metrics"
    final_save_path = os.path.join(args.save_dir, final_folder_name)

    os.makedirs(temp_save_path, exist_ok=True)
    logger = get_logger(os.path.join(temp_save_path, 'train.log'))

    try:
        logger.info(f"Start {args.k_folds}-Fold Cross Validation (Strict Subject Separation)")
        log_hyperparameters(logger, args)

        X_oxy_all, X_dxy_all, y_all = load_raw_data(args)

        logger.info(f"Loaded raw data. Total subjects: {len(y_all)}")

        kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

        fold_final_metrics = []
        device = torch.device(args.device)

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_oxy_all)):
            logger.info(f"\n{'=' * 20} Fold [{fold + 1}/{args.k_folds}] {'=' * 20}")
            logger.info(f"Train subjects: {len(train_idx)}, Val subjects: {len(val_idx)}")

            X_train_oxy_raw = X_oxy_all[train_idx]
            X_train_dxy_raw = X_dxy_all[train_idx]
            y_train_raw = y_all[train_idx]

            X_val_oxy_raw = X_oxy_all[val_idx]
            X_val_dxy_raw = X_dxy_all[val_idx]
            y_val_raw = y_all[val_idx]

            train_oxy_aug, train_dxy_aug, train_y_aug = augment_data_odd_even(X_train_oxy_raw, X_train_dxy_raw, y_train_raw)
            val_oxy_aug, val_dxy_aug, val_y_aug = augment_data_odd_even(X_val_oxy_raw, X_val_dxy_raw, y_val_raw)

            logger.info(f"Augmented Train Samples: {len(train_y_aug)} | Augmented Val Samples: {len(val_y_aug)}")

            train_dataset = DualModalityDataset(train_oxy_aug, train_dxy_aug, train_y_aug)
            val_dataset = DualModalityDataset(val_oxy_aug, val_dxy_aug, val_y_aug)

            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                      num_workers=args.num_workers)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers)

            model = DualBranchRecurrentModel(
                embed_dim=args.hidden_dims,
                num_heads=args.head,
                depth=args.depth,
                k_memory=args.k_memory,
                num_classes=args.num_classes,
                drop=args.dropout,
                attn_drop=args.attn_drop,
                roi_mode=args.roi_mode
            ).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                             patience=args.optim_patience)

            best_model_path = os.path.join(temp_save_path, f'best_model_fold_{fold}.pt')
            early_stopping = EarlyStopping(patience=args.patience, verbose=False, path=best_model_path)

            train_losses = []
            val_losses = []

            for epoch in range(args.epochs):
                train_loss, t_m = train_one_epoch(model, train_loader, criterion, optimizer, device)
                val_loss, v_m = evaluate(model, val_loader, criterion, device)

                train_losses.append(train_loss)
                val_losses.append(val_loss)

                if (epoch + 1) % 5 == 0 or epoch == 0:
                    logger.info(f"Fold {fold + 1} Epoch [{epoch + 1}/{args.epochs}] "
                                f"T_Loss: {train_loss:.4f} | T_Acc: {t_m['acc']:.4f} T_Pre: {t_m['precision']:.4f} T_Rec: {t_m['recall']:.4f} T_F1: {t_m['f1']:.4f} T_AUC: {t_m['auc']:.4f}")
                    logger.info(
                        f"V_Loss: {val_loss:.4f} | V_Acc: {v_m['acc']:.4f} V_Pre: {v_m['precision']:.4f} V_Rec: {v_m['recall']:.4f} V_F1: {v_m['f1']:.4f} V_AUC: {v_m['auc']:.4f}")

                early_stopping(val_acc=v_m['acc'], val_loss=val_loss, model=model, logger=logger)
                if early_stopping.early_stop:
                    break

            plot_loss_curve(train_losses, val_losses, temp_save_path, fold)

            if os.path.exists(best_model_path):
                model.load_state_dict(torch.load(best_model_path))
                f_loss, f_m = evaluate(model, val_loader, criterion, device)
                logger.info(
                    f"Fold {fold + 1} BEST Result -> Acc: {f_m['acc']:.4f}, Pre: {f_m['precision']:.4f}, Rec: {f_m['recall']:.4f}, F1: {f_m['f1']:.4f}, AUC: {f_m['auc']:.4f}")
                fold_final_metrics.append(f_m)
            else:
                fold_final_metrics.append({"acc": 0, "precision": 0, "recall": 0, "f1": 0, "auc": 0})

        logger.info("\n" + "=" * 30)
        logger.info(f"Final {args.k_folds}-Fold CV Summary:")
        for m_name in ["acc", "precision", "recall", "f1", "auc"]:
            vals = [f[m_name] for f in fold_final_metrics]
            logger.info(f"{m_name.upper()}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
        logger.info("=" * 30)

        close_logger(logger)
        if os.path.exists(temp_save_path):
            os.rename(temp_save_path, final_save_path)
            print(f"Saved to: {final_save_path}")

    except Exception as e:
        close_logger(logger)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()