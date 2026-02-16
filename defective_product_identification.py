import copy
import glob
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from PIL import Image

# 1. 設定とハイパーパラメータ
CONFIG = {
    "seed": 42,
    "img_size": 512,  # 1024x1024から512x512へリサイズ
    "batch_size": 8,  # GPUメモリに応じて調整
    "epochs": 20,
    "lr": 1e-4,
    "num_classes": 1,  # 二値分類 (0: Good, 1: Bad)
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "./dataset",  # データセットのルートディレクトリ
}


# 再現性の確保(シード値の設定)
def set_seed(seed=25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(CONFIG["seed"])


def log_device_status(stage=""):
    device = torch.device(CONFIG["device"])
    prefix = f"[{stage}] " if stage else ""
    print(f"{prefix}Selected device: {device}")
    print(f"{prefix}CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"{prefix}CUDA version: {torch.version.cuda}")
        print(f"{prefix}GPU: {torch.cuda.get_device_name(0)}")
        print(f"{prefix}Current device index: {torch.cuda.current_device()}")
        print(
            f"{prefix}GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MiB"
        )
        print(
            f"{prefix}GPU memory reserved: {torch.cuda.memory_reserved() / 1024**2:.1f} MiB"
        )
    else:
        print(f"{prefix}Running on CPU (CUDA not available).")


# 2. データセットと前処理
class IndustrialDefectDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        # RGBで読み込む
        image = Image.open(img_path).convert("RGB")
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(phase="train"):
    # 不均衡是正のためのデータ拡張
    if phase == "train":
        return transforms.Compose(
            [
                transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=180
                ),  # 円形製品のため回転による不変性を学習
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2
                ),  # 照明変動への対策
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


# 3. 損失関数: Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction="mean"):
        """
        alpha: 少数派クラス（Bad）への重み付け (0.25~0.75)
        gamma: 難易度に応じた重み付け (2.0)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        # BCE Lossの計算
        bce_loss = self.bce(inputs, targets.view(-1, 1))
        pt = torch.exp(-bce_loss)  # 正解クラスの確率

        # Focal Lossの計算: FL(pt) = -alpha * (1-pt)^gamma * log(pt)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


# 4. モデル定義
def build_model():
    # EfficientNet-B4の採用 (Pre-trained)
    model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)

    # 分類ヘッドの再設計
    # 元のclassifierを置き換え: Dropout -> Linear(1)
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, 1),  # 出力は1次元 (Logits)
    )
    return model


# 5. 学習ループと可視化 (Grad-CAM実装)
def train_model(model, loaders, criterion, optimizer, scheduler, num_epochs=20):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 10)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            corrects = 0
            total = 0

            for batch_idx, (inputs, labels) in enumerate(loaders[phase]):
                inputs = inputs.to(CONFIG["device"])
                labels = labels.to(CONFIG["device"])

                if epoch == 0 and phase == "train" and batch_idx == 0:
                    print(
                        f"[device-check] model: {next(model.parameters()).device}, inputs: {inputs.device}, labels: {labels.device}"
                    )

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    preds = (torch.sigmoid(outputs) > 0.5).float()  # 閾値0.5で判定
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                corrects += torch.sum(preds.view(-1) == labels.data)
                total += labels.size(0)

            epoch_loss = running_loss / total
            epoch_acc = corrects.double() / total

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val":
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)
                scheduler.step()  # 学習率の調整

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

    print(f"Best Val Acc: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model, history


# Grad-CAM用のフック関数
activations = None
gradients = None


def forward_hook(module, input, output):
    global activations
    activations = output


def backward_hook(module, grad_in, grad_out):
    global gradients
    gradients = grad_out[0]


def visualize_gradcam(model, image_tensor, label_idx=None):
    """
    レポート5.1: 説明可能性のためのGrad-CAM可視化
    """
    global activations, gradients
    model.eval()

    # 最後の畳み込み層にフックを登録 (EfficientNet-B4の場合)
    target_layer = model.features[-1]
    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor.unsqueeze(0).to(CONFIG["device"]))
    pred_score = torch.sigmoid(output).item()

    # バックプロパゲーション
    model.zero_grad()
    output.backward()

    # Grad-CAMの計算
    pooled_gradients = torch.mean(gradients, dim=(0, 2, 3))
    for i in range(activations.size(1)):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=1).squeeze()
    heatmap = np.maximum(heatmap.cpu().detach().numpy(), 0)
    heatmap /= torch.max(heatmap).item()  # 正規化

    # フックの削除
    handle_f.remove()
    handle_b.remove()

    return heatmap, pred_score


if __name__ == "__main__":
    print("Initializing...")

    if CONFIG["device"] == "cuda":
        torch.backends.cudnn.benchmark = True

    log_device_status(stage="startup")

    data_root = CONFIG["data_dir"]
    good_dir = os.path.join(data_root, "good")
    bad_dir = os.path.join(data_root, "bad")

    def collect_files(root_dir):
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
        files = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(root_dir, pattern)))
        return sorted(files)

    good_files = collect_files(good_dir)
    bad_files = collect_files(bad_dir)

    if not good_files or not bad_files:
        raise FileNotFoundError(
            f"Dataset files not found. good: {len(good_files)}, bad: {len(bad_files)}"
        )

    all_files = good_files + bad_files
    # 0: Good, 1: Bad
    all_labels = [0] * len(good_files) + [1] * len(bad_files)

    # Train/Val分割 (Stratified Splitで比率を維持)
    X_train, X_val, y_train, y_val = train_test_split(
        all_files,
        all_labels,
        test_size=0.2,
        stratify=all_labels,
        random_state=CONFIG["seed"],
    )

    train_dataset = IndustrialDefectDataset(
        X_train, y_train, transform=get_transforms("train")
    )
    val_dataset = IndustrialDefectDataset(X_val, y_val, transform=get_transforms("val"))

    dataloaders = {
        "train": DataLoader(
            train_dataset, batch_size=CONFIG["batch_size"], shuffle=True
        ),
        "val": DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False),
    }

    model = build_model()
    model = model.to(CONFIG["device"])

    log_device_status(stage="after-model-to")

    # Focal Lossの適用 (alpha=0.75 で不良品(ラベル1)の重みを大きくする意図)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)

    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

    trained_model, history = train_model(
        model, dataloaders, criterion, optimizer, scheduler, num_epochs=CONFIG["epochs"]
    )

    # モデルの保存
    model_dir = "model"
    os.makedirs(model_dir, exist_ok=True)
    torch.save(
        trained_model.state_dict(),
        os.path.join(model_dir, "defect_detection_model.pth"),
    )
    print("Training Completed & Model Saved.")

    print("Code check passed. Ready to run with actual data.")
