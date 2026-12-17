"""
========================================================================================
BÀI TOÁN: NHẬN DIỆN LÀN ĐƯỜNG (LANE DETECTION) BẰNG MẠNG SEMANTIC SEGMENTATION CNN
----------------------------------------------------------------------------------------
Kiến trúc: Mạng CNN tự thiết kế (Custom PyTorch) kế thừa từ Bài thực hành 03 (CNN.md)
  - ENCODER: 4 khối tích chập Conv2d + GroupNorm + ReLU + MaxPool (từ MoneyBackbone)
  - DECODER: 4 khối ConvTranspose2d + Skip Connections (U-Net style) khôi phục độ phân giải
  - HÀM LOSS: Kết hợp BCEWithLogitsLoss + DiceLoss (đặc trị mất cân bằng điểm ảnh vạch đường)
  - HẬU XỬ LÝ: Lọc làn xe chạy (Ego-Lane) + Làm mượt thời gian EMA để tô hành lang xanh

Cách sử dụng:
  1. Huấn luyện mô hình từ tập dữ liệu Label/:
     python lane_seg_cnn.py --train --epochs 10
  2. Chạy kiểm thử trên video:
     python lane_seg_cnn.py Picture/xulyanh_label.mp4
  3. Chạy kiểm thử trên 1 ảnh tĩnh:
     python lane_seg_cnn.py Picture/d1.jpg
========================================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF


# ======================================================================================
# 1. KIẾN TRÚC MẠNG SEMANTIC SEGMENTATION CNN (LaneSegNet)
# ======================================================================================

class LaneSegBackbone(nn.Module):
    """
    Backbone tự xây dựng dựa trên kiến trúc MoneyBackbone (Bài thực hành 03).
    Gồm 4 khối tích chập Conv2d + GroupNorm + ReLU + MaxPool2d.
    Tổng độ thu nhỏ (stride) = 8.
    """
    def __init__(self):
        super().__init__()
        # Khối 1: 3 -> 32 kênh
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # Giảm 1/2 kích thước
        )
        # Khối 2: 32 -> 64 kênh
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # Giảm 1/4 kích thước
        )
        # Khối 3: 64 -> 128 kênh
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # Giảm 1/8 kích thước
        )
        # Khối 4: 128 -> 128 kênh (tăng cường đặc trưng ngữ cảnh, giữ nguyên độ phân giải)
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True)
        )
        self.out_channels = 128

    def forward(self, x):
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        f4 = self.block4(f3)
        return f1, f2, f3, f4


class LaneSegNet(nn.Module):
    """
    Mạng phân đoạn vạch kẻ đường hoàn chỉnh (Encoder - Decoder với Skip Connections).
    - Encoder: Trích xuất đặc trưng hình học từ ảnh đường nhựa.
    - Decoder: Khôi phục lại độ phân giải ban đầu và dự đoán xác suất từng pixel là vạch kẻ.
    Tổng tham số: ~430,000 (cực kỳ nhẹ, tốc độ >30 FPS trên CPU).
    """
    def __init__(self):
        super().__init__()
        self.encoder = LaneSegBackbone()

        # Decoder tầng 1: 128 -> 64 kênh (ghép với f3: 128 kênh -> tổng 192 kênh)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up1 = nn.Sequential(
            nn.Conv2d(64 + 128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True)
        )

        # Decoder tầng 2: 64 -> 32 kênh (ghép với f2: 64 kênh -> tổng 96 kênh)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up2 = nn.Sequential(
            nn.Conv2d(32 + 64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True)
        )

        # Decoder tầng 3: 32 -> 16 kênh (ghép với f1: 32 kênh -> tổng 48 kênh)
        self.up3 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv_up3 = nn.Sequential(
            nn.Conv2d(16 + 32, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True)
        )

        # Decoder tầng 4: Phục hồi hoàn toàn về kích thước ảnh ban đầu
        self.final_up = nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2)
        # Lớp dự đoán 1 kênh nhị phân (logits vạch đường)
        self.final_conv = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)

        # Tầng 1
        d1 = self.up1(f4)
        if d1.shape[2:] != f3.shape[2:]:
            d1 = nn.functional.interpolate(d1, size=f3.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.conv_up1(torch.cat([d1, f3], dim=1))

        # Tầng 2
        d2 = self.up2(d1)
        if d2.shape[2:] != f2.shape[2:]:
            d2 = nn.functional.interpolate(d2, size=f2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.conv_up2(torch.cat([d2, f2], dim=1))

        # Tầng 3
        d3 = self.up3(d2)
        if d3.shape[2:] != f1.shape[2:]:
            d3 = nn.functional.interpolate(d3, size=f1.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.conv_up3(torch.cat([d3, f1], dim=1))

        # Tầng 4 kết thúc
        d4 = self.final_up(d3)
        if d4.shape[2:] != x.shape[2:]:
            d4 = nn.functional.interpolate(d4, size=x.shape[2:], mode='bilinear', align_corners=False)
        out = self.final_conv(d4)
        return out


# ======================================================================================
# 2. HÀM MẤT MÁT (LOSS FUNCTION): KẾT HỢP BCE VÀ DICE LOSS
# ======================================================================================

class DiceBCELoss(nn.Module):
    """
    Vạch kẻ đường chỉ chiếm khoảng 1-3% diện tích ảnh (mất cân bằng lớp nghiêm trọng).
    - BCEWithLogitsLoss: Đảm bảo học tốt từng pixel riêng lẻ.
    - DiceLoss: Trực tiếp tối ưu hóa chỉ số giao nhau (IoU / F1-score) của toàn bộ vạch kẻ.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)

        # Dice Loss
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_score = (2.0 * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        dice_loss = 1.0 - dice_score

        return 0.5 * bce_loss + 0.5 * dice_loss


# ======================================================================================
# 3. BỘ NẠP DỮ LIỆU PHÂN ĐOẠN LÀN ĐƯỜNG (LaneDataset)
# ======================================================================================

class LaneDataset(Dataset):
    """
    Dataset đọc ảnh và nhãn đa giác (YOLO-seg txt) từ thư mục Label/Roboflow_Ready.
    Tự động rasterize đa giác thành mặt nạ nhị phân 2D (Binary Mask).
    """
    def __init__(self, data_pairs, img_size=(640, 360), augment=False):
        self.data_pairs = data_pairs  # List các tuple (img_path, txt_path)
        self.img_size = img_size      # (width, height)
        self.augment = augment

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        img_path, txt_path = self.data_pairs[idx]

        # Đọc ảnh an toàn với đường dẫn tiếng Việt
        raw_bytes = np.fromfile(img_path, dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        h_orig, w_orig = img.shape[:2]

        # Tạo mặt nạ nhị phân vạch kẻ đường từ file txt polygon
        mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # parts[0] là class_id (0: Lane), parts[1:] là tọa độ x1 y1 x2 y2 ...
                        coords = [float(x) for x in parts[1:]]
                        if len(coords) >= 6:
                            pts = (np.array(coords).reshape(-1, 2) * np.array([w_orig, h_orig])).astype(np.int32)
                            cv2.fillPoly(mask, [pts], 255)

        # Lật ngang ngẫu nhiên (Data Augmentation) khi train
        if self.augment and np.random.rand() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)

        # Resize về kích thước chuẩn vào mạng
        w_in, h_in = self.img_size
        img_resized = cv2.resize(img, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (w_in, h_in), interpolation=cv2.INTER_NEAREST)

        # Chuyển BGR sang RGB và đổi thành Tensor [0, 1]
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        tensor_img = TF.to_tensor(img_rgb)  # (3, H, W)
        tensor_mask = torch.from_numpy((mask_resized > 127).astype(np.float32)).unsqueeze(0)  # (1, H, W)

        return tensor_img, tensor_mask


# ======================================================================================
# 4. BỘ THEO DÕI & ỔN ĐỊNH LÀN ĐƯỜNG (LaneCorridorTracker)
# ======================================================================================

class LaneCorridorTracker:
    """
    Thuật toán lọc và vẽ hành lang làn xe chạy (Ego-Lane Corridor) khử giật:
    - Tìm vạch cạnh trái và vạch cạnh phải của xe.
    - Lọc ràng buộc độ dốc chụm về giữa đường (Inward Slope).
    - Bộ lọc EMA và bộ nhớ giữ vạch (Hold 15 frames) chống nhấp nháy vạch đứt.
    """
    def __init__(self, alpha=0.25, max_hold=15):
        self.alpha = alpha
        self.max_hold = max_hold
        self.smooth_left = None
        self.smooth_right = None
        self.left_hold = 0
        self.right_hold = 0

    def _find_best_lane(self, contours, h, w, side='left'):
        x_center = w / 2.0
        y_bot = h - 1
        y_top = int(h * 0.58)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 40:
                continue
            pts = cnt.reshape(-1, 2)
            ys = pts[:, 1]
            xs = pts[:, 0]
            if np.max(ys) < h * 0.55 or len(ys) < 8:
                continue

            poly = np.polyfit(ys, xs, 1)
            x_b = float(np.polyval(poly, y_bot))
            x_t = float(np.polyval(poly, y_top))

            if side == 'left':
                if x_b < x_center and x_b < x_t - 15:
                    if 0.15 * w <= x_b <= 0.48 * w and 0.35 * w <= x_t <= 0.65 * w:
                        score = area / (abs(x_center - x_b) + 40.0)
                        candidates.append((score, x_b, x_t, cnt))
            else:
                if x_b > x_center and x_b > x_t + 15:
                    if 0.52 * w <= x_b <= 0.88 * w and 0.35 * w <= x_t <= 0.65 * w:
                        score = area / (abs(x_b - x_center) + 40.0)
                        candidates.append((score, x_b, x_t, cnt))

        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0], reverse=True)
        best_score, best_xb, best_xt, best_cnt = candidates[0]
        pts_list = [best_cnt.reshape(-1, 2)]

        for sc, xb, xt, cnt in candidates[1:]:
            if abs(xb - best_xb) < 60 and abs(xt - best_xt) < 60:
                pts_list.append(cnt.reshape(-1, 2))

        all_pts = np.vstack(pts_list)
        poly = np.polyfit(all_pts[:, 1], all_pts[:, 0], 1)
        return float(np.polyval(poly, y_bot)), float(np.polyval(poly, y_top))

    def update(self, frame_shape, binary_mask):
        h, w = frame_shape[:2]
        y_bot = h - 1
        y_top = int(h * 0.58)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_left = self._find_best_lane(contours, h, w, side='left')
        raw_right = self._find_best_lane(contours, h, w, side='right')

        if raw_left is not None:
            if self.smooth_left is None:
                self.smooth_left = raw_left
            else:
                self.smooth_left = (
                    self.alpha * raw_left[0] + (1 - self.alpha) * self.smooth_left[0],
                    self.alpha * raw_left[1] + (1 - self.alpha) * self.smooth_left[1],
                )
            self.left_hold = 0
        else:
            self.left_hold += 1
            if self.left_hold > self.max_hold:
                self.smooth_left = None

        if raw_right is not None:
            if self.smooth_right is None:
                self.smooth_right = raw_right
            else:
                self.smooth_right = (
                    self.alpha * raw_right[0] + (1 - self.alpha) * self.smooth_right[0],
                    self.alpha * raw_right[1] + (1 - self.alpha) * self.smooth_right[1],
                )
            self.right_hold = 0
        else:
            self.right_hold += 1
            if self.right_hold > self.max_hold:
                self.smooth_right = None

        pts = None
        if self.smooth_left is not None and self.smooth_right is not None:
            if self.smooth_left[0] < self.smooth_right[0] - 100:
                pts = np.array([[
                    (int(self.smooth_left[0]), y_bot),
                    (int(self.smooth_left[1]), y_top),
                    (int(self.smooth_right[1]), y_top),
                    (int(self.smooth_right[0]), y_bot),
                ]], dtype=np.int32)
        return pts


# ======================================================================================
# 5. HUẤN LUYỆN MÔ HÌNH (TRAIN PIPELINE)
# ======================================================================================

def train_lane_model(epochs=10, batch_size=4, lr=0.0005, checkpoint_name="lane_seg_best.pth", data_dir_arg=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[HUAN LUYEN] Thiet bi su dung: {device}")
    if device.type == "cuda":
        print(f"[GPU INFO] Ten GPU: {torch.cuda.get_device_name(0)}")
        print(f"[GPU INFO] VRAM Kha dung: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    root_dir = Path(__file__).parent.resolve()
    if data_dir_arg:
        data_dir = Path(data_dir_arg)
        if not data_dir.is_absolute():
            data_dir = root_dir / data_dir
    else:
        cand1 = root_dir / "dataset_Roboflow" / "v6"
        cand2 = root_dir / "Label" / "Roboflow_Ready"
        data_dir = cand1 if cand1.exists() else cand2

    if not data_dir.exists():
        print(f"Loi: Khong tim thay thu muc dataset tai: {data_dir}")
        return

    print(f"[DATASET] Su dung thu muc: {data_dir}")

    # Kiem tra cau truc thu muc YOLO (train/images, valid/images) hay phang (flat)
    train_img_dir = data_dir / "train" / "images"
    if train_img_dir.exists():
        train_images = sorted(list(train_img_dir.glob("*.jpg")) + list(train_img_dir.glob("*.png")))
        train_pairs = []
        for img_p in train_images:
            txt_p = Path(str(img_p).replace("images", "labels")).with_suffix(".txt")
            if txt_p.exists():
                train_pairs.append((str(img_p), str(txt_p)))

        val_img_dir = data_dir / "valid" / "images"
        val_images = sorted(list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png"))) if val_img_dir.exists() else []
        val_pairs = []
        for img_p in val_images:
            txt_p = Path(str(img_p).replace("images", "labels")).with_suffix(".txt")
            if txt_p.exists():
                val_pairs.append((str(img_p), str(txt_p)))

        # Neu tap val qua it (< 10 mau), gop lai va chia theo ty le 85% train - 15% val de danh gia chuan xac
        if len(val_pairs) < 10 and len(train_pairs) > 20:
            all_pairs = train_pairs + val_pairs
            np.random.seed(42)
            indices = np.random.permutation(len(all_pairs))
            split = int(0.85 * len(all_pairs))
            train_pairs = [all_pairs[i] for i in indices[:split]]
            val_pairs = [all_pairs[i] for i in indices[split:]]
    else:
        images = sorted(list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png")))
        data_pairs = []
        for img_p in images:
            txt_p = img_p.with_suffix(".txt")
            if txt_p.exists():
                data_pairs.append((str(img_p), str(txt_p)))

        np.random.seed(42)
        indices = np.random.permutation(len(data_pairs))
        split = int(0.8 * len(data_pairs))
        train_pairs = [data_pairs[i] for i in indices[:split]]
        val_pairs = [data_pairs[i] for i in indices[split:]]

    print(f"[DATASET] Tim thay tong cong {len(train_pairs) + len(val_pairs)} cap anh-nhan!")
    if len(train_pairs) == 0:
        print("Loi: Khong tim thay cap du lieu hop le nao!")
        return

    train_loader = DataLoader(LaneDataset(train_pairs, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(LaneDataset(val_pairs, augment=False), batch_size=batch_size, shuffle=False)

    print(f"[SPLIT] Tap Train: {len(train_pairs)} anh | Tap Val: {len(val_pairs)} anh")

    # Khoi tao mang va bo toi uu
    model = LaneSegNet().to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_loss = float("inf")
    save_path = root_dir / checkpoint_name

    print("\n" + "=" * 70)
    print(f"BAT DAU HUAN LUYEN MANG LANESEGNET ({epochs} EPOCHS)")
    print("=" * 70)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)

        train_loss /= len(train_pairs)

        # Danh gia tren Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                preds = model(imgs)
                loss = criterion(preds, masks)
                val_loss += loss.item() * imgs.size(0)

                # Tinh Dice metric
                probs = torch.sigmoid(preds)
                pred_bin = (probs > 0.5).float()
                inter = (pred_bin * masks).sum()
                dice = (2.0 * inter + 1.0) / (pred_bin.sum() + masks.sum() + 1.0)
                val_dice += dice.item() * imgs.size(0)

        val_loss /= len(val_pairs)
        val_dice /= len(val_pairs)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:2d}/{epochs:2d} ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Dice/F1: {val_dice:.4f}")

        # Luu trong so tot nhat
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_dice": val_dice
            }, save_path)
            print(f"  -> Da luu Checkpoint tot nhat tai: {save_path.name}")

    print("=" * 70)
    print(f"[HOAN TAT] File model luu tai: {save_path}")


# ======================================================================================
# 6. SUY LUẬN & TRỰC QUAN HÓA (INFERENCE PIPELINE)
# ======================================================================================

def predict_frame(model, frame, device, tracker=None, net_size=(640, 360)):
    """
    Suy luan 1 khung hinh qua mang LaneSegNet va to hanh lang lan duong.
    """
    h_orig, w_orig = frame.shape[:2]
    w_in, h_in = net_size

    # Tien xu ly
    resized = cv2.resize(frame, (w_in, h_in))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor_in = TF.to_tensor(rgb).unsqueeze(0).to(device)

    # Suy luan mang CNN
    with torch.no_grad():
        logits = model(tensor_in)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    # Mask nhi phan kich thuoc anh goc
    pred_bin = (prob > 0.5).astype(np.uint8) * 255
    binary_mask = cv2.resize(pred_bin, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

    # To mau vach ke neon
    colored_mask = np.zeros_like(frame)
    colored_mask[binary_mask > 0] = (0, 255, 100)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(colored_mask, contours, -1, (255, 255, 255), 2)

    # To hanh lang xanh giua 2 lan
    corridor_overlay = np.zeros_like(frame)
    active_tracker = tracker if tracker is not None else LaneCorridorTracker(alpha=1.0, max_hold=0)
    pts = active_tracker.update(frame.shape, binary_mask)
    if pts is not None:
        cv2.fillPoly(corridor_overlay, pts, (0, 230, 50))
        cv2.line(corridor_overlay, (pts[0][0][0], pts[0][0][1]), (pts[0][1][0], pts[0][1][1]), (0, 255, 255), 4)
        cv2.line(corridor_overlay, (pts[0][3][0], pts[0][3][1]), (pts[0][2][0], pts[0][2][1]), (0, 255, 255), 4)

    blended = cv2.addWeighted(frame, 1.0, corridor_overlay, 0.35, 0)
    vis_overlay = cv2.addWeighted(blended, 0.75, colored_mask, 0.75, 0)

    # Ghep song song: Ben trai la Overlay, Ben phai la Pure Binary Mask
    display_w = 720
    display_h = int(h_orig * (display_w / max(w_orig, 1)))
    left_side = cv2.resize(vis_overlay, (display_w, display_h))
    mask_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    right_side = cv2.resize(mask_bgr, (display_w, display_h))

    cv2.putText(left_side, "LaneSegNet (Custom CNN) Overlay", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(right_side, "Predicted Binary Mask", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    combined = np.hstack([left_side, right_side])
    return combined, vis_overlay


def run_image_demo(model, device, image_path, root_dir):
    """Chay kiem thu tren 1 anh tinh."""
    raw_bytes = np.fromfile(image_path, dtype=np.uint8)
    frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        print(f"Loi: Khong doc duoc anh '{image_path}'")
        return

    tracker = LaneCorridorTracker(alpha=1.0, max_hold=0)
    combined, vis_overlay = predict_frame(model, frame, device, tracker=tracker)

    win_name = f"Custom CNN Lane Segmentation - {os.path.basename(image_path)}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1440, 780)
    cv2.imshow(win_name, combined)

    print(f"\nDa xu ly anh: {os.path.basename(image_path)}")
    print("  -> Phim [s]: Luu anh ket qua vao Result_picture/yolo_test/")
    print("  -> Phim bat ky de thoat...")

    key = cv2.waitKey(0) & 0xFF
    if key in (ord("s"), ord("S")):
        out_dir = root_dir / "Result_picture" / "yolo_test"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out_p = out_dir / f"{stem}_lane_seg_cnn.jpg"
        cv2.imencode(".jpg", combined)[1].tofile(str(out_p))
        print(f"  -> Da luu anh tai: {out_p}")

    cv2.destroyAllWindows()


def run_video_demo(model_path, video_path, root_dir, save_video=False, max_frames=None, no_gui=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[DEMO] Load model tu: {model_path}")

    model = LaneSegNet().to(device)
    if os.path.exists(model_path):
        try:
            ckpt = torch.load(model_path, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print("  -> Load trong so thanh cong!")
    else:
        print(f"  -> Chu y: Khong tim thay checkpoint '{model_path}', chay voi trong so ngau nhien.")

    model.eval()

    # Kiem tra neu dau vao la anh tinh
    if video_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        run_image_demo(model, device, video_path, root_dir)
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Loi: Khong mo duoc video '{video_path}'")
        return

    tracker = LaneCorridorTracker(alpha=0.25, max_hold=15)
    win_name = f"Custom CNN Lane Segmentation - {os.path.basename(video_path)}"
    if not no_gui:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1440, 780)

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    out_video_path = None
    if save_video:
        out_dir = root_dir / "Result_picture" / "yolo_test"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        out_video_path = str(out_dir / f"{stem}_lane_cnn_detected.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        print(f"\n[XUAT VIDEO] Se luu video ket qua tai: {out_video_path}")

    print(f"\nDang phat video: {video_path}")
    if not no_gui:
        print("  -> Phim [Space]: Tam dung / Tiep tuc")
        print("  -> Phim [s]: Chup va luu khung hinh hien tai")
        print("  -> Phim [q]: Thoat")

    paused = False
    last_frame = None
    frame_count = 0
    t_start = time.time()

    while True:
        if not paused or last_frame is None:
            ret, frame = cap.read()
            if not ret:
                if save_video or max_frames is not None:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret: break
            last_frame = frame
            frame_count += 1

        combined, _ = predict_frame(model, last_frame, device, tracker=tracker)

        if save_video:
            if writer is None:
                vh, vw = combined.shape[:2]
                writer = cv2.VideoWriter(out_video_path, fourcc, fps_in, (vw, vh))
            writer.write(combined)
            if frame_count % 30 == 0 or (max_frames and frame_count == max_frames):
                speed = frame_count / max(time.time() - t_start, 0.001)
                print(f"  -> Tien do: Frame {frame_count}/{max_frames or total_frames} | Toc do: {speed:.1f} FPS")

        if max_frames and frame_count >= max_frames:
            break

        if not no_gui:
            cv2.imshow(win_name, combined)
            key = cv2.waitKey(25 if not paused else 50) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 32:
                paused = not paused
            elif key in (ord("s"), ord("S")):
                out_dir = root_dir / "Result_picture" / "yolo_test"
                out_dir.mkdir(parents=True, exist_ok=True)
                stem = Path(video_path).stem
                out_p = out_dir / f"{stem}_frame{frame_count}_lane_cnn.jpg"
                cv2.imencode(".jpg", combined)[1].tofile(str(out_p))
                print(f"  -> Da luu frame {frame_count} tai: {out_p}")

    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n[HOAN TAT] Video da xuat thanh cong tai: {out_video_path}")
    if not no_gui:
        cv2.destroyAllWindows()


# ======================================================================================
# 7. MAIN ENTRY POINT
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="Custom PyTorch CNN Lane Segmentation")
    parser.add_argument("input", nargs="?", default="Picture/xulyanh_label.mp4", help="Duong dan video hoac anh can test")
    parser.add_argument("--train", action="store_true", help="Chay qua trinh huan luyen")
    parser.add_argument("--epochs", type=int, default=10, help="So epoch huan luyen (mac dinh: 10)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (mac dinh: 4)")
    parser.add_argument("--data-dir", type=str, default=None, help="Thu muc dataset (Roboflow yolo format hoac flat)")
    parser.add_argument("--model", type=str, default="lane_seg_best.pth", help="File trong so checkpoint")
    parser.add_argument("--save", action="store_true", help="Xuat video ket qua thanh file mp4")
    parser.add_argument("--frames", type=int, default=None, help="Gioi han so frame xuat video")
    parser.add_argument("--no-gui", action="store_true", help="Chay ngam khong mo cua so man hinh")
    args = parser.parse_args()

    root_dir = Path(__file__).parent.resolve()

    if args.train:
        train_lane_model(epochs=args.epochs, batch_size=args.batch_size, checkpoint_name=args.model, data_dir_arg=args.data_dir)
    else:
        media_path = args.input
        if not os.path.isabs(media_path):
            media_path = str(root_dir / media_path)

        if not os.path.exists(media_path):
            print(f"Loi: File khong ton tai '{media_path}'")
            return

        model_path = args.model
        if not os.path.isabs(model_path):
            model_path = str(root_dir / model_path)

        run_video_demo(model_path, media_path, root_dir, save_video=args.save, max_frames=args.frames, no_gui=args.no_gui)


if __name__ == "__main__":
    main()
