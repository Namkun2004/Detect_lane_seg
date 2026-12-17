"""
SCRIPT GỘP DATASET & HUẤN LUYỆN (TRAINING) YOLOv8-SEGMENTATION
================================================================================
Mục đích:
1. Tự động nhận diện bộ dataset Lane Segmentation tải từ Roboflow Universe / Kaggle.
2. Gộp chung với 69 ảnh thực tế đã gán nhãn từ video của bạn (Label_auto/Roboflow_Ready).
3. Chuẩn hóa tất cả nhãn về 1 lớp duy nhất: 'lane' (class_id: 0).
4. Phân chia Train / Val (tỷ lệ 80% / 20%).
5. Tạo data.yaml chuẩn và cung cấp lệnh huấn luyện (Train) tối ưu.
================================================================================
"""
import os
import sys
import glob
import shutil
import random
from pathlib import Path

# Đường dẫn thư mục gốc dự án
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Thư mục dataset bạn tải về từ Roboflow Universe (giải nén vào đây)
DOWNLOADED_DIR = os.path.join(BASE_DIR, "dataset_downloaded")

# 2. Thư mục dữ liệu thực tế từ video (Label/Roboflow_Ready)
LOCAL_READY_DIR = os.path.join(BASE_DIR, "Label", "Roboflow_Ready")
if not os.path.isdir(LOCAL_READY_DIR):
    LOCAL_READY_DIR = os.path.join(BASE_DIR, "Label_auto", "Roboflow_Ready")

# 3. Thư mục đích sau khi gộp xong để train
COMBINED_DIR = os.path.join(BASE_DIR, "dataset_combined")


def parse_label_file(txt_path):
    """
    Đọc file nhãn YOLO-seg, chuyển toàn bộ class_id về 0 ('lane')
    và loại bỏ các dòng bị lỗi hoặc rỗng.
    """
    valid_lines = []
    if not os.path.exists(txt_path):
        return valid_lines
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 7:  # class_id + ít nhất 3 điểm polygon (x, y) = 7 phần tử
                    # Chuẩn hóa về class 0
                    normalized_line = f"0 " + " ".join(parts[1:])
                    valid_lines.append(normalized_line)
    except Exception as e:
        print(f"Lỗi đọc nhãn {txt_path}: {e}")
    return valid_lines


def collect_pairs_from_directory(root_folder):
    """Tìm tất cả các cặp (ảnh, nhãn) trong một thư mục bất kỳ."""
    pairs = []
    if not os.path.isdir(root_folder):
        return pairs

    # Tìm tất cả file ảnh
    img_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    all_imgs = []
    for ext in img_exts:
        all_imgs.extend(glob.glob(os.path.join(root_folder, "**", ext), recursive=True))

    for img_p in all_imgs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        # Tìm file txt cùng tên (hoặc trong thư mục labels lân cận)
        dir_name = os.path.dirname(img_p)
        candidate_txts = [
            os.path.join(dir_name, f"{base_name}.txt"),
            os.path.join(dir_name.replace("images", "labels"), f"{base_name}.txt"),
            os.path.join(root_folder, f"{base_name}.txt")
        ]
        
        found_txt = None
        for cand in candidate_txts:
            if os.path.isfile(cand):
                found_txt = cand
                break

        if found_txt:
            pairs.append((img_p, found_txt))
    return pairs


def merge_datasets():
    print("=" * 70)
    print("BẮT ĐẦU GỘP BỘ DỮ LIỆU ĐỂ HUẤN LUYỆN YOLOv8-SEGMENTATION")
    print("=" * 70)

    # 1. Thu thập dữ liệu từ video của bạn
    local_pairs = collect_pairs_from_directory(LOCAL_READY_DIR)
    print(f"[1/4] Dữ liệu thực tế từ video của bạn : {len(local_pairs)} cặp (ảnh + nhãn)")

    # 2. Thu thập dữ liệu tải về từ Roboflow Universe
    downloaded_pairs = collect_pairs_from_directory(DOWNLOADED_DIR)
    print(f"[2/4] Dữ liệu tải từ Roboflow/Kaggle     : {len(downloaded_pairs)} cặp (ảnh + nhãn)")

    all_pairs = local_pairs + downloaded_pairs
    if not all_pairs:
        print("\n[LỖI] Chưa có dữ liệu nào! Hãy chắc chắn bạn đã:")
        print(f"  - Có 69 ảnh trong: {LOCAL_READY_DIR}")
        print(f"  - HOẶC giải nén dataset từ Roboflow Universe vào: {DOWNLOADED_DIR}")
        return None

    # Trộn ngẫu nhiên dữ liệu
    random.seed(42)
    random.shuffle(all_pairs)

    # Chia train 80%, val 20%
    split_idx = max(1, int(len(all_pairs) * 0.8))
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]
    print(f"[3/4] Phân chia: {len(train_pairs)} ảnh TRAIN (80%) | {len(val_pairs)} ảnh VAL (20%)")

    # Tạo thư mục đích
    for split in ["train", "val"]:
        os.makedirs(os.path.join(COMBINED_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(COMBINED_DIR, split, "labels"), exist_ok=True)

    # Copy và chuẩn hóa
    def copy_split(pairs, split_name):
        dest_img_dir = os.path.join(COMBINED_DIR, split_name, "images")
        dest_lbl_dir = os.path.join(COMBINED_DIR, split_name, "labels")
        count = 0
        for i, (img_src, lbl_src) in enumerate(pairs):
            ext = os.path.splitext(img_src)[1]
            unique_name = f"lane_{split_name}_{i:05d}"
            
            # Ghi nhãn đã chuẩn hóa class 0
            lines = parse_label_file(lbl_src)
            if not lines:
                continue
            with open(os.path.join(dest_lbl_dir, f"{unique_name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

            # Copy ảnh
            shutil.copy2(img_src, os.path.join(dest_img_dir, f"{unique_name}{ext}"))
            count += 1
        return count

    actual_train = copy_split(train_pairs, "train")
    actual_val = copy_split(val_pairs, "val")

    # 4. Ghi file data.yaml
    train_abs = Path(os.path.join(COMBINED_DIR, "train", "images")).as_posix()
    val_abs = Path(os.path.join(COMBINED_DIR, "val", "images")).as_posix()

    yaml_text = (
        f"train: {train_abs}\n"
        f"val: {val_abs}\n\n"
        f"nc: 1\n"
        f"names: ['lane']\n"
    )

    yaml_path = os.path.join(COMBINED_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    print(f"[4/4] Đã hoàn tất gộp dữ liệu!")
    print(f"  - Tổng số ảnh hợp lệ : {actual_train + actual_val} ảnh")
    print(f"  - File cấu hình YAML  : {yaml_path}")
    print("=" * 70)
    return yaml_path


def run_training(yaml_path, epochs=50, batch=8, imgsz=640):
    """Khởi động huấn luyện mô hình YOLOv8-seg."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[Lỗi] Thư viện ultralytics chưa được cài đặt!")
        return

    print("\n" + "=" * 70)
    print("BẮT ĐẦU TIẾN TRÌNH HUẤN LUYỆN (TRAINING)...")
    print(f"  - Dữ liệu: {yaml_path}")
    print(f"  - Số Epochs: {epochs}")
    print(f"  - Batch size: {batch}")
    print(f"  - Image size: {imgsz}")
    print("=" * 70 + "\n")

    # Khởi tạo model: Ưu tiên fine-tune tiếp từ best.pt sẵn có, nếu không thì dùng yolov8n-seg.pt
    init_weights = os.path.join(BASE_DIR, "best.pt")
    if not os.path.isfile(init_weights):
        init_weights = "yolov8n-seg.pt"

    print(f"[INFO] Khởi tạo từ trọng số: {init_weights}")
    model = YOLO(init_weights)

    # Chạy train
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project="runs/segment",
        name="lane_combined_model",
        save=True,
        workers=2,
    )
    print("\n[THÀNH CÔNG] Huấn luyện hoàn tất! Trọng số mới được lưu tại: runs/segment/lane_combined_model/weights/best.pt")


if __name__ == "__main__":
    yaml_file = merge_datasets()
    if yaml_file:
        if len(sys.argv) > 1 and sys.argv[1] == "--train":
            run_training(yaml_file)
        else:
            print("\nGỢI Ý LỆNH HUẤN LUYỆN:")
            print("1. Chạy huấn luyện tự động bằng Python script:")
            print("   python prepare_and_train.py --train")
            print("\n2. Hoặc chạy bằng lệnh YOLO CLI trực tiếp:")
            print(f'   yolo segment train data="{yaml_file}" model=best.pt epochs=50 imgsz=640 batch=8')
