"""
TỰ ĐỘNG GÁN NHÃN LÀN ĐƯỜNG BẰNG MÔ HÌNH PRE-TRAINED YOLOP (BDD100K)
================================================================================
Quy trình Pseudo-Labeling chuẩn công nghiệp:
1. Nạp mô hình YOLOP (huấn luyện trên 100.000 frame BDD100K).
2. Trích xuất frame từ video xulyanh_label.mp4 (bước nhảy FRAME_STEP).
3. Đưa qua mạng YOLOP để lấy nhánh phân đoạn vạch kẻ (ll_seg_out).
4. Khôi phục kích thước gốc và chuyển đổi Binary Mask -> Đa giác Polygon (YOLO-seg).
5. Lưu dữ liệu chuẩn YOLO và đóng gói zip sẵn sàng đẩy lên Roboflow để sửa tay.
================================================================================
"""
import os
import sys
import glob
import time
import shutil
import zipfile
import cv2
import numpy as np
import torch


# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ MẶC ĐỊNH
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(BASE_DIR, "Picture", "xulyanh2.mp4")

OUTPUT_BASE = os.path.join(BASE_DIR, "Label")
OUTPUT_IMAGES = os.path.join(OUTPUT_BASE, "Output_images")
OUTPUT_LABELS = os.path.join(OUTPUT_BASE, "Output_labels")
OUTPUT_VIS = os.path.join(OUTPUT_BASE, "Visualized")
ROBOFLOW_READY = os.path.join(OUTPUT_BASE, "Roboflow_Ready")

MIN_CONTOUR_AREA = 100   # Bỏ qua các đốm nhiễu nhỏ hơn 100 pixels
APPROX_EPSILON = 0.0025  # Độ mượt khi xấp xỉ đường viền đa giác


def ensure_directories():
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_LABELS, exist_ok=True)
    os.makedirs(OUTPUT_VIS, exist_ok=True)
    os.makedirs(ROBOFLOW_READY, exist_ok=True)


def save_image_unicode(path, img):
    """Lưu ảnh hỗ trợ đường dẫn tiếng Việt có dấu trên Windows."""
    try:
        ext = os.path.splitext(path)[1] or ".jpg"
        is_success, buffer = cv2.imencode(ext, img)
        if is_success:
            with open(path, "wb") as f:
                f.write(buffer)
            return True
    except Exception as e:
        print(f"Lỗi ghi ảnh {path}: {e}")
    return False


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize và đệm viền giữ nguyên tỉ lệ ảnh cho YOLOP."""
    shape = img.shape[:2]  # [h, w]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img.copy()

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img_padded, (top, bottom, left, right), new_unpad


def load_yolop_model(device):
    """
    Nạp mô hình YOLOP đã huấn luyện sẵn từ BDD100K:
    Ưu tiên tải qua torch.hub, hoặc dùng file weights/End-to-end.pth nếu có sẵn cục bộ.
    """
    print("[1/5] Đang nạp mô hình Pre-trained YOLOP (BDD100K)...")
    local_weights = os.path.join(BASE_DIR, "End-to-end.pth")
    if os.path.isfile(local_weights):
        print(f"  - Tìm thấy file trọng số cục bộ: {local_weights}")
    
    try:
        # Tải tự động qua PyTorch Hub
        model = torch.hub.load('hustvl/YOLOP', 'yolop', pretrained=True, trust_repo=True)
        model = model.to(device)
        model.eval()
        print(f"[OK] Đã nạp thành công YOLOP lên thiết bị: {device.upper()}")
        return model
    except Exception as e:
        print(f"\n[CẢNH BÁO] Không thể tải tự động qua PyTorch Hub: {e}")
        print("\nHƯỚNG DẪN KHẮC PHỤC:")
        print("1. Hãy chắc chắn máy tính của bạn đang kết nối Internet.")
        print("2. HOẶC tải file trọng số 'End-to-end.pth' từ liên kết sau:")
        print("   https://huggingface.co/suthakar123/YOLOP/resolve/main/weights/End-to-end.pth")
        print(f"   và đặt vào thư mục: {BASE_DIR}")
        return None


def mask_to_yolo_polygons(binary_mask, orig_w, orig_h):
    """
    Chuyển đổi Mask nhị phân (0 hoặc 1) của YOLOP thành danh sách Đa giác Polygon
    chuẩn YOLO Segmentation (class_id: 0, tọa độ chuẩn hóa 0..1).
    """
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            continue

        # Làm mượt đường viền
        epsilon = APPROX_EPSILON * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue

        # Chuẩn hóa về [0..1]
        pts_norm = []
        for pt in approx:
            x, y = pt[0]
            pts_norm.append((float(x) / orig_w, float(y) / orig_h))
        polygons.append(pts_norm)

    return polygons


def draw_preview(img, polygons):
    """Vẽ viền lớp phủ màu trực quan để đối soát bằng mắt."""
    overlay = img.copy()
    vis = img.copy()
    h, w = img.shape[:2]

    for poly in polygons:
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in poly], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], (0, 255, 120))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

    vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)
    return vis


def process_video(video_source=None, num_frames=500):
    ensure_directories()
    
    if video_source is None:
        video_source = DEFAULT_VIDEO

    video_source = os.path.abspath(video_source)
    if not os.path.isfile(video_source):
        print(f"[Lỗi] Không tìm thấy video tại: {video_source}")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_yolop_model(device)
    if model is None:
        return

    cap = cv2.VideoCapture(video_source)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Bỏ qua đoạn đen mờ chuyển cảnh ở đầu và cuối video nếu có
    start_f = 70 if total_frames > 200 else 0
    end_f = (total_frames - 50) if total_frames > 200 else (total_frames - 1)
    num_frames = min(num_frames, end_f - start_f)
    target_indices = set(np.linspace(start_f, end_f, num_frames, dtype=int))

    video_tag = os.path.splitext(os.path.basename(video_source))[0]
    zip_tag_name = f"Roboflow_Upload_{video_tag}_{len(target_indices)}.zip"
    zip_dest = os.path.join(OUTPUT_BASE, zip_tag_name)

    print(f"\n[2/5] Đang mở video: {os.path.basename(video_source)}")
    print(f"  - Tổng số frame trong video: {total_frames} | FPS: {fps:.1f}")
    print(f"  - Số frame mục tiêu lấy mẫu  : {len(target_indices)} ảnh (chia đều từ đầu tới cuối video)")
    print(f"  - File nén xuất Roboflow     : {zip_tag_name}")

    frame_idx = 0
    saved_count = 0
    total_polygons = 0
    start_time = time.time()
    newly_created_files = []

    # Chuẩn hóa ImageNet cho YOLOP
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    print("\n[3/5] Đang chạy phát hiện vạch đường & sinh nhãn tự động...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in target_indices:
            orig_h, orig_w = frame.shape[:2]
            frame_name = f"yolop_{video_tag}_f{frame_idx:06d}"

            # 1. Tiền xử lý (Letterbox + Normalize)
            img_padded, (top, bottom, left, right), new_unpad = letterbox(frame, (640, 640))
            img_in = img_padded[:, :, ::-1].astype(np.float32) / 255.0  # BGR sang RGB
            img_in = (img_in - mean) / std
            tensor_in = torch.from_numpy(img_in.transpose(2, 0, 1)).unsqueeze(0).to(device)

            # 2. Inference qua YOLOP
            with torch.no_grad():
                _, _, ll_seg_out = model(tensor_in)
                _, ll_seg_mask = torch.max(ll_seg_out, dim=1)
                ll_mask = ll_seg_mask.int().squeeze().cpu().numpy().astype(np.uint8)

            # 3. Loại bỏ vùng đệm Letterbox và đưa về kích thước gốc
            h_pad, w_pad = new_unpad[1], new_unpad[0]
            mask_unpad = ll_mask[top:top + h_pad, left:left + w_pad]
            mask_orig = cv2.resize(mask_unpad, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            # 4. Chuyển đổi Mask sang Polygon
            polygons = mask_to_yolo_polygons(mask_orig, orig_w, orig_h)

            if len(polygons) > 0:
                # Lưu ảnh gốc
                img_path = os.path.join(OUTPUT_IMAGES, f"{frame_name}.jpg")
                save_image_unicode(img_path, frame)

                # Lưu nhãn YOLO (.txt)
                txt_path = os.path.join(OUTPUT_LABELS, f"{frame_name}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    for poly in polygons:
                        poly_str = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in poly])
                        f.write(f"0 {poly_str}\n")

                # Đồng bộ Roboflow_Ready
                r_img = os.path.join(ROBOFLOW_READY, f"{frame_name}.jpg")
                r_txt = os.path.join(ROBOFLOW_READY, f"{frame_name}.txt")
                shutil.copy2(img_path, r_img)
                shutil.copy2(txt_path, r_txt)

                newly_created_files.append((r_img, f"{frame_name}.jpg"))
                newly_created_files.append((r_txt, f"{frame_name}.txt"))

                # Lưu ảnh kiểm tra trực quan
                vis_img = draw_preview(frame, polygons)
                save_image_unicode(os.path.join(OUTPUT_VIS, f"{frame_name}_preview.jpg"), vis_img)

                saved_count += 1
                total_polygons += len(polygons)

            pct = (saved_count / len(target_indices)) * 100
            print(f"  -> Tiến độ: {saved_count}/{len(target_indices)} ảnh ({pct:.1f}%) | Frame {frame_idx:05d}/{total_frames}: Bắt được {len(polygons)} vạch kẻ", end="\r")

        frame_idx += 1

    cap.release()
    elapsed = time.time() - start_time

    # 5. Ghi data.yaml nếu chưa có
    yaml_path = os.path.join(OUTPUT_BASE, "data.yaml")
    yaml_text = (
        f"path: {OUTPUT_BASE.replace(os.sep, '/')}\n"
        f"train: Roboflow_Ready\n"
        f"val: Roboflow_Ready\n\n"
        f"nc: 1\n"
        f"names: ['lane']\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    # 6. Đóng gói file ZIP riêng cho batch này
    print(f"\n\n[4/5] Đang đóng gói {len(newly_created_files)} file của {video_tag} vào file ZIP Roboflow...")
    if os.path.exists(zip_dest):
        os.remove(zip_dest)
    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(yaml_path, "data.yaml")
        for full_path, arc_name in newly_created_files:
            z.write(full_path, arc_name)

    # Đồng thời cập nhật Roboflow_Upload.zip tổng thể
    main_zip = os.path.join(OUTPUT_BASE, "Roboflow_Upload.zip")
    if os.path.exists(main_zip):
        os.remove(main_zip)
    with zipfile.ZipFile(main_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(yaml_path, "data.yaml")
        for f in os.listdir(ROBOFLOW_READY):
            z.write(os.path.join(ROBOFLOW_READY, f), f)

    # 7. Tổng kết
    print("\n" + "=" * 70)
    print(f"HOÀN TẤT QUÁ TRÌNH TỰ ĐỘNG GÁN NHÃN CHO {video_tag.upper()}!")
    print("=" * 70)
    print(f"Tổng thời gian xử lý   : {elapsed:.2f} giây ({elapsed/60:.2f} phút)")
    print(f"Số ảnh đã gán nhãn     : {saved_count} / {len(target_indices)} ảnh")
    print(f"Tổng số đa giác vạch   : {total_polygons} đa giác")
    print(f"Thư mục ảnh xem trước  : {OUTPUT_VIS}")
    print(f"Thư mục Roboflow Ready : {ROBOFLOW_READY}")
    print(f"File ZIP riêng batch   : {zip_dest} ({os.path.getsize(zip_dest)/(1024*1024):.1f} MB)")
    print(f"File ZIP tổng thể      : {main_zip} ({os.path.getsize(main_zip)/(1024*1024):.1f} MB)")
    print("=" * 70)


if __name__ == "__main__":
    v_src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VIDEO
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    process_video(v_src, n_frames)
