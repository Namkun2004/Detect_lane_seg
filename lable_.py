"""
AUTO-LABELING YOLO SEGMENTATION TỪ VIDEO QUAY THỰC TẾ
================================================================================
Công dụng:
  1. Tự động đọc Video bạn quay (hoặc thư mục chứa video/ảnh).
  2. Trích xuất frame thông minh theo bước nhảy (FRAME_STEP).
  3. Kết hợp mô hình YOLO + Bộ nhận diện màu chuyên dụng:
     -> Bắt trọn vẹn cả VẠCH TRẮNG (vạch đứt/liền) và VẠCH VÀNG (solid yellow line).
  4. Đặt tên thống nhất cho nhãn: "lane" (class_id: 0).
  5. Xuất nhãn đa giác YOLO Segmentation (<cls> x1 y1 x2 y2 ...).
  6. Tạo sẵn thư mục Roboflow_Ready và file nén Roboflow_Upload.zip để đẩy lên Roboflow chỉnh sửa.
================================================================================
"""
import os
import sys
import time
import shutil
import zipfile
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("Vui long cai dat ultralytics: .venv\\Scripts\\python.exe -m pip install ultralytics")
    sys.exit(1)

# ==============================================================================
# CẤU HÌNH ĐẦU VÀO & ĐẦU RA
# ==============================================================================
# 1. Đường dẫn file trọng số YOLO segmentation
MODEL_PATH = r"D:\Tài liệu bt UTC2\xulyanh_detect_lane\best.pt"

# 2. NGUỒN VIDEO BẠN QUAY:
SOURCE_INPUT = r"D:\Tài liệu bt UTC2\xulyanh_detect_lane\Picture\xulyanh_label.mp4"

# 3. Thư mục xuất dữ liệu nhãn
OUTPUT_BASE = r"D:\Tài liệu bt UTC2\xulyanh_detect_lane\Label_auto"
OUTPUT_IMAGES = os.path.join(OUTPUT_BASE, "Output_images")
OUTPUT_LABELS = os.path.join(OUTPUT_BASE, "Output_labels")
OUTPUT_VIS = os.path.join(OUTPUT_BASE, "Visualized")
ROBOFLOW_READY = os.path.join(OUTPUT_BASE, "Roboflow_Ready")
ROBOFLOW_ZIP = os.path.join(OUTPUT_BASE, "Roboflow_Upload.zip")

# 4. Tham số trích xuất & lọc nhãn
CLASS_NAME = "lane"      # Tên nhãn thống nhất: "lane"
CONF_THRESHOLD = 0.25    # Ngưỡng tin cậy YOLO (0.25 để bắt nhạy hơn các vạch mờ)
FRAME_STEP = 25          # Bước nhảy frame: 25 frames (~0.83s lấy 1 ảnh, thu về ~68 ảnh chuẩn)
SAVE_PREVIEW = True      # Có lưu ảnh vẽ viền kiểm tra (Visualized) bằng mắt không
MIN_LANES = 1            # Bỏ qua các frame AI không tìm thấy vạch nào


def save_image_unicode(path, img):
    """Lưu ảnh an toàn trên Windows với đường dẫn có dấu tiếng Việt (Unicode)."""
    try:
        ext = os.path.splitext(path)[1]
        if not ext:
            ext = ".jpg"
        is_success, buffer = cv2.imencode(ext, img)
        if is_success:
            with open(path, "wb") as f:
                f.write(buffer)
            return True
    except Exception as e:
        print(f"Lỗi ghi file {path}: {e}")
    return False


def ensure_directories():
    """Tạo sẵn các thư mục đầu ra nếu chưa có."""
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_LABELS, exist_ok=True)
    os.makedirs(ROBOFLOW_READY, exist_ok=True)
    if SAVE_PREVIEW:
        os.makedirs(OUTPUT_VIS, exist_ok=True)


def extract_yellow_lane_polygon(frame):
    """
    Trích xuất vạch kẻ đường màu vàng (Solid Yellow Line) dọc mép dải phân cách bên trái.
    Trả về đa giác chuẩn hóa (N điểm, x/w, y/h) thuộc nhãn 'lane'.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Lọc màu vàng chuẩn trên mặt đường (Hue 12-36, Sat 48-255, Val 70-255)
    yellow = cv2.inRange(hsv, np.array([12, 48, 70]), np.array([36, 255, 255]))

    # Giới hạn vùng mặt đường bên trái (bỏ bầu trời, đồi núi, logo góc dưới)
    yellow[:int(h * 0.72), :] = 0
    yellow[int(h * 0.93):, :int(w * 0.22)] = 0
    yellow[:, int(w * 0.45):] = 0

    pts_y, pts_x = np.where(yellow > 0)
    if len(pts_y) < 180:
        return None

    try:
        # Khớp đường thẳng cho vạch vàng và loại bỏ nhiễu ngoài đường thẳng
        poly = np.polyfit(pts_y, pts_x, 1)
        fitted_x = np.polyval(poly, pts_y)
        inliers = np.abs(pts_x - fitted_x) < 20
        if np.sum(inliers) < 120:
            return None

        pts_y_in = pts_y[inliers]
        pts_x_in = pts_x[inliers]
        poly = np.polyfit(pts_y_in, pts_x_in, 1)

        # Tạo dải đa giác đều (strip polygon) bám khít vạch kẻ
        y_eval = np.linspace(np.min(pts_y_in), np.max(pts_y_in), 25)
        x_eval = np.polyval(poly, y_eval)
        half_thick = 6.0  # Bề rộng nửa vạch kẻ (pixels)

        pts_l = np.column_stack([x_eval - half_thick, y_eval])
        pts_r = np.column_stack([x_eval + half_thick, y_eval])[::-1]
        polygon = np.vstack([pts_l, pts_r])

        # Chuẩn hóa về [0..1] theo đúng chuẩn YOLO format
        norm_poly = [(float(pt[0] / w), float(pt[1] / h)) for pt in polygon]
        return norm_poly
    except Exception:
        return None


def draw_segmentation_preview(frame, valid_instances):
    """Vẽ lớp phủ đa giác màu xanh lá cây đè lên vạch đường để kiểm tra mắt thường."""
    vis = frame.copy()
    overlay = frame.copy()
    h, w = frame.shape[:2]

    for cls_id, mask_norm in valid_instances:
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in mask_norm], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], (0, 255, 120))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 255), thickness=2)

    vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)
    return vis


def label_single_frame(model, frame, frame_name):
    """
    Chạy dự đoán trên 1 khung hình, kết hợp YOLO và bộ lọc vạch vàng:
    Tất cả được gán nhãn: 'lane' (class_id: 0).
    """
    h, w = frame.shape[:2]
    results = model(frame, imgsz=640, conf=CONF_THRESHOLD, verbose=False)[0]

    valid_instances = []

    # 1. Trích xuất các vạch từ mô hình YOLO (vạch trắng, vạch đứt, vạch liền)
    if results.masks is not None and len(results.masks) > 0:
        for mask, cls, conf in zip(results.masks.xyn, results.boxes.cls, results.boxes.conf):
            if float(conf) < CONF_THRESHOLD:
                continue
            if len(mask) < 3:
                continue
            # Gán toàn bộ về nhãn 0 ("lane")
            valid_instances.append((0, mask))

    # 2. Bắt thêm vạch vàng mép trái đường cao tốc (chống bỏ sót vạch vàng)
    yellow_poly = extract_yellow_lane_polygon(frame)
    if yellow_poly is not None:
        valid_instances.append((0, yellow_poly))

    # Nếu không có vạch nào thì bỏ qua
    if len(valid_instances) < MIN_LANES:
        return 0

    # 1. Lưu ảnh gốc vào Output_images
    img_save_path = os.path.join(OUTPUT_IMAGES, f"{frame_name}.jpg")
    save_image_unicode(img_save_path, frame)

    # 2. Ghi nhãn đa giác vào Output_labels (chuẩn YOLO-seg)
    txt_save_path = os.path.join(OUTPUT_LABELS, f"{frame_name}.txt")
    with open(txt_save_path, "w", encoding="utf-8") as f:
        for cls_id, mask in valid_instances:
            poly_str = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in mask])
            f.write(f"{cls_id} {poly_str}\n")

    # 3. Đồng bộ vào thư mục Roboflow_Ready (cặp ảnh + nhãn cạnh nhau)
    shutil.copy2(img_save_path, os.path.join(ROBOFLOW_READY, f"{frame_name}.jpg"))
    shutil.copy2(txt_save_path, os.path.join(ROBOFLOW_READY, f"{frame_name}.txt"))

    # 4. Lưu ảnh trực quan hóa để đối soát chất lượng
    if SAVE_PREVIEW:
        vis_img = draw_segmentation_preview(frame, valid_instances)
        vis_save_path = os.path.join(OUTPUT_VIS, f"{frame_name}_preview.jpg")
        save_image_unicode(vis_save_path, vis_img)

    return len(valid_instances)


def process_video_file(model, video_path):
    """Trích xuất frame từ video theo bước nhảy FRAME_STEP và tự động gán nhãn."""
    abs_path = os.path.abspath(video_path)
    if not os.path.isfile(abs_path):
        print(f"[Lỗi] Không tìm thấy file video: {abs_path}")
        return 0, 0

    cap = cv2.VideoCapture(abs_path)
    if not cap.isOpened():
        print(f"[Lỗi] Không thể mở video: {abs_path}")
        return 0, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_stem = os.path.splitext(os.path.basename(abs_path))[0]

    print("\n" + "=" * 70)
    print(f"BẮT ĐẦU DÁN NHÃN TỰ ĐỘNG TỪ VIDEO: {os.path.basename(abs_path)}")
    print(f"Nhãn đối tượng     : '{CLASS_NAME}' (Bao gồm CẢ VẠCH TRẮNG & VẠCH VÀNG)")
    print(f"Độ phân giải video : {w}x{h} | Tổng số frames: {total_frames:,} | FPS: {video_fps:.1f}")
    print(f"Bước nhảy lấy mẫu  : {FRAME_STEP} frames (khoảng {FRAME_STEP/video_fps:.2f}s / 1 ảnh)")
    print("=" * 70)

    frame_idx = 0
    saved_count = 0
    total_labels = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STEP == 0:
            frame_name = f"{video_stem}_f{frame_idx:06d}"
            num_lanes = label_single_frame(model, frame, frame_name)

            if num_lanes > 0:
                saved_count += 1
                total_labels += num_lanes

            pct = (frame_idx / max(total_frames, 1)) * 100
            print(f" -> [{frame_idx:5d}/{total_frames:5d}] ({pct:5.1f}%) | "
                  f"Đã lưu: {saved_count:4d} ảnh | Vạch nhận diện: {num_lanes}", end="\r")

        frame_idx += 1

    cap.release()
    elapsed = time.time() - t0
    print(f"\nHoàn thành video '{os.path.basename(abs_path)}' trong {elapsed:.1f}s!")
    print(f"   + Tổng số ảnh đã lưu  : {saved_count:,} ảnh")
    print(f"   + Tổng số đa giác vạch: {total_labels:,} vạch kẻ (Đã gồm vạch vàng)")
    return saved_count, total_labels


def create_data_yaml_and_zip():
    """Tự động tạo file data.yaml và nén thành Roboflow_Upload.zip sẵn sàng kéo thả."""
    # 1. Tạo data.yaml với nhãn 'lane'
    yaml_path = os.path.join(OUTPUT_BASE, "data.yaml")
    content = f"""# Dataset YOLO Segmentation tu dong tao boi lable_tu_dong.py
path: {os.path.abspath(OUTPUT_BASE).replace('\\', '/')}
train: Output_images
val: Output_images

names:
  0: {CLASS_NAME}
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)

    # 2. Đóng gói file ZIP sẵn sàng cho Roboflow
    if os.path.exists(ROBOFLOW_ZIP):
        try:
            os.remove(ROBOFLOW_ZIP)
        except Exception:
            pass

    with zipfile.ZipFile(ROBOFLOW_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(yaml_path, "data.yaml")
        for f in os.listdir(ROBOFLOW_READY):
            z.write(os.path.join(ROBOFLOW_READY, f), f)

    print(f"[OK] Đã tạo file data.yaml (nhãn: '{CLASS_NAME}')")
    print(f"[OK] Đã tạo file nén kéo thả Roboflow: {ROBOFLOW_ZIP} ({os.path.getsize(ROBOFLOW_ZIP)/(1024*1024):.1f} MB)")


def main():
    ensure_directories()

    if not os.path.isfile(MODEL_PATH):
        print(f"[Lỗi] Không tìm thấy file trọng số model tại: {MODEL_PATH}")
        return

    print("Đang nạp mô hình YOLO Segmentation...")
    model = YOLO(MODEL_PATH)

    source = sys.argv[1] if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else SOURCE_INPUT
    print(f"Nguồn dữ liệu đầu vào: {source}")

    total_saved = 0
    total_lanes = 0

    if os.path.isfile(source):
        s, l = process_video_file(model, source)
        total_saved += s
        total_lanes += l
    elif os.path.isdir(source):
        video_exts = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
        video_files = [os.path.join(source, f) for f in os.listdir(source) if f.lower().endswith(video_exts)]
        for vf in video_files:
            s, l = process_video_file(model, vf)
            total_saved += s
            total_lanes += l

    if total_saved > 0:
        create_data_yaml_and_zip()
        print("\n" + "=" * 70)
        print("TỔNG KẾT QUÁ TRÌNH GÁN NHÃN TỰ ĐỘNG (AUTO-LABELING)")
        print("=" * 70)
        print(f"Tên Label chính thức : '{CLASS_NAME}'")
        print(f"Thư mục sẵn sàng đẩy : {ROBOFLOW_READY}")
        print(f"File nén kéo thả     : {ROBOFLOW_ZIP}")
        print(f"Thư mục ảnh đối soát : {OUTPUT_VIS}")
        print(f"Tổng số ảnh đạt chuẩn: {total_saved:,} ảnh")
        print(f"Tổng số vạch đa giác : {total_lanes:,} vạch (Đầy đủ cả trắng & vàng)")
        print("=" * 70)


if __name__ == "__main__":
    main()
