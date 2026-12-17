"""
Lane detection co ban: xam -> Gaussian -> Canny -> ROI -> HoughLinesP -> gom lan trai/phai.
Phat hien lan duong (Lane Detection) co ban ket hop To vung lane mau xanh o giua.
Quy trinh: Xam -> Gauss -> Canny -> ROI -> HoughLinesP -> Gom lan trai/phai -> To lane xanh o giua.

Chay:
    python lane_detect.py duong.jpg
    python lane_detect.py video.mp4
Nhan 'q' de thoat.
Cach dung:
    python Detect_lane.py Picture/d1.jpg
    python Detect_lane.py Picture/drive_road.mp4
    python Detect_lane.py Picture/drive_road2.mp4
    python Detect_lane.py  (Tu dong tim video/anh trong thu muc Picture/)

Phim tat khi xem video:
    - [Space] : Tam dung / Tiep tuc
    - [q]     : Thoat chuong trinh
"""
import os
import sys
import time
import cv2
import numpy as np


def region_of_interest(edges):
    """Giữ lại cạnh trong vùng hình thang phía trước xe, loại bỏ vùng ngoài ROI.
class LaneSmoother:
    """
    Bo loc lam muot duong lan theo chuoi thoi gian (Temporal Smoothing / EMA).
    Giu cho vung lane mau xanh o giua khong bi giat lag hoac chop tat khi vach ke bi dut khuc.
    """
    def __init__(self, max_hold=12, alpha=0.30):
        self.prev_left = None
        self.prev_right = None
        self.left_lost = 0
        self.right_lost = 0
        self.max_hold = max_hold  # So frame toi da giu nguyen vet lan khi mat dau
        self.alpha = alpha        # Ty le cap nhat vi tri moi (0.3 moi + 0.7 cu)

    Args:
        edges: Ảnh cạnh nhị phân, thường là kết quả từ Canny.
    def smooth(self, left, right):
        # Xu ly lan trai
        if left is not None:
            arr_l = np.array(left, dtype=np.float32)
            if self.prev_left is None:
                self.prev_left = arr_l
            else:
                self.prev_left = (1.0 - self.alpha) * self.prev_left + self.alpha * arr_l
            self.left_lost = 0
        else:
            self.left_lost += 1
            if self.left_lost > self.max_hold:
                self.prev_left = None

    Returns:
        Ảnh cạnh chỉ còn các pixel bên trong vùng quan tâm.
    """
        # Xu ly lan phai
        if right is not None:
            arr_r = np.array(right, dtype=np.float32)
            if self.prev_right is None:
                self.prev_right = arr_r
            else:
                self.prev_right = (1.0 - self.alpha) * self.prev_right + self.alpha * arr_r
            self.right_lost = 0
        else:
            self.right_lost += 1
            if self.right_lost > self.max_hold:
                self.prev_right = None

        smooth_left = tuple(self.prev_left.astype(np.int32)) if self.prev_left is not None else None
        smooth_right = tuple(self.prev_right.astype(np.int32)) if self.prev_right is not None else None
        return smooth_left, smooth_right


def region_of_interest(edges):
    """Giu lai canh trong vung hinh thang phia truoc xe, loai bo vung ngoai ROI."""
    h, w = edges.shape
    polygon = np.array([[
        (int(0.10 * w), h),
        (int(0.45 * w), int(0.60 * h)),
        (int(0.55 * w), int(0.60 * h)),
        (int(0.90 * w), h),
        (int(0.08 * w), h),
        (int(0.44 * w), int(0.60 * h)),
        (int(0.56 * w), int(0.60 * h)),
        (int(0.94 * w), h),
    ]], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def make_line(y1, y2, slope, intercept):
    """Tạo đoạn thẳng từ hệ số đường thẳng y = slope * x + intercept.

    Tính tọa độ x tại hai vị trí y để đoạn thẳng kéo dài từ gần đáy ảnh
    đến phía trên vùng quan tâm.
    """
    """Tao doan thang tu he so duong thang y = slope * x + intercept."""
    if slope == 0 or np.isnan(slope):
        return None
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return (x1, y1, x2, y2)


def average_lanes(lines, h):
    """Gom các đoạn Hough thành một làn trái và một làn phải đại diện.

    Bỏ các đoạn thẳng đứng hoặc gần ngang, phân loại theo dấu độ dốc,
    rồi lấy trung bình hệ số của mỗi nhóm để dựng lại làn.

    Args:
        lines: Các đoạn thẳng do ``cv2.HoughLinesP`` trả về.
        h: Chiều cao khung hình, dùng để xác định hai đầu đoạn làn.

    Returns:
        Cặp ``(left_line, right_line)``; mỗi làn là ``(x1, y1, x2, y2)``
        hoặc ``None`` nếu không tìm thấy đoạn phù hợp.
    """
    Gom cac doan Hough thanh mot lan trai va mot lan phai dai dien.
    Su dung trung binh co trong so theo do dai doan thang de chong nhieu.
    """
    left, right = [], []
    if lines is None:
        return None, None

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:
            continue
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if abs(slope) < 0.3:          # bo cac doan gan nam ngang (thuong la nhieu)
        # Bo cac doan gan nam ngang (<0.3) hoac qua dung (>3.0)
        if abs(slope) < 0.3 or abs(slope) > 3.0:
            continue
        # truc y huong xuong: lan trai co slope am, lan phai co slope duong
        (left if slope < 0 else right).append((slope, intercept))
        length = float(np.hypot(x2 - x1, y2 - y1))
        # Truc y huong xuong: lan trai slope am, lan phai slope duong
        (left if slope < 0 else right).append((slope, intercept, length))

    y1, y2 = h, int(0.60 * h)
    left_line = make_line(y1, y2, *np.mean(left, axis=0)) if left else None
    right_line = make_line(y1, y2, *np.mean(right, axis=0)) if right else None

    def calc_weighted_line(items):
        if not items:
            return None
        arr = np.array(items, dtype=np.float64)
        weights = arr[:, 2]
        if np.sum(weights) > 0:
            avg_s = float(np.average(arr[:, 0], weights=weights))
            avg_i = float(np.average(arr[:, 1], weights=weights))
        else:
            avg_s = float(np.mean(arr[:, 0]))
            avg_i = float(np.mean(arr[:, 1]))
        return make_line(y1, y2, avg_s, avg_i)

    left_line = calc_weighted_line(left)
    right_line = calc_weighted_line(right)
    return left_line, right_line


def process(frame):
    """Phát hiện làn đường trên một khung hình.
def draw_lane_corridor(frame, left, right):
    """
    To vung lane mau xanh la cay o giua (lane corridor) va 2 duong vien bien.
    """
    overlay_poly = np.zeros_like(frame)
    overlay_lines = np.zeros_like(frame)

    Chuyển ảnh sang xám, làm mờ để giảm nhiễu, tìm cạnh bằng Canny,
    giới hạn vùng xử lý, tìm các đoạn thẳng bằng Hough và vẽ hai làn
    trung bình lên ảnh gốc.
    # 1. To vung mat duong mau xanh la cay o giua (Lane Corridor)
    if left is not None and right is not None:
        pts = np.array([[
            (left[0], left[1]),    # Day trai (x1_l, y1)
            (left[2], left[3]),    # Dinh trai (x2_l, y2)
            (right[2], right[3]),  # Dinh phai (x2_r, y2)
            (right[0], right[1]),  # Day phai (x1_r, y1)
        ]], dtype=np.int32)
        cv2.fillPoly(overlay_poly, pts, (0, 255, 0))

    Args:
        frame: Khung hình màu theo định dạng BGR của OpenCV.
    # 2. Ve 2 vach vien lan duong (dam va ro net)
    for lane in (left, right):
        if lane is not None:
            cv2.line(overlay_lines, lane[:2], lane[2:], (0, 255, 0), 10)

    Returns:
        Bộ ba gồm ảnh đã phủ đường làn, ảnh cạnh Canny và ảnh cạnh sau
        khi áp dụng vùng quan tâm.
    # 3. Tron lop phu: 35% do trong suot vung xanh giua + 85% do net vach vien
    blended = cv2.addWeighted(frame, 1.0, overlay_poly, 0.35, 0)
    result = cv2.addWeighted(blended, 1.0, overlay_lines, 0.85, 0)
    return result


def process(frame, smoother=None):
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)           # Bai 2
    blur = cv2.GaussianBlur(gray, (5, 5), 0)                 # Bai 4
    edges = cv2.Canny(blur, 50, 150)                         # Bai 5
    Phat hien lan duong tren mot khung hinh:
    Chuyen anh xam -> Gauss -> Canny -> ROI -> Hough -> Gom lan -> To lane xanh o giua.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    roi = region_of_interest(edges)
    lines = cv2.HoughLinesP(roi, rho=1, theta=np.pi / 180,   # Bai 5
                            threshold=30, minLineLength=40, maxLineGap=100)
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=40,
        maxLineGap=100,
    )

    left, right = average_lanes(lines, frame.shape[0])
    overlay = np.zeros_like(frame)
    for lane in (left, right):
        if lane is not None:
            cv2.line(overlay, lane[:2], lane[2:], (0, 255, 0), 8)
    return cv2.addWeighted(frame, 0.8, overlay, 1.0, 0), edges, roi

    # Ap dung bo loc lam muot neu la video
    if smoother is not None:
        left, right = smoother.smooth(left, right)

    # Ve vung lane mau xanh la cay o giua
    result = draw_lane_corridor(frame, left, right)

    return result, edges, roi


def main():
    """Điều phối chạy nhận diện cho ảnh hoặc video truyền từ dòng lệnh.
    """Dieu phoi chay nhan dien cho anh hoac video truyen tu dong lenh."""
    # Tu dong xac dinh file dau vao neu khong truyen
    if len(sys.argv) < 2:
        default_candidates = [
            "Picture/drive_road.mp4",
            "Picture/drive_road2.mp4",
            "Picture/drive_road3.mp4",
            "Picture/d1.jpg",
            "Picture/lane.png",
        ]
        path = next((p for p in default_candidates if os.path.isfile(p)), None)
        if not path:
            print("Cach dung: python Detect_lane.py <duong_dan_anh_hoac_video>")
            return
        print(f"Tu dong chon file mac dinh: {path}")
    else:
        path = sys.argv[1]

    Với ảnh, hiển thị ảnh cạnh, vùng quan tâm và kết quả. Với video,
    xử lý và hiển thị từng khung hình cho đến khi hết video hoặc nhấn ``q``.
    """
    if len(sys.argv) < 2:
        print("Cach dung: python lane_detect.py <anh hoac video>")
    if not os.path.isfile(path):
        print(f"Loi: Khong tim thay file '{path}'")
        return
    path = sys.argv[1]

    if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
    # Kiem tra anh tinh
    if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        try:
            image_data = np.fromfile(path, dtype=np.uint8)
        except OSError as error:
            print("Khong doc duoc anh:", path, error)
            frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        except Exception as error:
            print(f"Khong doc duoc anh: {path} ({error})")
            return
        frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

        if frame is None:
            print("Khong doc duoc anh:", path)
            print(f"Khong doc duoc anh: {path}")
            return

        result, edges, roi = process(frame)
        cv2.imshow("canny", edges)
        cv2.imshow("roi", roi)
        cv2.imshow("result", result)

        win_name = f"Detect Lane - Green Corridor: {os.path.basename(path)}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)
        cv2.imshow(win_name, result)
        print("Da hien thi ket qua kem Lane xanh o giua. Nhan phim bat ky tren cua so anh de thoat...")
        cv2.waitKey(0)
    else:
        # Xu ly video
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"Khong the mo video: {path}")
            return

        smoother = LaneSmoother(max_hold=12, alpha=0.30)
        win_name = f"Detect Lane - Green Corridor: {os.path.basename(path)} ([Space]: Pause | [q]: Quit)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)

        paused = False
        frame_cnt = 0
        t0 = time.time()

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_cnt += 1
                result, _, _ = process(frame, smoother=smoother)

                # Hien thi thong so len goc tren
                fps = frame_cnt / max(0.001, time.time() - t0)
                hud_text = f"Frame: {frame_cnt} | FPS: {fps:.1f} | Lane: Green Corridor Active"
                cv2.putText(result, hud_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow(win_name, result)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                break
            result, _, _ = process(frame)
            cv2.imshow("result", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused

        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
