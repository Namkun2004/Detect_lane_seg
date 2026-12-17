"""
Phát hiện làn đường bằng phương pháp Bird's Eye View (BEV) + Sliding Window + Polyfit bậc 2.

Quy trình xử lý (6 bước):
    1. Biến đổi phối cảnh (Perspective Transform) vùng mặt đường -> góc nhìn từ trên xuống (BEV).
    2. Tách vạch sơn trắng/vàng bằng không gian màu HLS/HSV kết hợp đạo hàm Sobel theo trục X.
    3. Tính Histogram nửa dưới ảnh BEV để tìm gốc làn trái & phải.
    4. Quét cửa sổ trượt (Sliding Window) thu thập pixel hai làn và khớp đa thức bậc 2: x = A*y^2 + B*y + C.
    5. Tô vùng mặt đường giữa 2 làn trên không gian BEV và tính độ lệch tâm xe.
    6. Chiếu ngược (Inverse Perspective) về ảnh gốc và trộn lớp phủ kết quả.

Chạy:
    python Detect_lane_BEV.py
    python Detect_lane_BEV.py Picture/d1.jpg
    python Detect_lane_BEV.py Picture/lane.png --curve
    python Detect_lane_BEV.py Picture/drive_road.mp4
Nhấn 'q' hoặc Esc để thoát.
"""
import os
import sys
import cv2
import numpy as np


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")


def get_perspective_matrices(height, width, y_top=0.63, x_top_l=0.42, x_top_r=0.66, x_bot_l=0.08, x_bot_r=0.98):
    """Tạo ma trận biến đổi phối cảnh xuôi M (Ảnh gốc -> BEV) và nghịch đảo M_inv (BEV -> Ảnh gốc)."""
    src = np.float32([
        [x_top_l * width, y_top * height],
        [x_top_r * width, y_top * height],
        [x_bot_r * width, height - 1],
        [x_bot_l * width, height - 1],
    ])
    dst = np.float32([
        [0.25 * width, 0],
        [0.75 * width, 0],
        [0.75 * width, height - 1],
        [0.25 * width, height - 1],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    return M, M_inv, src.astype(np.int32)


def threshold_lane_pixels(bev_bgr, valid_mask=None):
    """Tạo ảnh nhị phân giữ lại các pixel vạch sơn làn đường (trắng & vàng) trên ảnh BEV.

    Kết hợp:
    - Ngưỡng màu vàng HSV (bắt tốt vạch vàng).
    - Kênh L trong HLS kết hợp ngưỡng trắng (bắt tốt vạch trắng).
    - Kênh S trong HLS + đạo hàm Sobel theo trục X.
    - Loại bỏ rìa biên đen do phép warpPerspective sinh ra.
    """
    hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
    hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
    l_channel = hls[:, :, 1]
    s_channel = hls[:, :, 2]

    # 1. Lọc vạch vàng theo HSV
    yellow_mask = cv2.inRange(hsv, np.array([15, 80, 100]), np.array([35, 255, 255]))

    # 2. Lọc vạch trắng: độ sáng cao tuyệt đối HOẶC nổi bật rõ hơn nền đường xung quanh
    white_abs = cv2.inRange(hls, np.array([0, 190, 0]), np.array([180, 255, 95]))
    blur_l = cv2.GaussianBlur(l_channel, (31, 31), 0)
    white_rel = np.zeros_like(l_channel)
    white_rel[(l_channel.astype(np.int16) - blur_l.astype(np.int16) >= 28) & (l_channel >= 95) & (s_channel <= 105)] = 255
    white_mask = cv2.bitwise_or(white_abs, white_rel)

    # 3. Kênh S mạnh (vạch màu nổi bật trên nền đường tối)
    s_binary = np.zeros_like(s_channel)
    s_binary[(s_channel >= 130) & (l_channel >= 100)] = 255

    # 4. Đạo hàm Sobel theo trục X trên kênh L (chỉ tính max bên trong vùng hợp lệ)
    sobelx = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
    abs_sobelx = np.absolute(sobelx)
    if valid_mask is not None:
        abs_sobelx = np.where(valid_mask > 0, abs_sobelx, 0)
    max_val = np.max(abs_sobelx)
    scaled_sobel = np.uint8(255 * abs_sobelx / max_val) if max_val > 0 else np.zeros_like(l_channel)
    sobel_binary = np.zeros_like(scaled_sobel)
    sobel_binary[(scaled_sobel >= 28) & (scaled_sobel <= 255) & (l_channel >= 95)] = 255

    # Hợp nhất các mặt nạ
    combined = cv2.bitwise_or(yellow_mask, white_mask)
    combined = cv2.bitwise_or(combined, s_binary)
    combined = cv2.bitwise_or(combined, sobel_binary)

    # Xóa cạnh giả dọc rìa vùng đen sinh ra bởi warpPerspective
    if valid_mask is not None:
        combined = cv2.bitwise_and(combined, valid_mask)

    # Làm sạch nhiễu chấm nhỏ bằng phép mở hình thái học nhẹ
    kernel = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    return combined


def find_lane_sliding_window(binary_warped, nwindows=9, minpix=40):
    """Dò hai đường làn bằng Histogram + Sliding Window và khớp đa thức bậc 2."""
    h, w = binary_warped.shape
    margin = max(45, int(0.08 * w))

    # Tạo ảnh màu minh họa quá trình cửa sổ trượt
    out_img = np.dstack((binary_warped, binary_warped, binary_warped))

    # Histogram nửa dưới ảnh BEV
    histogram = np.sum(binary_warped[h // 2 :, :] > 0, axis=0)
    midpoint = w // 2

    # Bỏ qua 5% rìa trái/phải để tránh nhiễu mép ảnh warp
    edge_pad = max(10, int(0.05 * w))
    left_slice = histogram[edge_pad:midpoint]
    right_slice = histogram[midpoint : w - edge_pad]

    leftx_base = int(np.argmax(left_slice) + edge_pad) if left_slice.size and np.max(left_slice) > 5 else None
    rightx_base = int(np.argmax(right_slice) + midpoint) if right_slice.size and np.max(right_slice) > 5 else None

    window_height = h // nwindows
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = h - (window + 1) * window_height
        win_y_high = h - window * window_height

        if leftx_current is not None:
            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
            good_left_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xleft_low)
                & (nonzerox < win_xleft_high)
            ).nonzero()[0]
            left_lane_inds.append(good_left_inds)
            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))

        if rightx_current is not None:
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin
            cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 255, 0), 2)
            good_right_inds = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xright_low)
                & (nonzerox < win_xright_high)
            ).nonzero()[0]
            right_lane_inds.append(good_right_inds)
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
    right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)

    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]

    # Tô màu pixel tìm được: đỏ cho làn trái, xanh dương cho làn phải
    out_img[lefty, leftx] = [0, 0, 255]
    out_img[righty, rightx] = [255, 100, 0]

    ploty = np.linspace(0, h - 1, h)
    left_fitx = None
    right_fitx = None
    left_fit = None
    right_fit = None

    min_points = max(60, int(0.0003 * h * w))
    if len(lefty) >= min_points and len(np.unique(lefty)) >= 5:
        left_fit = np.polyfit(lefty, leftx, 2)
        left_fitx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
        pts_l = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(out_img, pts_l, False, (0, 255, 255), 3)

    if len(righty) >= min_points and len(np.unique(righty)) >= 5:
        right_fit = np.polyfit(righty, rightx, 2)
        right_fitx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]
        pts_r = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(out_img, pts_r, False, (255, 255, 0), 3)

    return left_fitx, right_fitx, ploty, out_img, left_fit, right_fit


def process(frame, roi_params=None):
    """Phát hiện làn đường trên một khung hình bằng phương pháp BEV.

    Returns:
        (result, bev_debug, sliding_window_img):
        - result: Ảnh gốc đã phủ làn đường (và thông số độ lệch).
        - bev_debug: Ảnh BEV đã vẽ 2 đường làn & vùng phủ.
        - sliding_window_img: Ảnh nhị phân BEV kèm các ô cửa sổ trượt và đường polyfit.
    """
    h, w = frame.shape[:2]
    kwargs = roi_params or {}
    M, M_inv, src_pts = get_perspective_matrices(h, w, **kwargs)

    # 1. Chiếu sang không gian BEV và tạo mặt nạ vùng hợp lệ (bỏ rìa đen khi warp)
    bev = cv2.warpPerspective(frame, M, (w, h), flags=cv2.INTER_LINEAR)
    ones_mask = np.full((h, w), 255, dtype=np.uint8)
    valid_mask = cv2.warpPerspective(ones_mask, M, (w, h), flags=cv2.INTER_NEAREST)
    valid_mask = cv2.erode(valid_mask, np.ones((11, 11), np.uint8))

    # 2. Tách vạch sơn trắng/vàng + Sobel X
    binary_bev = threshold_lane_pixels(bev, valid_mask=valid_mask)

    # 3. Histogram + Sliding Window + Polyfit bậc 2
    left_fitx, right_fitx, ploty, sw_img, _, _ = find_lane_sliding_window(binary_bev)

    # 4. Vẽ lớp phủ vùng làn đường trên không gian BEV
    bev_overlay = np.zeros_like(frame)
    bev_debug = bev.copy()

    if left_fitx is not None and right_fitx is not None:
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right)).astype(np.int32)
        cv2.fillPoly(bev_overlay, pts, (0, 220, 0))
        cv2.fillPoly(bev_debug, pts, (0, 180, 0))

    if left_fitx is not None:
        pts_l = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(bev_overlay, pts_l, False, (0, 255, 255), 10)
        cv2.polylines(bev_debug, pts_l, False, (0, 255, 255), 6)

    if right_fitx is not None:
        pts_r = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(bev_overlay, pts_r, False, (255, 255, 0), 10)
        cv2.polylines(bev_debug, pts_r, False, (255, 255, 0), 6)

    # 5. Chiếu ngược từ BEV về góc nhìn gốc
    unwarped_overlay = cv2.warpPerspective(bev_overlay, M_inv, (w, h), flags=cv2.INTER_LINEAR)
    result = cv2.addWeighted(frame, 1.0, unwarped_overlay, 0.45, 0)

    # Vẽ nhẹ khung ROI nguồn để dễ đối chiếu vùng chiếu BEV
    cv2.polylines(result, [src_pts], isClosed=True, color=(0, 140, 255), thickness=2)

    # Tính độ lệch tâm xe nếu phát hiện đủ 2 làn
    status = "BEV Lane Detection"
    if left_fitx is not None and right_fitx is not None:
        lane_center = (left_fitx[-1] + right_fitx[-1]) / 2.0
        lane_width_px = max(1.0, right_fitx[-1] - left_fitx[-1])
        # Quy ước chiều rộng làn chuẩn ~3.7m để ước lượng độ lệch mét
        offset_m = ((w / 2.0) - lane_center) * (3.7 / lane_width_px)
        side = "phai" if offset_m > 0 else "trai"
        status = f"BEV: 2/2 lan | Lech tam: {abs(offset_m):.2f}m ve ben {side}"
    elif left_fitx is not None or right_fitx is not None:
        status = "BEV: 1/2 lan (can chinh ROI hoac nguong mau)"
    else:
        status = "BEV: 0/2 lan"

    cv2.rectangle(result, (10, 10), (min(w - 10, 740), 50), (20, 20, 20), -1)
    cv2.putText(result, status, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)

    return result, bev_debug, sw_img


def list_picture_media(base_dir):
    """Liệt kê file ảnh/video trong Picture/ để chọn nhanh từ terminal."""
    picture_dir = os.path.join(base_dir, "Picture")
    if not os.path.isdir(picture_dir):
        return []
    return sorted(
        os.path.join(picture_dir, f)
        for f in os.listdir(picture_dir)
        if os.path.isfile(os.path.join(picture_dir, f))
        and f.lower().endswith(IMAGE_EXTENSIONS + VIDEO_EXTENSIONS)
    )


def resolve_path(raw_path, base_dir):
    raw_path = raw_path.strip().strip('"').strip("'")
    for candidate in (raw_path, os.path.join(base_dir, raw_path), os.path.join(base_dir, "Picture", raw_path)):
        if os.path.isfile(candidate):
            return candidate
    return raw_path


def choose_media_terminal(base_dir):
    media = list_picture_media(base_dir)
    if not media:
        print("Cach dung: python Detect_lane_BEV.py <duong_dan_anh_hoac_video>")
        return None
    print("=" * 65)
    print("CHON FILE DE CHAY BEV (Bird's Eye View):")
    for i, p in enumerate(media, 1):
        tag = "[VIDEO]" if p.lower().endswith(VIDEO_EXTENSIONS) else "[ANH]  "
        print(f"  {i}. {tag} Picture/{os.path.basename(p)}")
    print("=" * 65)
    while True:
        try:
            choice = input(f"Chon so (1-{len(media)}), nhap duong dan (Enter = 1, 'q' = thoat): ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice.lower() == "q":
            return None
        if choice == "":
            return media[0]
        if choice.isdigit() and 1 <= int(choice) <= len(media):
            return media[int(choice) - 1]
        resolved = resolve_path(choice, base_dir)
        if os.path.isfile(resolved):
            return resolved
        print(f"Khong tim thay '{choice}'. Vui long thu lai.")


CURVE_ROI_PARAMS = {
    "y_top": 0.60,
    "x_top_l": 0.35,
    "x_top_r": 0.78,
    "x_bot_l": 0.05,
    "x_bot_r": 0.99,
}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    args = sys.argv[1:]
    use_curve = "--curve" in args
    file_args = [a for a in args if not a.startswith("--")]

    if file_args:
        path = resolve_path(file_args[0], base_dir)
    else:
        path = choose_media_terminal(base_dir)
        if path is None:
            return
        if not use_curve:
            try:
                roi_choice = input("Chon ROI BEV: [1] Mac dinh (duong thang) | [2] Mo rong (duong cua gat): ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            use_curve = roi_choice == "2"

    roi_params = CURVE_ROI_PARAMS if use_curve else None

    if not os.path.isfile(path):
        print(f"Khong tim thay file: '{path}'")
        return

    if path.lower().endswith(IMAGE_EXTENSIONS):
        try:
            image_data = np.fromfile(path, dtype=np.uint8)
        except OSError as error:
            print("Khong doc duoc anh:", path, error)
            return
        frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        if frame is None:
            print("Khong doc duoc anh:", path)
            return

        result, bev_debug, sw_img = process(frame, roi_params=roi_params)
        for win_name, img in (
            ("BEV - Ket qua cuoi", result),
            ("BEV - Goc nhin tu tren xuong", bev_debug),
            ("BEV - Sliding Window", sw_img),
        ):
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.imshow(win_name, img)
        cv2.waitKey(0)
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("Khong mo duoc video:", path)
            return
        cv2.namedWindow("BEV - Ket qua video", cv2.WINDOW_NORMAL)
        cv2.namedWindow("BEV - Sliding Window", cv2.WINDOW_NORMAL)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            result, _, sw_img = process(frame, roi_params=roi_params)
            cv2.imshow("BEV - Ket qua video", result)
            cv2.imshow("BEV - Sliding Window", sw_img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
