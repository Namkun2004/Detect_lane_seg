"""
Chuong trinh truc quan hoa tung buoc xu ly & tinh chinh (tune) tham so bang GUI
cho thuat toan phat hien lan duong.

Cach dung:
    python demo_cac_buoc.py
    hoac
    python demo_cac_buoc.py Picture/d3.jpg
    hoac
    python demo_cac_buoc.py Picture/drive_road.mp4 --gui
    hoac
    python demo_cac_buoc.py Picture/drive_road.mp4 --step
"""
import os
import sys
import cv2
import numpy as np


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS + VIDEO_EXTENSIONS

DEFAULT_PARAMS = {
    "blur_ksize": 5,
    "canny_th1": 50,
    "canny_th2": 150,
    "roi_y_top": 60,
    "roi_x_top_l": 45,
    "roi_x_top_r": 55,
    "roi_x_bot_l": 10,
    "roi_x_bot_r": 90,
    "hough_thresh": 30,
    "hough_min_len": 50,
    "hough_max_gap": 40,
    "slope_min": 30,
    "slope_max": 1000,
    "weighted_avg": 0,
}

PRESETS = {
    "Mac dinh (Code goc)": dict(DEFAULT_PARAMS),
    "Duong thang (Tune.md)": {
        "blur_ksize": 5,
        "canny_th1": 50,
        "canny_th2": 150,
        "roi_y_top": 60,
        "roi_x_top_l": 45,
        "roi_x_top_r": 55,
        "roi_x_bot_l": 10,
        "roi_x_bot_r": 90,
        "hough_thresh": 30,
        "hough_min_len": 40,
        "hough_max_gap": 100,
        "slope_min": 30,
        "slope_max": 250,
        "weighted_avg": 1,
    },
    "Khuc cua / Deo (lane.png)": {
        "blur_ksize": 5,
        "canny_th1": 40,
        "canny_th2": 120,
        "roi_y_top": 60,
        "roi_x_top_l": 40,
        "roi_x_top_r": 75,
        "roi_x_bot_l": 10,
        "roi_x_bot_r": 98,
        "hough_thresh": 20,
        "hough_min_len": 25,
        "hough_max_gap": 120,
        "slope_min": 25,
        "slope_max": 250,
        "weighted_avg": 1,
    },
    "Toi uu cho d3 (Ham / Nhieu)": {
        "blur_ksize": 5,
        "canny_th1": 60,
        "canny_th2": 160,
        "roi_y_top": 74,
        "roi_x_top_l": 42,
        "roi_x_top_r": 58,
        "roi_x_bot_l": 12,
        "roi_x_bot_r": 86,
        "hough_thresh": 30,
        "hough_min_len": 40,
        "hough_max_gap": 80,
        "slope_min": 35,
        "slope_max": 200,
        "weighted_avg": 1,
    },
}


def roi_polygon(height, width, y_top=0.60, x_top_l=0.45, x_top_r=0.55, x_bot_l=0.10, x_bot_r=0.90):
    """Xac dinh 4 dinh cua vung quan tam hinh thang theo ty le."""
    return np.array([[
        (int(x_bot_l * width), height - 1),
        (int(x_top_l * width), int(y_top * height)),
        (int(x_top_r * width), int(y_top * height)),
        (int(x_bot_r * width), height - 1),
    ]], dtype=np.int32)


def make_line(y1, y2, slope, intercept, max_abs_x=100000):
    """Tao doan thang tu y = slope * x + intercept."""
    if abs(slope) < 1e-6:
        return None
    x1_f = (y1 - intercept) / slope
    x2_f = (y2 - intercept) / slope
    if not (np.isfinite(x1_f) and np.isfinite(x2_f)):
        return None
    if abs(x1_f) > max_abs_x or abs(x2_f) > max_abs_x:
        return None
    return (int(x1_f), int(y1), int(x2_f), int(y2))


def is_video_file(path):
    """Kiem tra duong dan co phai file video hay khong."""
    return path.lower().endswith(VIDEO_EXTENSIONS)


def load_image_unicode(path):
    """Doc anh ho tro duong dan tieng Viet / Unicode tren Windows."""
    image_data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(image_data, cv2.IMREAD_COLOR)


def list_picture_media(base_dir):
    """Liet ke danh sach file anh va video trong thu muc Picture/."""
    picture_dir = os.path.join(base_dir, "Picture")
    if not os.path.isdir(picture_dir):
        return []
    return sorted(
        os.path.join(picture_dir, f)
        for f in os.listdir(picture_dir)
        if os.path.isfile(os.path.join(picture_dir, f))
        and f.lower().endswith(MEDIA_EXTENSIONS)
    )


def resolve_image_path(raw_path, base_dir):
    """Tim duong dan anh/video hop le tu thu muc hien tai, thu muc script hoac Picture/."""
    raw_path = raw_path.strip().strip('"').strip("'")
    candidates = [
        raw_path,
        os.path.join(base_dir, raw_path),
        os.path.join(base_dir, "Picture", raw_path),
    ]
    return next((p for p in candidates if os.path.isfile(p)), raw_path)


def choose_image_from_terminal(base_dir):
    """Hien thi danh sach anh/video trong thu muc Picture va cho nguoi dung chon trong terminal."""
    media_paths = list_picture_media(base_dir)
    print("=" * 70)
    if media_paths:
        print("DANH SACH ANH / VIDEO TRONG THU MUC Picture:")
        for idx, media_path in enumerate(media_paths, start=1):
            tag = "[VIDEO]" if is_video_file(media_path) else "[ANH]  "
            print(f"  {idx}. {tag} Picture/{os.path.basename(media_path)}")
    else:
        print("Khong tim thay anh hoac video nao trong thu muc Picture.")
    print("=" * 70)

    while True:
        try:
            prompt = (
                f"Chon so (1-{len(media_paths)}), nhap ten/duong dan "
                "(Enter = 1, 'q' = thoat): "
                if media_paths else
                "Nhap duong dan anh/video ('q' = thoat): "
            )
            choice = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDa huy chon file.")
            return None

        if choice.lower() == "q":
            return None

        if choice == "":
            if media_paths:
                return media_paths[0]
            print("Vui long nhap duong dan hop le.")
            continue

        if choice.isdigit() and media_paths:
            index = int(choice)
            if 1 <= index <= len(media_paths):
                return media_paths[index - 1]
            print(f"So thu tu khong hop le. Vui long chon tu 1 den {len(media_paths)}.")
            continue

        resolved = resolve_image_path(choice, base_dir)
        if os.path.isfile(resolved):
            return resolved
        print(f"Khong tim thay file '{choice}'. Vui long thu lai.")


def compute_pipeline_with_metrics(frame, params=None):
    """Thuc thi 8 buoc xu ly va tra ve (steps, metrics) phuc vu hien thi & ve bieu do."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)

    h, w = frame.shape[:2]

    # Buoc 1: Anh goc
    step1_img = frame.copy()
    step1_info = (
        "1. Anh goc (Original RGB/BGR)",
        f"Kich thuoc ma tran 3 kenh: {frame.shape}",
        f"- Kich thuoc: {w}x{h}, 3 kenh mau (BGR)\n- Tong so phan tu: {frame.size:,} gia tri byte.",
    )

    # Buoc 2: Chuyen sang anh xam
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    step2_img = gray.copy()
    step2_info = (
        "2. Chuyen anh xam (Grayscale - cv2.cvtColor)",
        f"Giam xuong 1 kenh: {gray.shape} (Giam 3 lan dung luong bo nho)",
        f"- Cong thuc: Y = 0.299*R + 0.587*G + 0.114*B\n- Dung luong giam tu {frame.size:,} xuong {gray.size:,} phan tu.",
    )

    # Buoc 3: Lam mo Gauss
    ksize = max(1, int(p["blur_ksize"]))
    if ksize % 2 == 0:
        ksize += 1
    blur = cv2.GaussianBlur(gray, (ksize, ksize), 0) if ksize > 1 else gray.copy()
    step3_img = blur.copy()
    std_before = float(np.std(gray))
    std_after = float(np.std(blur))
    step3_info = (
        "3. Loc mo Gauss (Gaussian Blur)",
        f"Kernel ({ksize}x{ksize}): Do lech chuan {std_before:.2f} -> {std_after:.2f}",
        f"- Tich chap voi ma tran Gauss {ksize}x{ksize} de lam min mat duong truoc khi tinh dao ham.",
    )

    # Buoc 4: Tach bien Canny
    th1 = max(0, int(p["canny_th1"]))
    th2 = max(th1, int(p["canny_th2"]))
    edges = cv2.Canny(blur, th1, th2)
    step4_img = edges.copy()
    white_pixels = int(np.sum(edges == 255))
    step4_info = (
        "4. Phat hien canh Canny (Canny Edge)",
        f"Nguong [{th1}, {th2}]: Giu lai {white_pixels:,} pixel bien",
        f"- Tinh Gradient Sobel -> Triet tieu khong cuc dai (NMS) -> Nguong kep ({th1}, {th2}).",
    )

    # Buoc 5: Loc vung quan tam ROI
    y_top = p["roi_y_top"] / 100.0
    x_top_l = p["roi_x_top_l"] / 100.0
    x_top_r = max(x_top_l + 0.02, p["roi_x_top_r"] / 100.0)
    x_bot_l = p["roi_x_bot_l"] / 100.0
    x_bot_r = max(x_bot_l + 0.05, p["roi_x_bot_r"] / 100.0)

    polygon = roi_polygon(h, w, y_top, x_top_l, min(1.0, x_top_r), x_bot_l, min(1.0, x_bot_r))
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)

    step5_img = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    cv2.polylines(step5_img, polygon, isClosed=True, color=(0, 0, 255), thickness=3)
    roi_white_pixels = int(np.sum(roi == 255))
    loai_bo = (1 - roi_white_pixels / max(white_pixels, 1)) * 100
    step5_info = (
        "5. Cat vung quan tam ROI",
        f"Loai {loai_bo:.1f}% canh ngoai ROI | Con {roi_white_pixels:,} pixel | y_top={y_top:.2f}",
        f"- ROI: y_top={y_top:.2f}, top=({x_top_l:.2f}, {x_top_r:.2f}), bot=({x_bot_l:.2f}, {x_bot_r:.2f}).",
    )

    # Buoc 6: Doan thang tho tu Hough Transform
    h_thresh = max(1, int(p["hough_thresh"]))
    h_min_len = max(1, int(p["hough_min_len"]))
    h_max_gap = max(0, int(p["hough_max_gap"]))
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=h_thresh,
        minLineLength=h_min_len,
        maxLineGap=h_max_gap,
    )
    step6_img = frame.copy()
    num_lines = len(lines) if lines is not None else 0
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(step6_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    step6_info = (
        "6. Doan thang tho HoughLinesP",
        f"{num_lines} doan tho (th={h_thresh}, minL={h_min_len}, gap={h_max_gap})",
        f"- Phat hien {num_lines} doan thang tho trong vung ROI.",
    )

    # Buoc 7: Phan loai & Gom lan
    slope_min = p["slope_min"] / 100.0
    slope_max = max(slope_min + 0.05, p["slope_max"] / 100.0)
    use_weighted = bool(p["weighted_avg"])

    left_items = []
    right_items = []
    rejected_slopes = []
    rejected_count = 0

    step7_img = frame.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if x1 == x2:
                rejected_count += 1
                continue
            slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
            if abs(slope) < slope_min or abs(slope) > slope_max:
                rejected_count += 1
                rejected_slopes.append(float(slope))
                cv2.line(step7_img, (x1, y1), (x2, y2), (140, 140, 140), 1)
                continue
            length = float(np.hypot(x2 - x1, y2 - y1))
            if slope < 0:
                left_items.append((slope, intercept, length))
                cv2.line(step7_img, (x1, y1), (x2, y2), (0, 180, 180), 2)
            else:
                right_items.append((slope, intercept, length))
                cv2.line(step7_img, (x1, y1), (x2, y2), (180, 180, 0), 2)

    def fit_average(items):
        if not items:
            return None
        arr = np.array(items, dtype=np.float64)
        if use_weighted:
            weights = arr[:, 2]
            avg_slope = float(np.average(arr[:, 0], weights=weights))
            avg_intercept = float(np.average(arr[:, 1], weights=weights))
        else:
            avg_slope = float(np.mean(arr[:, 0]))
            avg_intercept = float(np.mean(arr[:, 1]))
        return avg_slope, avg_intercept

    y1_line, y2_line = h, int(y_top * h)
    left_fit = fit_average(left_items)
    right_fit = fit_average(right_items)
    left_lane = make_line(y1_line, y2_line, *left_fit) if left_fit else None
    right_lane = make_line(y1_line, y2_line, *right_fit) if right_fit else None

    if left_lane:
        cv2.line(step7_img, left_lane[:2], left_lane[2:], (0, 255, 255), 6)
    if right_lane:
        cv2.line(step7_img, right_lane[:2], right_lane[2:], (255, 255, 0), 6)

    mode_str = "Co trong so" if use_weighted else "Mean"
    step7_info = (
        "7. Phan loai & Gom lan (average_lanes)",
        f"Trai: {len(left_items)} | Phai: {len(right_items)} | Loai: {rejected_count} | |slope| in [{slope_min:.2f}, {slope_max:.2f}] ({mode_str})",
        f"- Xam nhat: doan bi loai | Vang: lan trai | Xanh lo: lan phai.",
    )

    # Buoc 8: Ket qua cuoi cung (Alpha Blending + To lane xanh o giua)
    overlay_poly = np.zeros_like(frame)
    overlay_lines = np.zeros_like(frame)

    # To mau xanh la cay o giua 2 lan duong (lane corridor)
    if left_lane is not None and right_lane is not None:
        pts = np.array([[
            (left_lane[0], left_lane[1]),
            (left_lane[2], left_lane[3]),
            (right_lane[2], right_lane[3]),
            (right_lane[0], right_lane[1]),
        ]], dtype=np.int32)
        cv2.fillPoly(overlay_poly, pts, (0, 255, 0))

    # Ve 2 vach vien lan duong
    for lane in (left_lane, right_lane):
        if lane is not None:
            cv2.line(overlay_lines, lane[:2], lane[2:], (0, 255, 0), 10)

    # Tron lop phu: 35% cho vung xanh o giua, 85% cho 2 vien vach
    blended = cv2.addWeighted(frame, 1.0, overlay_poly, 0.35, 0)
    step8_img = cv2.addWeighted(blended, 1.0, overlay_lines, 0.85, 0)
    detected_cnt = int(left_lane is not None) + int(right_lane is not None)
    step8_info = (
        "8. Ket qua cuoi cung (Alpha Blending)",
        f"Nhan dien {detected_cnt}/2 lan duong | L={left_lane} | R={right_lane}",
        "- Output = Anh goc + 35% Lane xanh o giua + 85% Vien vach ke.",
    )

    steps = [
        (step1_img, step1_info),
        (step2_img, step2_info),
        (step3_img, step3_info),
        (step4_img, step4_info),
        (step5_img, step5_info),
        (step6_img, step6_info),
        (step7_img, step7_info),
        (step8_img, step8_info),
    ]
    metrics = {
        "width": w,
        "height": h,
        "std_before": std_before,
        "std_after": std_after,
        "canny_pixels": white_pixels,
        "roi_pixels": roi_white_pixels,
        "roi_removed_pct": loai_bo,
        "total_hough": num_lines,
        "left_slopes": [float(s) for s, _, _ in left_items],
        "right_slopes": [float(s) for s, _, _ in right_items],
        "rejected_slopes": rejected_slopes,
        "left_count": len(left_items),
        "right_count": len(right_items),
        "rejected_count": rejected_count,
        "left_lane": left_lane,
        "right_lane": right_lane,
        "params": {
            "blur_ksize": ksize,
            "canny_th1": th1,
            "canny_th2": th2,
            "y_top": y_top,
            "x_top_l": x_top_l,
            "x_top_r": min(1.0, x_top_r),
            "x_bot_l": x_bot_l,
            "x_bot_r": min(1.0, x_bot_r),
            "hough_thresh": h_thresh,
            "hough_min_len": h_min_len,
            "hough_max_gap": h_max_gap,
            "slope_min": slope_min,
            "slope_max": slope_max,
            "weighted_avg": use_weighted,
        },
    }
    return steps, metrics


def compute_pipeline_steps(frame, params=None):
    """Thuc thi toan bo 8 buoc xu ly anh theo bo tham so params."""
    steps, _ = compute_pipeline_with_metrics(frame, params)
    return steps


def render_charts_panel(metrics, media_name="", width=1360, height=430):
    """Ve bang 14 thong so va 2 bieu do ket qua (phan bo slope & thong ke cac buoc)."""
    canvas = np.full((height, width, 3), (24, 26, 30), dtype=np.uint8)
    p = metrics["params"]

    # Chia 3 cot: [0..430] Bang thong so | [435..915] Bieu do slope | [920..1360] Bieu do buoc
    panels = [
        (10, 10, 430, height - 10, "14 THONG SO & CHI SO KET QUA"),
        (445, 10, 910, height - 10, "BIEU DO 1: PHAN BO DO DOC (SLOPE) HOUGH"),
        (925, 10, width - 10, height - 10, "BIEU DO 2: LOC DOAN & GIU PIXEL ROI"),
    ]
    for x1, y1, x2, y2, title in panels:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 37, 43), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 76, 88), 1)
        cv2.putText(canvas, title, (x1 + 12, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (x1 + 10, y1 + 36), (x2 - 10, y1 + 36), (65, 70, 82), 1)

    # --- Panel 1: Bang 14 thong so ---
    rows = [
        (f"File: {media_name or 'N/A'} ({metrics['width']}x{metrics['height']})", (220, 220, 220)),
        (f"[1] Blur ksize       : {p['blur_ksize']}x{p['blur_ksize']} (std {metrics['std_before']:.1f}->{metrics['std_after']:.1f})", (180, 220, 255)),
        (f"[2] Canny th1 / th2  : {p['canny_th1']} / {p['canny_th2']}", (180, 220, 255)),
        (f"[3] ROI y_top        : {p['y_top']:.2f}", (180, 220, 255)),
        (f"    ROI top (L, R)   : ({p['x_top_l']:.2f}, {p['x_top_r']:.2f})", (180, 220, 255)),
        (f"    ROI bot (L, R)   : ({p['x_bot_l']:.2f}, {p['x_bot_r']:.2f})", (180, 220, 255)),
        (f"[4] Hough thresh     : {p['hough_thresh']}", (180, 220, 255)),
        (f"    Hough minLen/Gap : {p['hough_min_len']} px / {p['hough_max_gap']} px", (180, 220, 255)),
        (f"[5] |slope| min/max  : {p['slope_min']:.2f} .. {p['slope_max']:.2f}", (180, 220, 255)),
        (f"    Weighted avg     : {'Co trong so' if p['weighted_avg'] else 'Mean'}", (180, 220, 255)),
        ("--- CHI SO DO DAC ---", (150, 150, 160)),
        (f"Canny px / ROI px    : {metrics['canny_pixels']:,} / {metrics['roi_pixels']:,}", (220, 240, 220)),
        (f"ROI da loai nhieu    : {metrics['roi_removed_pct']:.1f}%", (220, 240, 220)),
        (f"Hough (Tong/T/P/Loai): {metrics['total_hough']} / {metrics['left_count']} / {metrics['right_count']} / {metrics['rejected_count']}", (220, 240, 220)),
        (f"Left Lane            : {metrics['left_lane']}", (0, 255, 255)),
        (f"Right Lane           : {metrics['right_lane']}", (255, 255, 0)),
    ]
    y_cursor = 64
    for text, color in rows:
        cv2.putText(canvas, text, (22, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        y_cursor += 22

    # --- Panel 2: Histogram phan bo slope ---
    gx1, gy1, gx2, gy2 = 465, 65, 890, height - 65
    plot_w = gx2 - gx1
    plot_h = gy2 - gy1
    # Chia 16 bin tu -4.0 den +4.0 (moi bin rong 0.5)
    bins = np.linspace(-4.0, 4.0, 17)
    all_slopes = (
        [(s, "left") for s in metrics["left_slopes"]]
        + [(s, "right") for s in metrics["right_slopes"]]
        + [(s, "rej") for s in metrics["rejected_slopes"]]
    )
    bin_counts = [{"left": 0, "right": 0, "rej": 0} for _ in range(16)]
    for s, tag in all_slopes:
        s_clamped = max(-3.99, min(3.99, s))
        idx = int((s_clamped + 4.0) / 0.5)
        idx = max(0, min(15, idx))
        bin_counts[idx][tag] += 1

    max_cnt = max([sum(b.values()) for b in bin_counts] + [1])

    # To nen vung hop le trai & phai
    def slope_to_x(s_val):
        s_c = max(-4.0, min(4.0, s_val))
        return int(gx1 + ((s_c + 4.0) / 8.0) * plot_w)

    lx_a, lx_b = slope_to_x(-p["slope_max"]), slope_to_x(-p["slope_min"])
    rx_a, rx_b = slope_to_x(p["slope_min"]), slope_to_x(p["slope_max"])
    if lx_b > lx_a:
        cv2.rectangle(canvas, (lx_a, gy1), (lx_b, gy2), (40, 50, 35), -1)
    if rx_b > rx_a:
        cv2.rectangle(canvas, (rx_a, gy1), (rx_b, gy2), (48, 48, 30), -1)

    cv2.line(canvas, (gx1, gy2), (gx2, gy2), (160, 160, 170), 1)
    cv2.line(canvas, (slope_to_x(0.0), gy1), (slope_to_x(0.0), gy2), (100, 100, 110), 1)

    bar_w = max(8, plot_w // 16 - 4)
    for i, counts in enumerate(bin_counts):
        bx = gx1 + int((i + 0.5) * plot_w / 16) - bar_w // 2
        cur_y = gy2
        for tag, col in (("left", (0, 220, 220)), ("right", (220, 220, 0)), ("rej", (95, 95, 220))):
            cnt = counts[tag]
            if cnt > 0:
                bh = max(3, int((cnt / max_cnt) * (plot_h - 20)))
                cv2.rectangle(canvas, (bx, cur_y - bh), (bx + bar_w, cur_y), col, -1)
                cur_y -= bh
        total_b = sum(counts.values())
        if total_b > 0:
            cv2.putText(canvas, str(total_b), (bx + 2, cur_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)

    for tick in (-4, -2, -1, 0, 1, 2, 4):
        tx = slope_to_x(float(tick))
        cv2.line(canvas, (tx, gy2), (tx, gy2 + 5), (160, 160, 170), 1)
        cv2.putText(canvas, f"{tick}", (tx - 8, gy2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    cv2.putText(canvas, "Vang: Lan trai | Xanh lo: Lan phai | Do/Cam: Bi loai (outlier)", (460, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    # --- Panel 3: Bieu do cot thong ke Hough & % pixel ROI ---
    bx1, by1, bx2, by2 = 955, 70, width - 35, 255
    cv2.line(canvas, (bx1, by2), (bx2, by2), (160, 160, 170), 1)
    bar_items = [
        ("Tong", metrics["total_hough"], (60, 60, 235)),
        ("Trai", metrics["left_count"], (0, 220, 220)),
        ("Phai", metrics["right_count"], (220, 220, 0)),
        ("Loai", metrics["rejected_count"], (130, 130, 140)),
    ]
    max_bar = max([v for _, v, _ in bar_items] + [1])
    slot_w = (bx2 - bx1) // 4
    for i, (lbl, val, col) in enumerate(bar_items):
        cx = bx1 + i * slot_w + slot_w // 2
        bw = 44
        bh = int((val / max_bar) * (by2 - by1 - 24))
        cv2.rectangle(canvas, (cx - bw // 2, by2 - bh), (cx + bw // 2, by2), col, -1)
        cv2.putText(canvas, str(val), (cx - 12, by2 - bh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (cx - 18, by2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)

    # Thanh ty le ROI pixel giu lai vs loai bo
    py1 = 315
    pw = width - 70 - 945
    kept_pct = max(0.0, 100.0 - metrics["roi_removed_pct"])
    kept_w = int((kept_pct / 100.0) * pw)
    cv2.putText(canvas, f"Ty le pixel bien giu trong ROI: {kept_pct:.1f}% (Loai {metrics['roi_removed_pct']:.1f}%)", (945, py1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (945, py1), (945 + pw, py1 + 28), (75, 75, 85), -1)
    if kept_w > 0:
        cv2.rectangle(canvas, (945, py1), (945 + kept_w, py1 + 28), (60, 210, 90), -1)
    cv2.rectangle(canvas, (945, py1), (945 + pw, py1 + 28), (150, 150, 160), 1)
    cv2.putText(canvas, f"Canny: {metrics['canny_pixels']:,} px -> ROI: {metrics['roi_pixels']:,} px", (945, py1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 220, 180), 1, cv2.LINE_AA)

    return canvas


def build_full_report_image(steps, metrics, media_name=""):
    """Ghep luoi anh cac buoc (B4..B8 + B1) cung bang thong so va 2 bieu do ket qua."""
    tile_w, tile_h = 440, 250
    selected_indices = [3, 4, 5, 6, 7]  # Buoc 4, 5, 6, 7, 8
    tiles = []

    # Tile dau tien la Buoc 1 (Anh goc), 5 tile tiep theo la B4..B8 -> luoi 2x3 = 6 o
    for idx in [0] + selected_indices:
        raw_img, (title, note, _) = steps[idx]
        bgr = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR) if len(raw_img.shape) == 2 else raw_img.copy()
        resized = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        card = np.full((tile_h + 44, tile_w + 8, 3), (32, 35, 42), dtype=np.uint8)
        card[40 : 40 + tile_h, 4 : 4 + tile_w] = resized
        cv2.putText(card, f"Buoc {idx + 1}: {title.split('. ', 1)[-1][:40]}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(card, note[:68], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (195, 200, 210), 1, cv2.LINE_AA)
        tiles.append(card)

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:])
    grid = np.vstack([row1, row2])
    charts = render_charts_panel(metrics, media_name=media_name, width=grid.shape[1], height=430)
    return np.vstack([grid, charts])


def compute_pipeline_steps(frame, params=None):
    """Thuc thi toan bo 8 buoc xu ly anh theo bo tham so params."""
    steps, _ = compute_pipeline_with_metrics(frame, params)
    return steps


def add_header_banner(image, step_num, title, note=""):
    """Gan banner thong tin dep mat len dau anh de quan sat."""
    h, w = image.shape[:2]
    if len(image.shape) == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    banner_height = 70
    banner = np.zeros((banner_height, w, 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)

    text_title = f"Buoc {step_num}: {title}"
    cv2.putText(banner, text_title, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    if note:
        cv2.putText(banner, note, (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    return np.vstack([banner, canvas])


def bgr_to_tk_photo(tk_module, bgr_img, max_w, max_h):
    """Chuyen anh OpenCV BGR/Gray sang tk.PhotoImage bang dinh dang PPM toc do cao."""
    if len(bgr_img.shape) == 2:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    h, w = rgb.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    if new_w != w or new_h != h:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    header = f"P6\n{new_w} {new_h}\n255\n".encode("ascii")
    return tk_module.PhotoImage(data=header + rgb.tobytes())


def run_step_by_step_cv2(frame, params=None):
    """Che do xem tung buoc bang cua so OpenCV truyen thong."""
    steps = compute_pipeline_steps(frame, params)
    h, w = frame.shape[:2]
    print("=" * 70)
    print("BAT DAU DEMO TUNG BUOC XU LY ANH NHAN DIEN LAN DUONG")
    print(f"Kich thuoc anh: Width = {w}px, Height = {h}px")
    print("Nhan phim bat ky de qua buoc ke tiep | 'b': quay lai | 'q': thoat")
    print("=" * 70)

    current_step = 0
    window_name = "DEMO TUNG BUOC XU LY ANH PHAT HIEN LAN DUONG"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    except cv2.error:
        print("Khong the khoi tao cua so OpenCV (khong co moi truong GUI).")
        return

    while 0 <= current_step < len(steps):
        img_raw, (title, banner_text, console_detail) = steps[current_step]
        display_img = add_header_banner(img_raw, current_step + 1, title, banner_text)

        print(f"\n>>> DANG HIEN THI BUOC {current_step + 1}/8: {title}")
        print(f"    Ghi chu: {banner_text}")
        print(f"    Toan hoc / Du lieu: \n{console_detail}")
        print("    [Dieu khien] Phim bat ky: Tiep | 'b': Quay lai | 'q'/ESC: Thoat")

        cv2.imshow(window_name, display_img)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("b"), ord("B")):
            if current_step > 0:
                current_step -= 1
        else:
            current_step += 1

    cv2.destroyAllWindows()
    print("\n" + "=" * 70)
    print("HOAN THANH QUA TRINH DEMO!")
    print("=" * 70)


def run_video_cv2(video_path, params=None):
    """Phat video bang cua so OpenCV, cho phep bam phim 1..8 de doi buoc xem truc tiep."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Khong the mo video: '{video_path}'")
        return

    current_step = 7  # Mac dinh xem Buoc 8 (ket qua cuoi)
    paused = False
    window_name = "VIDEO DEMO PHAT HIEN LAN DUONG (Phim 1-8: Doi buoc | Space: Dung | q: Thoat)"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    except cv2.error:
        cap.release()
        print("Khong the khoi tao cua so OpenCV (khong co moi truong GUI).")
        return

    print("=" * 70)
    print(f"DANG PHAT VIDEO: {os.path.basename(video_path)}")
    print("Phim 1..8: Chon buoc hien thi | Space: Tam dung/Tiep tuc | q/ESC: Thoat")
    print("=" * 70)

    last_frame = None
    while True:
        if not paused or last_frame is None:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            last_frame = frame

        steps = compute_pipeline_steps(last_frame, params)
        img_raw, (title, banner_text, _) = steps[current_step]
        display_img = add_header_banner(img_raw, current_step + 1, title, banner_text)
        cv2.imshow(window_name, display_img)

        key = cv2.waitKey(30 if not paused else 50) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == 32:
            paused = not paused
        elif ord("1") <= key <= ord("8"):
            current_step = key - ord("1")

    cap.release()
    cv2.destroyAllWindows()


def run_tuning_gui(initial_path, base_dir):
    """Mo giao dien GUI Tkinter de tune thong so va xem thay doi truc tiep tren cac buoc (anh & video)."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("GUI Tune Tham So Phat Hien Lan Duong (Anh & Video)")
    root.geometry("1380x840")
    root.minsize(1050, 700)

    state = {
        "image_path": initial_path,
        "frame": None,
        "is_video": False,
        "cap": None,
        "total_frames": 0,
        "fps": 30.0,
        "frame_idx": 0,
        "is_playing": False,
        "video_job": None,
        "loop_var": tk.IntVar(value=1),
        "frame_var": tk.IntVar(value=0),
        "syncing_scrubber": False,
        "steps": [],
        "metrics": None,
        "photos": [],
        "render_job": None,
        "view_mode": tk.StringVar(value="grid"),  # 'grid' (B3..B8), 'single' (1 buoc), hoac 'chart' (Bieu do)
        "single_step": tk.IntVar(value=7),        # 0-based index (mac dinh Buoc 8)
        "weighted_avg": tk.IntVar(value=DEFAULT_PARAMS["weighted_avg"]),
        "preset_var": tk.StringVar(value="Mac dinh (Code goc)"),
        "image_var": tk.StringVar(value=os.path.basename(initial_path)),
    }

    slider_vars = {
        key: tk.IntVar(value=DEFAULT_PARAMS[key])
        for key in DEFAULT_PARAMS
        if key != "weighted_avg"
    }

    # --- Layout chinh: Left Control Panel + Right Display Panel ---
    main_pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
    main_pane.pack(fill=tk.BOTH, expand=True)

    left_outer = ttk.Frame(main_pane, width=370)
    right_frame = ttk.Frame(main_pane)
    main_pane.add(left_outer, weight=0)
    main_pane.add(right_frame, weight=1)

    # Scrollable sidebar ben trai
    ctrl_canvas = tk.Canvas(left_outer, width=355, highlightthickness=0)
    ctrl_scroll = ttk.Scrollbar(left_outer, orient=tk.VERTICAL, command=ctrl_canvas.yview)
    ctrl_frame = ttk.Frame(ctrl_canvas, padding=10)

    ctrl_frame.bind(
        "<Configure>",
        lambda e: ctrl_canvas.configure(scrollregion=ctrl_canvas.bbox("all")),
    )
    ctrl_canvas.create_window((0, 0), window=ctrl_frame, anchor="nw")
    ctrl_canvas.configure(yscrollcommand=ctrl_scroll.set)
    ctrl_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    ctrl_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _on_mousewheel(event):
        ctrl_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    ctrl_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    # --- Phan chon anh/video & Preset ---
    img_box = ttk.LabelFrame(ctrl_frame, text="Chon Anh / Video & Preset", padding=8)
    img_box.pack(fill=tk.X, pady=(0, 8))

    picture_paths = list_picture_media(base_dir)
    picture_map = {os.path.basename(p): p for p in picture_paths}
    if os.path.basename(initial_path) not in picture_map:
        picture_map[os.path.basename(initial_path)] = initial_path

    ttk.Label(img_box, text="File trong Picture/:").pack(anchor="w")
    img_row = ttk.Frame(img_box)
    img_row.pack(fill=tk.X, pady=(2, 6))
    img_combo = ttk.Combobox(
        img_row,
        textvariable=state["image_var"],
        values=list(picture_map.keys()),
        state="readonly",
    )
    img_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def stop_video_playback():
        state["is_playing"] = False
        if state["video_job"] is not None:
            root.after_cancel(state["video_job"])
            state["video_job"] = None

    def release_video_cap():
        stop_video_playback()
        if state["cap"] is not None:
            state["cap"].release()
            state["cap"] = None

    def load_new_media(path):
        release_video_cap()
        if is_video_file(path):
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                messagebox.showerror("Loi mo video", f"Khong mo duoc video:\n{path}")
                return
            ok, frm = cap.read()
            if not ok or frm is None:
                cap.release()
                messagebox.showerror("Loi doc video", f"Khong doc duoc frame dau tien:\n{path}")
                return
            state["cap"] = cap
            state["is_video"] = True
            state["total_frames"] = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            state["fps"] = fps if 1.0 <= fps <= 120.0 else 30.0
            state["frame_idx"] = 0
            state["frame"] = frm
        else:
            frm = load_image_unicode(path)
            if frm is None:
                messagebox.showerror("Loi doc anh", f"Khong doc duoc file:\n{path}")
                return
            state["is_video"] = False
            state["total_frames"] = 0
            state["frame_idx"] = 0
            state["frame"] = frm

        state["image_path"] = path
        name = os.path.basename(path)
        picture_map[name] = path
        img_combo["values"] = list(picture_map.keys())
        state["image_var"].set(name)
        update_video_bar_ui()
        execute_render()
        if state["is_video"]:
            start_video_playback()

    def on_select_combo(_event=None):
        name = state["image_var"].get()
        if name in picture_map:
            load_new_media(picture_map[name])

    def browse_media():
        chosen = filedialog.askopenfilename(
            title="Chon anh hoac video kiem thu",
            initialdir=os.path.join(base_dir, "Picture"),
            filetypes=[
                ("Anh & Video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            load_new_media(chosen)

    img_combo.bind("<<ComboboxSelected>>", on_select_combo)
    ttk.Button(img_row, text="Chon file...", command=browse_media, width=10).pack(side=tk.LEFT, padx=(6, 0))

    ttk.Label(img_box, text="Bo tham so mau (Preset):").pack(anchor="w")
    preset_combo = ttk.Combobox(
        img_box,
        textvariable=state["preset_var"],
        values=list(PRESETS.keys()),
        state="readonly",
    )
    preset_combo.pack(fill=tk.X, pady=(2, 0))

    def apply_preset(preset_name):
        preset = PRESETS.get(preset_name)
        if not preset:
            return
        for k, v in preset.items():
            if k == "weighted_avg":
                state["weighted_avg"].set(v)
            elif k in slider_vars:
                slider_vars[k].set(v)
        schedule_render()

    preset_combo.bind("<<ComboboxSelected>>", lambda _e: apply_preset(state["preset_var"].get()))

    # --- Ham tao slider co nhan gia tri ---
    def add_slider(parent, label, key, frm, to, step=1, fmt=str):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        top = ttk.Frame(row)
        top.pack(fill=tk.X)
        ttk.Label(top, text=label).pack(side=tk.LEFT)
        val_lbl = ttk.Label(top, text=fmt(slider_vars[key].get()), foreground="#0055aa")
        val_lbl.pack(side=tk.RIGHT)

        def on_slide(val_str):
            val = int(float(val_str))
            if step > 1:
                # Lam tron theo step (vd ksize le: 1, 3, 5...)
                val = frm + round((val - frm) / step) * step
                val = max(frm, min(to, val))
                if slider_vars[key].get() != val:
                    slider_vars[key].set(val)
            val_lbl.config(text=fmt(val))
            schedule_render()

        scale = ttk.Scale(
            row,
            from_=frm,
            to=to,
            orient=tk.HORIZONTAL,
            variable=slider_vars[key],
            command=on_slide,
        )
        scale.pack(fill=tk.X)

        def sync_label(*_args):
            val_lbl.config(text=fmt(slider_vars[key].get()))

        slider_vars[key].trace_add("write", sync_label)

    # Nhom 1: Gaussian Blur
    g1 = ttk.LabelFrame(ctrl_frame, text="1. Gaussian Blur (Buoc 3)", padding=8)
    g1.pack(fill=tk.X, pady=(0, 8))
    add_slider(g1, "Kernel size (so le)", "blur_ksize", 1, 15, step=2, fmt=lambda v: f"{v}x{v}")

    # Nhom 2: Canny Edge
    g2 = ttk.LabelFrame(ctrl_frame, text="2. Canny Edge (Buoc 4)", padding=8)
    g2.pack(fill=tk.X, pady=(0, 8))
    add_slider(g2, "threshold1 (nguong duoi)", "canny_th1", 0, 250)
    add_slider(g2, "threshold2 (nguong tren)", "canny_th2", 10, 400)

    # Nhom 3: ROI Hinh thang
    g3 = ttk.LabelFrame(ctrl_frame, text="3. ROI Hinh Thang % (Buoc 5)", padding=8)
    g3.pack(fill=tk.X, pady=(0, 8))
    add_slider(g3, "y_top (do cao dinh)", "roi_y_top", 25, 90, fmt=lambda v: f"{v/100:.2f}")
    add_slider(g3, "x_top_left", "roi_x_top_l", 0, 80, fmt=lambda v: f"{v/100:.2f}")
    add_slider(g3, "x_top_right", "roi_x_top_r", 20, 100, fmt=lambda v: f"{v/100:.2f}")
    add_slider(g3, "x_bottom_left", "roi_x_bot_l", 0, 60, fmt=lambda v: f"{v/100:.2f}")
    add_slider(g3, "x_bottom_right", "roi_x_bot_r", 40, 100, fmt=lambda v: f"{v/100:.2f}")

    # Nhom 4: HoughLinesP
    g4 = ttk.LabelFrame(ctrl_frame, text="4. HoughLinesP (Buoc 6)", padding=8)
    g4.pack(fill=tk.X, pady=(0, 8))
    add_slider(g4, "threshold (bau phieu)", "hough_thresh", 5, 150)
    add_slider(g4, "minLineLength (px)", "hough_min_len", 5, 200)
    add_slider(g4, "maxLineGap (px)", "hough_max_gap", 0, 250)

    # Nhom 5: Loc Slope & Gom lan
    g5 = ttk.LabelFrame(ctrl_frame, text="5. Loc & Gom Lan (Buoc 7-8)", padding=8)
    g5.pack(fill=tk.X, pady=(0, 8))
    add_slider(g5, "|slope| min (bo ngang)", "slope_min", 0, 150, fmt=lambda v: f"{v/100:.2f}")
    add_slider(g5, "|slope| max (bo dung)", "slope_max", 50, 1000, fmt=lambda v: f"{v/100:.2f}")
    ttk.Checkbutton(
        g5,
        text="Trung binh co trong so theo chieu dai doan",
        variable=state["weighted_avg"],
        command=lambda: schedule_render(),
    ).pack(anchor="w", pady=(4, 0))

    # --- Nut chuc nang ---
    btn_box = ttk.Frame(ctrl_frame)
    btn_box.pack(fill=tk.X, pady=(0, 10))

    def get_current_params():
        params = {k: v.get() for k, v in slider_vars.items()}
        params["weighted_avg"] = state["weighted_avg"].get()
        return params

    def reset_defaults():
        state["preset_var"].set("Mac dinh (Code goc)")
        apply_preset("Mac dinh (Code goc)")

    def print_params_to_terminal():
        p = get_current_params()
        print("\n" + "=" * 60)
        print(f"THONG SO HIEN TAI CHO ANH: {os.path.basename(state['image_path'])}")
        print(f"  blur_ksize    = {p['blur_ksize']}")
        print(f"  canny         = ({p['canny_th1']}, {max(p['canny_th1'], p['canny_th2'])})")
        print(
            f"  roi_polygon   = y_top={p['roi_y_top']/100:.2f}, "
            f"top=({p['roi_x_top_l']/100:.2f}, {p['roi_x_top_r']/100:.2f}), "
            f"bot=({p['roi_x_bot_l']/100:.2f}, {p['roi_x_bot_r']/100:.2f})"
        )
        print(
            f"  HoughLinesP   = threshold={p['hough_thresh']}, "
            f"minLineLength={p['hough_min_len']}, maxLineGap={p['hough_max_gap']}"
        )
        print(
            f"  slope_filter  = [{p['slope_min']/100:.2f}, {p['slope_max']/100:.2f}], "
            f"weighted_avg={bool(p['weighted_avg'])}"
        )
        print("=" * 60)

    def save_result_image():
        if not state["steps"]:
            return
        out_dir = os.path.join(base_dir, "Result_picture")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(state["image_path"]))[0]
        suffix = f"_f{state['frame_idx'] + 1}_tuned.jpg" if state["is_video"] else "_tuned.jpg"
        out_path = os.path.join(out_dir, f"{stem}{suffix}")
        step8_img = state["steps"][7][0]
        ok, buf = cv2.imencode(".jpg", step8_img)
        if ok:
            buf.tofile(out_path)
            messagebox.showinfo("Da luu", f"Da luu anh ket qua (Buoc 8) tai:\n{out_path}")

    def save_full_report():
        if not state["steps"] or state["metrics"] is None:
            return
        out_dir = os.path.join(base_dir, "Result_picture")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(state["image_path"]))[0]
        suffix = f"_f{state['frame_idx'] + 1}_report.png" if state["is_video"] else "_report.png"
        out_path = os.path.join(out_dir, f"{stem}{suffix}")
        report_img = build_full_report_image(
            state["steps"], state["metrics"], media_name=os.path.basename(state["image_path"])
        )
        ok, buf = cv2.imencode(".png", report_img)
        if ok:
            buf.tofile(out_path)
            messagebox.showinfo("Da luu bao cao", f"Da xuat bao cao + 14 thong so + 2 bieu do tai:\n{out_path}")

    ttk.Button(btn_box, text="Reset", command=reset_defaults).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
    ttk.Button(btn_box, text="In", command=print_params_to_terminal, width=5).pack(side=tk.LEFT, padx=2)
    ttk.Button(btn_box, text="Luu B8", command=save_result_image).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
    ttk.Button(btn_box, text="Xuat Bao Cao", command=save_full_report).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

    # --- Khu vuc hien thi ben phai ---
    top_bar = ttk.Frame(right_frame, padding=(10, 8))
    top_bar.pack(fill=tk.X)

    ttk.Label(top_bar, text="Che do xem:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 8))
    ttk.Radiobutton(
        top_bar,
        text="Luoi (B3->B8)",
        variable=state["view_mode"],
        value="grid",
        command=lambda: redraw_display(),
    ).pack(side=tk.LEFT, padx=(0, 8))
    ttk.Radiobutton(
        top_bar,
        text="Bieu do",
        variable=state["view_mode"],
        value="chart",
        command=lambda: redraw_display(),
    ).pack(side=tk.LEFT, padx=(0, 8))
    ttk.Radiobutton(
        top_bar,
        text="1 buoc:",
        variable=state["view_mode"],
        value="single",
        command=lambda: redraw_display(),
    ).pack(side=tk.LEFT, padx=(0, 4))

    def select_single_step(idx):
        state["view_mode"].set("single")
        state["single_step"].set(idx)
        redraw_display()

    for idx in range(8):
        ttk.Button(
            top_bar,
            text=f"B{idx + 1}",
            width=3,
            command=lambda i=idx: select_single_step(i),
        ).pack(side=tk.LEFT, padx=2)

    # --- Thanh dieu khien Video (chi hien khi mo file video) ---
    video_bar = ttk.Frame(right_frame, padding=(10, 0, 10, 6))
    play_btn_text = tk.StringVar(value="Tam dung")
    frame_info_text = tk.StringVar(value="Frame: 0 / 0")

    def toggle_play():
        if not state["is_video"]:
            return
        if state["is_playing"]:
            stop_video_playback()
            play_btn_text.set("Phat")
        else:
            start_video_playback()

    def seek_video(val_str):
        if state["syncing_scrubber"] or not state["is_video"] or state["cap"] is None:
            return
        target_idx = max(0, min(state["total_frames"] - 1, int(float(val_str))))
        state["cap"].set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frm = state["cap"].read()
        if ok and frm is not None:
            state["frame_idx"] = target_idx
            state["frame"] = frm
            frame_info_text.set(f"Frame: {target_idx + 1} / {state['total_frames']}")
            schedule_render()

    play_btn = ttk.Button(video_bar, textvariable=play_btn_text, width=10, command=toggle_play)
    play_btn.pack(side=tk.LEFT, padx=(0, 6))
    frame_scale = ttk.Scale(
        video_bar,
        from_=0,
        to=100,
        orient=tk.HORIZONTAL,
        variable=state["frame_var"],
        command=seek_video,
    )
    frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
    ttk.Label(video_bar, textvariable=frame_info_text, width=18).pack(side=tk.LEFT)
    ttk.Checkbutton(video_bar, text="Lap lai", variable=state["loop_var"]).pack(side=tk.LEFT, padx=(6, 0))

    def update_video_bar_ui():
        if state["is_video"]:
            video_bar.pack(fill=tk.X, before=display_container)
            frame_scale.configure(to=max(1, state["total_frames"] - 1))
            state["syncing_scrubber"] = True
            state["frame_var"].set(state["frame_idx"])
            state["syncing_scrubber"] = False
            frame_info_text.set(f"Frame: {state['frame_idx'] + 1} / {state['total_frames']}")
            play_btn_text.set("Tam dung" if state["is_playing"] else "Phat")
        else:
            video_bar.pack_forget()

    def step_video():
        state["video_job"] = None
        if not state["is_playing"] or state["cap"] is None:
            return
        ok, frm = state["cap"].read()
        if not ok or frm is None:
            if state["loop_var"].get():
                state["cap"].set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frm = state["cap"].read()
                state["frame_idx"] = 0
            if not ok or frm is None:
                stop_video_playback()
                play_btn_text.set("Phat")
                return
        else:
            state["frame_idx"] = int(state["cap"].get(cv2.CAP_PROP_POS_FRAMES)) - 1

        state["frame"] = frm
        state["syncing_scrubber"] = True
        state["frame_var"].set(state["frame_idx"])
        state["syncing_scrubber"] = False
        frame_info_text.set(f"Frame: {state['frame_idx'] + 1} / {state['total_frames']}")
        execute_render()
        if state["is_playing"]:
            delay_ms = max(15, int(1000 / state["fps"]))
            state["video_job"] = root.after(delay_ms, step_video)

    def start_video_playback():
        if not state["is_video"] or state["cap"] is None:
            return
        stop_video_playback()
        state["is_playing"] = True
        play_btn_text.set("Tam dung")
        delay_ms = max(15, int(1000 / state["fps"]))
        state["video_job"] = root.after(delay_ms, step_video)

    display_container = ttk.Frame(right_frame, padding=(10, 0, 10, 6))
    display_container.pack(fill=tk.BOTH, expand=True)

    status_var = tk.StringVar(value="")
    status_bar = ttk.Label(
        right_frame,
        textvariable=status_var,
        padding=(10, 6),
        relief=tk.SUNKEN,
        anchor="w",
    )
    status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    # Tao san cac widget cho Grid (6 buoc: B3..B8 -> index 2..7) va Single
    grid_frame = ttk.Frame(display_container)
    grid_cards = []
    for pos, step_idx in enumerate(range(2, 8)):
        r, c = divmod(pos, 3)
        grid_frame.rowconfigure(r, weight=1)
        grid_frame.columnconfigure(c, weight=1)

        card = ttk.Frame(grid_frame, relief=tk.GROOVE, padding=4)
        card.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
        title_lbl = ttk.Label(card, text=f"Buoc {step_idx + 1}", font=("Segoe UI", 9, "bold"))
        title_lbl.pack(anchor="w")
        sub_lbl = ttk.Label(card, text="", font=("Segoe UI", 8), foreground="#444444")
        sub_lbl.pack(anchor="w")
        img_lbl = ttk.Label(card, anchor="center", cursor="hand2")
        img_lbl.pack(fill=tk.BOTH, expand=True)
        img_lbl.bind("<Button-1>", lambda _e, i=step_idx: select_single_step(i))
        grid_cards.append((step_idx, title_lbl, sub_lbl, img_lbl))

    single_frame = ttk.Frame(display_container)
    single_title_lbl = ttk.Label(single_frame, text="", font=("Segoe UI", 11, "bold"))
    single_title_lbl.pack(anchor="w", pady=(2, 0))
    single_sub_lbl = ttk.Label(single_frame, text="", font=("Segoe UI", 9), foreground="#333333")
    single_sub_lbl.pack(anchor="w", pady=(0, 4))
    single_img_lbl = ttk.Label(single_frame, anchor="center", cursor="hand2")
    single_img_lbl.pack(fill=tk.BOTH, expand=True)
    single_img_lbl.bind(
        "<Button-1>",
        lambda _e: (state["view_mode"].set("grid"), redraw_display()),
    )

    def redraw_display():
        if not state["steps"]:
            return
        state["photos"].clear()
        mode = state["view_mode"].get()
        w_avail = max(400, display_container.winfo_width())
        h_avail = max(300, display_container.winfo_height())

        if mode == "grid":
            single_frame.pack_forget()
            grid_frame.pack(fill=tk.BOTH, expand=True)
            cell_w = max(160, (w_avail - 48) // 3)
            cell_h = max(120, (h_avail - 120) // 2)
            for step_idx, title_lbl, sub_lbl, img_lbl in grid_cards:
                img_raw, (title, note, _detail) = state["steps"][step_idx]
                title_lbl.config(text=f"Buoc {step_idx + 1}: {title.split('. ', 1)[-1]} (bam de phong to)")
                sub_lbl.config(text=note)
                photo = bgr_to_tk_photo(tk, img_raw, cell_w, cell_h)
                state["photos"].append(photo)
                img_lbl.config(image=photo)
            _, (_, b8_note, _) = state["steps"][7]
            status_var.set(f"File: {os.path.basename(state['image_path'])} | {b8_note} | Bam vao o bat ky de phong to.")
        elif mode == "chart":
            grid_frame.pack_forget()
            single_frame.pack(fill=tk.BOTH, expand=True)
            chart_img = render_charts_panel(
                state["metrics"], media_name=os.path.basename(state["image_path"])
            )
            single_title_lbl.config(text="Bang 14 Thong So & Bieu Do Phan Tich Ket Qua (bam de quay lai luoi)")
            single_sub_lbl.config(
                text=f"Hough={state['metrics']['total_hough']} | Trai={state['metrics']['left_count']} | "
                f"Phai={state['metrics']['right_count']} | Loai={state['metrics']['rejected_count']}"
            )
            photo = bgr_to_tk_photo(tk, chart_img, max(400, w_avail - 24), max(260, h_avail - 64))
            state["photos"].append(photo)
            single_img_lbl.config(image=photo)
            status_var.set("Bam nut 'Xuat Bao Cao' de luu thanh anh tong hop vao thu muc Result_picture/.")
        else:
            grid_frame.pack_forget()
            single_frame.pack(fill=tk.BOTH, expand=True)
            idx = state["single_step"].get()
            img_raw, (title, note, detail) = state["steps"][idx]
            single_title_lbl.config(text=f"Buoc {idx + 1}/8: {title}  (bam vao anh de quay lai luoi)")
            single_sub_lbl.config(text=note)
            photo = bgr_to_tk_photo(tk, img_raw, max(300, w_avail - 24), max(240, h_avail - 64))
            state["photos"].append(photo)
            single_img_lbl.config(image=photo)
            status_var.set(detail.replace("\n", " | "))

    def execute_render():
        state["render_job"] = None
        if state["frame"] is None:
            return
        state["steps"], state["metrics"] = compute_pipeline_with_metrics(
            state["frame"], get_current_params()
        )
        redraw_display()

    def schedule_render():
        if state["render_job"] is not None:
            root.after_cancel(state["render_job"])
        state["render_job"] = root.after(20, execute_render)

    resize_job = {"id": None}

    def on_container_resize(_event):
        if resize_job["id"] is not None:
            root.after_cancel(resize_job["id"])
        resize_job["id"] = root.after(60, redraw_display)

    def on_close():
        release_video_cap()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    display_container.bind("<Configure>", on_container_resize)
    root.update_idletasks()
    load_new_media(initial_path)
    root.mainloop()


def run_cv2_media(path):
    """Mo anh (tung buoc) hoac video (phat truc tiep) bang OpenCV."""
    if is_video_file(path):
        run_video_cv2(path)
        return
    frame = load_image_unicode(path)
    if frame is None:
        print(f"Khong the doc duoc anh tu duong dan: '{path}'")
        return
    run_step_by_step_cv2(frame)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    args = sys.argv[1:]
    force_gui = "--gui" in args
    force_step = "--step" in args
    file_args = [a for a in args if not a.startswith("--")]

    if file_args:
        path = resolve_image_path(file_args[0], base_dir)
    else:
        path = choose_image_from_terminal(base_dir)
        if path is None:
            return

    if not os.path.isfile(path):
        print(f"Khong tim thay file: '{path}'")
        return

    if force_step:
        run_cv2_media(path)
        return

    if force_gui or not file_args:
        if not force_gui:
            try:
                mode = input(
                    "Chon che do: [1] GUI Tune tham so truc quan (Mac dinh) "
                    "| [2] Xem bang cua so OpenCV: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nDa huy.")
                return
            if mode == "2":
                run_cv2_media(path)
                return
        run_tuning_gui(path, base_dir)
        return

    # Truong hop truyen duong dan ma khong co --gui/--step: mac dinh mo GUI tune
    run_tuning_gui(path, base_dir)


if __name__ == "__main__":
    main()
