"""
CHUONG TRINH XEM TRUC QUAN (VISUALIZE) KET QUA GAN NHAN TU DONG
================================================================================
Phim tat:
    - [D] hoac [Mui ten Phai] : Xem anh tiep theo
    - [A] hoac [Mui ten Trai] : Quay lai anh truoc
    - [Space]                 : Tu dong phat slideshow / Tam dung
    - [Q] hoac [Esc]          : Thoat chuong trinh
================================================================================
"""
import os
import sys
import cv2
import numpy as np


def load_image_unicode(path):
    """Doc anh ho tro duong dan tieng Viet / Unicode tren Windows (tranh loi cv2.imread)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Loi doc file {path}: {e}")
        return None


def resolve_project_root():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "Label", "Visualized"),
        os.path.join(os.getcwd(), "Label", "Visualized"),
        os.path.join(script_dir, "Label_auto", "Visualized"),
        os.path.join(os.getcwd(), "Label_auto", "Visualized"),
    ]
    for c in candidates:
        if os.path.isdir(c) and len(os.listdir(c)) > 0:
            return c
    return os.path.join(script_dir, "Label", "Visualized")


def main():
    vis_dir = resolve_project_root()
    if not os.path.isdir(vis_dir):
        print(f"Khong tim thay thu muc: {vis_dir}")
        return

    images = sorted([f for f in os.listdir(vis_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
    if not images:
        print(f"Chua co anh preview nao trong thu muc: {vis_dir}")
        return

    win_name = "Label Visualizer - [A]/[D]: Next/Prev | [Space]: Auto Play | [Q]: Quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    idx = 0
    auto_play = False

    # Neu user truyen so frame muon xem (vi du: python view_labels.py 150)
    if len(sys.argv) > 1:
        target = sys.argv[1]
        for i, name in enumerate(images):
            if target in name:
                idx = i
                break

    while True:
        img_name = images[idx]
        img_path = os.path.join(vis_dir, img_name)
        img = load_image_unicode(img_path)

        if img is not None:
            display = img.copy()
            h, w = display.shape[:2]

            # Ve banner thong tin goc tren
            cv2.rectangle(display, (15, 15), (650, 75), (20, 20, 20), -1)
            cv2.rectangle(display, (15, 15), (650, 75), (0, 255, 120), 2)

            status_text = f"[{idx+1}/{len(images)}] {img_name}"
            help_text = "Phim: [A] Lui | [D] Tien | [Space] Chay lien tuc | [Q] Thoat"
            cv2.putText(display, status_text, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display, help_text, (25, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA)

            cv2.imshow(win_name, display)

        delay = 100 if auto_play else 0
        key = cv2.waitKey(delay) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('d'), ord('D'), 83, 3):  # Phím D hoặc mũi tên phải
            idx = (idx + 1) % len(images)
        elif key in (ord('a'), ord('A'), 81, 2):  # Phím A hoặc mũi tên trái
            idx = (idx - 1 + len(images)) % len(images)
        elif key == ord(' '):
            auto_play = not auto_play
        elif auto_play:
            idx = (idx + 1) % len(images)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
