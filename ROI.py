import sys

import cv2
import numpy as np


def roi_polygon(height, width):
    """Tạo các đỉnh của vùng ROI hình thang theo kích thước ảnh."""
    return np.array([[
        (int(0.10 * width), height - 1),
        (int(0.45 * width), int(0.60 * height)),
        (int(0.55 * width), int(0.60 * height)),
        (int(0.90 * width), height - 1),
    ]], dtype=np.int32)


def create_roi_mask(image):
    height, width = image.shape[:2]
    polygon = roi_polygon(height, width)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, polygon, 255)
    return mask, polygon


def region_of_interest(image):
    """Giữ nguyên ảnh gốc bên trong ROI và làm đen vùng bên ngoài."""
    mask, _ = create_roi_mask(image)
    return cv2.bitwise_and(image, image, mask=mask)


def main():
    if len(sys.argv) != 2:
        print("Cach dung: python ROI.py <duong_dan_anh>")
        return

    path = sys.argv[1]
    try:
        image_data = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        print("Khong doc duoc anh:", path, error)
        return

    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    if image is None:
        print("Khong doc duoc anh:", path)
        return

    mask, polygon = create_roi_mask(image)
    marked_image = image.copy()
    cv2.polylines(marked_image, polygon, isClosed=True, color=(0, 0, 255), thickness=3)
    roi = region_of_interest(image)

    steps = [
        ("Buoc 1 - Anh goc", image),
        ("Buoc 2 - Da danh dau vung ROI", marked_image),
        ("Buoc 3 - Mat na ROI", mask),
        ("Buoc 4 - Ket qua ROI", roi),
    ]

    try:
        cv2.namedWindow("Qua trinh ROI", cv2.WINDOW_NORMAL)
    except cv2.error:
        print("Khong the mo cua so OpenCV. Co the ban dang chay tren may khong co GUI.")
        return

    for title, step_image in steps:
        print(f"{title}: nhan phim bat ky de tiep tuc, nhan q hoac Esc de thoat.")
        cv2.imshow("Qua trinh ROI", step_image)

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                cv2.destroyAllWindows()
                return
            if key != 255 and key != -1:
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
