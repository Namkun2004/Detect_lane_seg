# HƯỚNG DẪN SỬ DỤNG CHƯƠNG TRÌNH KIỂM THỬ & TRỰC QUAN HÓA LÀN ĐƯỜNG

Tài liệu này hướng dẫn chi tiết cách vận hành 2 công cụ cốt lõi trong đồ án:
1. **Kiểm thử mô hình AI (YOLO Segmentation):** `YOLO/test_yolo_seg.py`
2. **Trực quan hóa thuật toán Xử lý ảnh & Tinh chỉnh tham số (GUI Tuning):** `demo_cac_buoc.py`

---

## MỤC LỤC
1. [Chuẩn Bị Môi Trường Chạy](#1-chuẩn-bị-môi-trường-chạy)
2. [Phần 1: Kiểm Thử Mô Hình YOLO (`test_yolo_seg.py`)](#2-phần-1-kiểm-thử-mô-hình-yolo-test_yolo_segpy)
   - [Mục đích & Giao diện](#mục-đích--giao-diện)
   - [Các câu lệnh khởi chạy](#các-câu-lệnh-khởi-chạy)
   - [Bảng phím tắt điều khiển](#bảng-phím-tắt-điều-khiển)
3. [Phần 2: Trực Quan Hóa Xử Lý Ảnh Thuần (`demo_cac_buoc.py`)](#3-phần-2-trực-quan-hóa-xử-lý-ảnh-thuần-demo_cac_buocpy)
   - [Quy trình 8 bước xử lý ảnh](#quy-trình-8-bước-xử-lý-ảnh)
   - [Chế độ 1: Trực quan hóa từng bước (`--step`)](#chế-độ-1-trực-quan-hóa-từng-bước---step)
   - [Chế độ 2: Tinh chỉnh tham số thời gian thực (`--gui`)](#chế-độ-2-tinh-chỉnh-tham-số-thời-gian-thực---gui)
   - [Ý nghĩa các thanh trượt Trackbar](#ý-nghĩa-các-thanh-trượt-trackbar)
4. [Mẹo Trích Xuất Ảnh & Video Báo Cáo Đồ Án](#4-mẹo-trích-xuất-ảnh--video-báo-cáo-đồ-án)

---

## 1. Chuẩn Bị Môi Trường Chạy

Mở cửa sổ **Terminal** (PowerShell hoặc Command Prompt trong VS Code) tại thư mục gốc của dự án:
`D:\Tài liệu bt UTC2\xulyanh_detect_lane`

Khuyến nghị sử dụng đúng môi trường ảo Python của dự án:
```powershell
# Kích hoạt môi trường ảo (nếu dùng PowerShell)
.venv\Scripts\Activate.ps1

# Hoặc gọi trực tiếp Python trong .venv:
.venv\Scripts\python.exe <tên_file.py>
```

---

## 2. Phần 1: Kiểm Thử Mô Hình YOLO (`test_yolo_seg.py`)

### Mục đích & Giao diện
Script này sử dụng mạng học sâu **YOLOv8 Segmentation (`best.pt`)** để phân đoạn vạch kẻ làn đường theo thời gian thực.
* **Nửa bên trái:** Lớp phủ đa giác màu xanh neon đè lên vạch đường thực tế + **Tô vùng hành lang màu xanh lá cây ở giữa** 2 làn xe chạy (Lane Corridor).
* **Nửa bên phải:** Mặt nạ nhị phân thuần túy (**Pure Binary Mask** - trắng đen) phục vụ cho các thuật toán điều hướng xe tự hành.
* **Thanh thông tin bên dưới:** Hiển thị thời gian suy luận (Inference ms), tốc độ khung hình (FPS), số lượng vạch bắt được và tổng số pixel vạch.

```mermaid
flowchart LR
    A["Video / Ảnh đầu vào"] --> B["YOLOv8-Seg (best.pt)"]
    B --> C["Nửa trái: Overlay + Tô vạch xanh ở giữa"]
    B --> D["Nửa phải: Binary Mask trắng đen"]
    C & D --> E["Thanh đo FPS & Thông số thời gian thực"]
```

### Các câu lệnh khởi chạy

```powershell
# 1. Chạy trên video xulyanh_label.mp4:
python YOLO/test_yolo_seg.py Picture/xulyanh_label.mp4

# 2. Chạy trên video xulyanh2.mp4:
python YOLO/test_yolo_seg.py Picture/xulyanh2.mp4

# 3. Chạy trên 1 ảnh tĩnh:
python YOLO/test_yolo_seg.py Picture/lane.png

# 4. Tự động hiển thị menu số để bạn bấm chọn file trong Picture/:
python YOLO/test_yolo_seg.py

# 5. Chỉ định file trọng số khác (nếu có):
python YOLO/test_yolo_seg.py Picture/xulyanh_label.mp4 --model best.pt
```

### Bảng phím tắt điều khiển
| Phím tắt | Chức năng |
| :--- | :--- |
| **`Phím cách (Space)`** | Tạm dừng video để soi kỹ vạch kẻ / Tiếp tục phát. |
| **`S` hoặc `s`** | Chụp và lưu ảnh khung hình hiện tại vào thư mục `Result_picture/yolo_test/`. |
| **`Q` hoặc `Esc`** | Thoát chương trình. |

---

## 3. Phần 2: Trực Quan Hóa Xử Lý Ảnh Thuần (`demo_cac_buoc.py`)

### Quy trình 8 bước xử lý ảnh
File `demo_cac_buoc.py` mô phỏng thuật toán thị giác máy tính truyền thống (không dùng AI) qua 8 bước tuần tự:

```mermaid
flowchart TD
    1["Bước 1: Ảnh gốc (Original RGB)"] --> 2["Bước 2: Chuyển mức xám (Grayscale)"]
    2 --> 3["Bước 3: Lọc nhiễu Gaussian (Blur)"]
    3 --> 4["Bước 4: Phát hiện cạnh biên (Canny Edges)"]
    4 --> 5["Bước 5: Cắt vùng quan tâm (ROI Masking)"]
    5 --> 6["Bước 6: Dò tìm đoạn thẳng (HoughLinesP)"]
    6 --> 7["Bước 7: Phân nhóm làn trái / phải (Extrapolation)"]
    7 --> 8["Bước 8: Tô màu làn xe chạy hoàn thiện"]
```

---

### Chế độ 1: Trực quan hóa từng bước (`--step`)
Dành cho việc **học tập, báo cáo và chụp ảnh minh họa từng bước xử lý**:
```powershell
# Chạy xem từng bước trên video xulyanh_label.mp4:
python demo_cac_buoc.py Picture/xulyanh_label.mp4 --step

# Chạy trên ảnh tĩnh:
python demo_cac_buoc.py Picture/d3.jpg --step
```
* **Cách xem:** Một cửa sổ lớn sẽ mở ra hiển thị đồng thời lưới 8 khung hình tương ứng với 8 bước xử lý ảnh ở trên.
* **Phím bấm:** Nhấn `Space` để tạm dừng/phát, `s` để lưu ảnh lưới 8 bước, `q` để thoát.

---

### Chế độ 2: Tinh chỉnh tham số thời gian thực (`--gui`)
Mở bảng điều khiển tương tác có các thanh trượt (**Trackbars**) để bạn kéo chỉnh thông số bộ lọc trực tiếp trong lúc video đang chạy:
```powershell
# Chạy tinh chỉnh tham số trên video:
python demo_cac_buoc.py Picture/xulyanh_label.mp4 --gui
```

### Ý nghĩa các thanh trượt Trackbar
| Tên Trackbar | Phạm vi | Ý nghĩa & Kinh nghiệm tinh chỉnh |
| :--- | :--- | :--- |
| **`Blur Kernel`** | 1 - 15 (lẻ) | Kích thước bộ lọc làm mờ. Tăng lên nếu ảnh bị nhiễu hạt/mặt đường gồ ghề. |
| **`Canny Thresh 1`** | 10 - 250 | Ngưỡng cạnh dưới. Giảm xuống nếu vạch kẻ bị mờ hoặc đứt đoạn. |
| **`Canny Thresh 2`** | 20 - 400 | Ngưỡng cạnh trên. Thường đặt gấp 2 đến 3 lần Thresh 1. |
| **`ROI Top Y (%)`** | 40 - 80 | Đỉnh vùng quan tâm hình thang (thường ở khoảng 55-65% chiều cao ảnh để bỏ bầu trời). |
| **`ROI Top L / R (%)`**| 20 - 80 | Độ mở mép trên của vùng hình thang phía trước xe. |
| **`Hough Thresh`** | 10 - 150 | Số điểm bầu chọn tối thiểu để công nhận 1 đường thẳng. Vạch mờ nên giảm xuống 20-30. |
| **`Hough Min Len`** | 10 - 200 | Độ dài tối thiểu của đoạn thẳng vạch kẻ (pixels). |
| **`Hough Max Gap`** | 5 - 150 | Khoảng cách trống tối đa để nối 2 nét đứt thành 1 đường liền mạch. |

### Các phím tắt trong chế độ GUI
* **`P` hoặc `p`**: Mở danh sách **Preset có sẵn** (Cấu hình đường thẳng, đường cua, hầm tối...).
* **`R` hoặc `r`**: Đặt lại toàn bộ thanh trượt về giá trị mặc định ban đầu.
* **`S` hoặc `s`**: Chụp lại ảnh kết quả tinh chỉnh.
* **`Space`**: Tạm dừng video để kéo thanh trượt căn chỉnh.
* **`Q`**: Lưu cấu hình và thoát.

---

## 4. Mẹo Trích Xuất Ảnh & Video Báo Cáo Đồ Án

1. **Lấy ảnh minh họa chất lượng cao:**
   * Trong lúc chạy bất kỳ chế độ nào (`test_yolo_seg.py` hoặc `demo_cac_buoc.py`), khi gặp frame đẹp, chỉ cần bấm phím **`S`**.
   * Toàn bộ ảnh chụp sẽ tự động được lưu vào thư mục:
     `D:\Tài liệu bt UTC2\xulyanh_detect_lane\Result_picture\`
2. **So sánh AI (YOLO) và Xử lý ảnh truyền thống:**
   * **Xử lý ảnh truyền thống (`demo_cac_buoc.py`):** Nhẹ, chạy tốt trên CPU yếu, nhưng nhạy cảm với bóng râm/nắng gắt và góc cua ngặt.
   * **Mô hình AI (`test_yolo_seg.py`):** Bắt vạch cực kỳ thông minh, không sợ bóng cây, phân biệt tốt vạch vàng liền nét và vạch trắng đứt nét.
