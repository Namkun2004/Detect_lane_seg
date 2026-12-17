# Bài 03: Phát hiện tờ tiền Việt Nam (Roboflow & Custom Faster R-CNN)

Tài liệu tham khảo chính: **Bai_thuc_hanh_03_2_Thi_giac_may.pdf**

## 1. Tổng quan các bước của bài toán

1. **Xác định bài toán**: Phát hiện đối tượng. Đầu vào là ảnh, đầu ra là hộp bao (bounding box) dạng $(x1, y1, x2, y2)$, mệnh giá và độ tin cậy.
2. **Thu thập ảnh**: Chụp các tờ tiền nhiều mệnh giá, dưới các góc nhìn, ánh sáng và phông nền khác nhau.
3. **Gán nhãn (Roboflow)**: Vẽ bounding box quanh từng tờ tiền và gắn nhãn lớp (mệnh giá).
4. **Chia và xuất dữ liệu**: Chia tập Train/Valid/Test (thường là tỉ lệ $70/20/10$), tăng cường dữ liệu và xuất dưới định dạng YOLO (file ảnh, TXT, data.yaml).
5. **Nạp dữ liệu (Colab)**: Tải file ZIP lên, giải nén, đọc nhãn và tạo `Dataset`, `DataLoader` bằng PyTorch.
6. **Xây dựng và huấn luyện**: Tự xây dựng mạng Backbone CNN, tích hợp vào Faster R-CNN. Huấn luyện qua các epoch và lưu mô hình tốt nhất.
7. **Kiểm tra và dùng thử**: Đánh giá mAP trên tập test, upload ảnh mới để dự đoán.

---

## 2. Chuẩn bị dữ liệu với Roboflow

* **Tạo Project & Upload ảnh**: Chọn loại Object Detection. Upload đa dạng ảnh để các lớp cân bằng. Ảnh nền không có tiền vẫn dùng được (nhãn là file TXT rỗng).
* **Tiền xử lý (Preprocessing)**: Thống nhất kích thước ảnh (Resize).
* **Tăng cường (Augmentation)**: Xoay, đổi độ sáng, thêm nhiễu (chỉ áp dụng cho tập Train).
* **Xuất dữ liệu**: Chọn định dạng YOLO. File nhãn TXT sẽ chứa các dòng có định dạng: `class xc yc w h` (tọa độ được chuẩn hóa $0-1$).

---

## 3. Kiến trúc mô hình (Custom Faster R-CNN)

Mô hình trong bài được xây dựng dựa trên kiến trúc **Faster R-CNN**, bao gồm các thành phần:

* **Backbone (`MoneyBackbone`)**: Tự xây dựng từ đầu (không dùng pretrained). Gồm 4 khối tích chập: `Conv2d` ($3 \times 3$, padding = 1), `GroupNorm`, `ReLU`, và `MaxPool2d` ($2 \times 2$). Đầu ra có `out_channels = 128`.
* **Anchor Generator**: Sinh các hộp mẫu (anchor) tại mọi vị trí của feature map. Cấu hình $5$ cỡ $\times$ $5$ tỉ lệ (aspect ratios từ $0.33$ đến $3.0$) = 25 anchors mỗi vị trí.
* **RPN (Region Proposal Network)**: Dự đoán xem anchor có chứa vật thể không (Objectness) và tinh chỉnh tọa độ anchor (Box Regression) để tạo ra các RoI (Region of Interest).
* **RoIAlign**: Chuyển các vùng RoI (kích thước bất kỳ) về lưới cố định (ví dụ $7 \times 7$) bằng phép nội suy song tuyến tính, khắc phục sai số của RoI Pooling cũ.
* **Đầu dự đoán**: Phân loại mệnh giá (số lớp + 1 lớp nền) và tinh chỉnh hộp bao lần cuối.

---

## 4. Xử lý dữ liệu và Huấn luyện trên Colab

* **Dataset (`MoneyDataset`)**: Kế thừa từ `torch.utils.data.Dataset`. Hàm `__getitem__` đọc ảnh, đổi sang RGB, lật ngang ngẫu nhiên (augment) và chuẩn bị target (boxes, labels). Chuyển tọa độ YOLO từ $xc, yc, w, h$ sang $(x1, y1, x2, y2)$ theo pixel thực.
* **DataLoader**: Sử dụng hàm `collate_fn = tuple(zip(*batch))` để gom các ảnh có số lượng bounding box khác nhau. Không xáo trộn (shuffle) cho tập Valid/Test.
* **Tối ưu hóa**: Dùng optimizer `AdamW` (learning rate = $0.0003$, weight decay = $0.0001$) và `StepLR` (giảm LR sau mỗi 10 epochs).
* **Vòng lặp huấn luyện**: Đưa ảnh/nhãn lên GPU, tính các hàm loss (RPN và Box Reg/Cls), gọi `loss.backward()`, và lưu checkpoint khi chỉ số `mAP` cải thiện.

---

## 5. Các thang đo đánh giá (Metrics)

* **IoU (Intersection over Union)**: Diện tích phần giao chia cho diện tích phần hợp của 2 hộp. Dùng để xác định anchor dương/âm và loại hộp trùng (NMS).
* **Precision**: Số dự đoán đúng trên tổng số dự đoán.
* **Recall**: Số dự đoán đúng trên tổng số vật thể thực.
* **mAP@50**: Mean Average Precision với ngưỡng IoU = $0.5$. Đánh giá khả năng tìm đúng tờ tiền.
* **mAP@50:95**: Trung bình mAP ở 10 ngưỡng IoU từ $0.5$ đến $0.95$. Đòi hỏi độ chính xác cao về tọa độ hộp. Đây là chỉ số chính để chọn mô hình tốt nhất (best checkpoint).

---

## 6. Suy luận và Hiển thị kết quả

* Hàm `evaluate()`: Dùng `torchmetrics` để tính toán mAP. Cần bật `model.eval()` và `torch.inference_mode()` để tối ưu RAM.
* **Dự đoán ảnh mới**: Upload ảnh mới, đưa qua mô hình, lọc các dự đoán theo ngưỡng `CONFIDENCE` (ví dụ $\ge 0.5$).
* **Vẽ kết quả (`show_boxes`)**: Sử dụng `matplotlib` và `patches.Rectangle` để vẽ hộp màu đỏ và in tên lớp (mệnh giá) kèm độ tin cậy lên ảnh gốc.

---

## 7. Các lỗi thường gặp

* **Train rất chậm**: Quên bật GPU. Cần chuyển Runtime type sang GPU.
* **Lỗi Loss không hữu hạn (NaN)**: Do learning rate quá lớn hoặc nhãn sai. Cần giảm lr và kiểm tra dữ liệu.
* **Thiếu nhãn**: Các ảnh dùng làm nền (background) vẫn cần phải có file TXT rỗng đi kèm.
* **Mất mô hình**: Colab xóa file sau khi ngắt kết nối. Cần tải file `.pth` về máy cục bộ.