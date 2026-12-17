# BÁO CÁO PHÂN TÍCH THUẬT TOÁN MẠNG SEMANTIC SEGMENTATION CNN (LaneSegNet)
## Đề tài: Nhận diện làn đường giao thông (Lane Detection)
**Mã nguồn thực thi:** [lane_seg_cnn.py](file:///d:/Tài liệu bt UTC2/xulyanh_detect_lane/lane_seg_cnn.py)  
**Tài liệu nền tảng môn học:** Bài thực hành 03 - Thị giác máy ([CNN.md](file:///d:/Tài liệu bt UTC2/xulyanh_detect_lane/CNN.md))

---

## MỤC LỤC
1. [Tổng Quan Bài Toán & Kiến Trúc Lựa Chọn](#1-tổng-quan-bài-toán--kiến-trúc-lựa-chọn)
2. [Sơ Đồ Kiến Trúc Mạng Tổng Thể (End-to-End)](#2-sơ-đồ-kiến-trúc-mạng-tổng-thể-end-to-end)
3. [Luồng 1: Xử Lý Dữ Liệu Đầu Vào (Data Pipeline & Rasterization)](#3-luồng-1-xử-lý-dữ-liệu-đầu-vào-data-pipeline--rasterization)
4. [Luồng 2: Bộ Mã Hóa Encoder (`LaneSegBackbone`)](#4-luồng-2-bộ-mã-hóa-encoder-lanesegbackbone)
5. [Luồng 3: Bộ Giải Mã Decoder & Cơ Chế Skip Connections](#5-luồng-3-bộ-giải-mã-decoder--cơ-chế-skip-connections)
6. [Luồng 4: Hàm Mất Mát Kết Hợp (`DiceBCELoss`)](#6-luồng-4-hàm-mất-mát-kết-hợp-dicebceloss)
7. [Luồng 5: Vòng Lặp Huấn Luyện & Tối Ưu Hóa Trọng Số](#7-luồng-5-vòng-lặp-huấn-luyện--tối-ưu-hóa-trọng-số)
8. [Luồng 6: Hậu Xử Lý & Ổn Định Làn Xe Chạy (`LaneCorridorTracker`)](#8-luồng-6-hậu-xử-lý--ổn-định-làn-xe-chạy-lanecorridortracker)
9. [Bộ Câu Hỏi & Đáp Án Phục Vụ Bảo Vệ Đồ Án](#9-bộ-câu-hỏi--đáp-án-phục-vụ-bảo-vệ-đồ-án)

---

## 1. TỔNG QUAN BÀI TOÁN & KIẾN TRÚC LỰA CHỌN

### 1.1. Bản chất hình học của Vạch kẻ đường
* Trong Bài thực hành 03, bài toán là **Phát hiện tờ tiền (Object Detection)**. Tờ tiền có dạng khối chữ nhật đặc ($x_1, y_1, x_2, y_2$), việc dùng hộp bao (Bounding Box) là phù hợp.
* Tuy nhiên, vạch kẻ đường giao thông có đặc thù:
  * **Hình học dải mỏng, uốn cong và xiên chéo:** Nếu đóng một khung chữ nhật bao quanh một vạch kẻ dài từ đáy ảnh lên chân trời, hơn 90% diện tích bên trong hộp là mặt đường nhựa rỗng và các phương tiện khác.
  * **Vạch kẻ đứt đoạn (Dashed lines):** Cần nhận biết chính xác từng nét vẽ pixel trên mặt đường.
* Do đó, bài toán nhận diện làn đường chuẩn mực nhất trong ngành xe tự hành là **Semantic Segmentation (Phân đoạn điểm ảnh)**: Mạng nơ-ron có nhiệm vụ phân loại từng pixel $(x, y)$ trên ảnh thành 2 lớp:
  $$P(x, y) = \begin{cases} 1 & \text{nếu là vạch kẻ đường} \\ 0 & \text{nếu là mặt đường nhựa, xe cộ, bầu trời} \end{cases}$$

### 1.2. Mối liên hệ kế thừa từ Bài thực hành 03
Mô hình `LaneSegNet` được thiết kế kế thừa trực tiếp từ khối trích xuất đặc trưng `MoneyBackbone` của Bài thực hành 03, bổ sung thêm bộ giải mã Decoder dạng U-Net để biến đổi từ bài toán **Hộp bao $\rightarrow$ Phân đoạn điểm ảnh**.

---

## 2. SƠ ĐỒ KIẾN TRÚC MẠNG TỔNG THỂ (END-TO-END)

```mermaid
flowchart TD
    subgraph INPUT ["GIAI ĐOẠN 1: ĐẦU VÀO"]
        A["Ảnh giao thông RGB<br/>Tensor (B, 3, 360, 640)"]
    end

    subgraph ENCODER ["GIAI ĐOẠN 2: BỘ MÃ HÓA (LaneSegBackbone)"]
        B1["Block 1: Conv 3x3 (32) + GroupNorm + MaxPool<br/>Feature f1: (B, 32, 180, 320)"]
        B2["Block 2: Conv 3x3 (64) + GroupNorm + MaxPool<br/>Feature f2: (B, 64, 90, 160)"]
        B3["Block 3: Conv 3x3 (128) + GroupNorm + MaxPool<br/>Feature f3: (B, 128, 45, 80)"]
        B4["Block 4: Conv 3x3 (128) + GroupNorm<br/>Feature f4: (B, 128, 45, 80)"]
        A --> B1 --> B2 --> B3 --> B4
    end

    subgraph DECODER ["GIAI ĐOẠN 3: BỘ GIẢI MÃ & SKIP CONNECTIONS"]
        D1["Up 1: ConvTranspose2d (128 -> 64)<br/>Nối với f3 (Skip 1) -> Conv (192 -> 64)<br/>Kích thước: (B, 64, 45, 80)"]
        D2["Up 2: ConvTranspose2d (64 -> 32)<br/>Nối với f2 (Skip 2) -> Conv (96 -> 32)<br/>Kích thước: (B, 32, 90, 160)"]
        D3["Up 3: ConvTranspose2d (32 -> 16)<br/>Nối với f1 (Skip 3) -> Conv (48 -> 16)<br/>Kích thước: (B, 16, 180, 320)"]
        D4["Final Up: ConvTranspose2d (16 -> 16)<br/>+ Conv 1x1 ra 1 kênh<br/>Logits: (B, 1, 360, 640)"]
        B4 --> D1
        B3 -.->|"Skip Connection 1"| D1
        D1 --> D2
        B2 -.->|"Skip Connection 2"| D2
        D2 --> D3
        B1 -.->|"Skip Connection 3"| D3
        D3 --> D4
    end

    subgraph POST ["GIAI ĐOẠN 4: HẬU XỬ LÝ & ĐIỀU HƯỚNG"]
        E["Hàm Sigmoid + Ngưỡng 0.5<br/>-> Mặt nạ nhị phân (Binary Mask)"]
        F["LaneCorridorTracker: Lọc vạch trái/phải<br/>+ Giữ làn EMA chống rung"]
        G["Tô hành lang xanh lòng đường (Ego-Lane)"]
        D4 --> E --> F --> G
    end
```

---

## 3. LUỒNG 1: XỬ LÝ DỮ LIỆU ĐẦU VÀO (DATA PIPELINE & RASTERIZATION)

### 3.1. Chuyển đổi định dạng nhãn Đa giác $\rightarrow$ Mặt nạ nhị phân
Dữ liệu nhãn từ Roboflow hoặc công cụ tự động gán nhãn được lưu dưới dạng file `.txt` đa giác chuẩn YOLO-seg:
```text
0 x1 y1 x2 y2 x3 y3 ... xn yn
```
Trong đó $x_i, y_i \in [0, 1]$ là tọa độ đỉnh đa giác đã chuẩn hóa.

Lớp `LaneDataset` thực hiện rasterization (chuyển đổi vector sang pixel):
```python
# Nhân tọa độ chuẩn hóa với kích thước ảnh thực tế (w, h)
pts = (np.array(coords).reshape(-1, 2) * np.array([w_orig, h_orig])).astype(np.int32)
# Đổ đầy màu trắng (255) vào vùng đa giác vạch kẻ
cv2.fillPoly(mask, [pts], 255)
```

### 3.2. Tăng cường dữ liệu (Data Augmentation)
* **Lật ảnh ngang ngẫu nhiên (Random Horizontal Flip):** Với xác suất $p = 0.5$, lật đồng thời cả ảnh gốc và mặt nạ:
  ```python
  if self.augment and np.random.rand() > 0.5:
      img = cv2.flip(img, 1)
      mask = cv2.flip(mask, 1)
  ```
* **Tác dụng:** Giúp mô hình học được tính đối xứng của làn đường (làn xe bên trái khi lật sang phải vẫn là làn xe hợp lệ), ngăn ngừa hiện tượng học vẹt góc quay camera.

---

## 4. LUỒNG 2: BỘ MÃ HÓA ENCODER (`LaneSegBackbone`)

Khối Encoder có nhiệm vụ nén không gian không gian ảnh ($H, W$) để trích xuất các đặc trưng ngữ nghĩa mức cao ($C$).

### 4.1. Chi tiết 4 khối tích chập
Mỗi khối cơ sở gồm: $\text{Conv2d} \rightarrow \text{GroupNorm} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}$.

$$\mathbf{X}_{l} = \text{MaxPool}\Big(\text{ReLU}\big(\text{GroupNorm}(\mathbf{W}_l * \mathbf{X}_{l-1})\big)\Big)$$

1. **Khối 1:** Từ 3 kênh RGB $\rightarrow$ 32 bộ lọc $3 \times 3$. Giảm độ phân giải còn $180 \times 320$.
2. **Khối 2:** Từ 32 kênh $\rightarrow$ 64 bộ lọc $3 \times 3$. Giảm độ phân giải còn $90 \times 160$.
3. **Khối 3:** Từ 64 kênh $\rightarrow$ 128 bộ lọc $3 \times 3$. Giảm độ phân giải còn $45 \times 80$.
4. **Khối 4:** Từ 128 kênh $\rightarrow$ 128 bộ lọc $3 \times 3$, không MaxPool để bảo tồn thông tin ngữ cảnh.

### 4.2. Tại sao dùng `GroupNorm` thay vì `BatchNorm`?
* `BatchNorm` tính trung bình và phương sai trên toàn bộ batch dữ liệu. Khi huấn luyện trên máy tính cá nhân hoặc bài tập lớn, `batch_size` thường nhỏ ($2$ hoặc $4$). Kích thước batch nhỏ làm ước lượng thống kê của `BatchNorm` bị nhiễu loạn nghiêm trọng, khiến mạng không thể hội tụ.
* `GroupNorm(8, out_channels)` chia $C$ kênh thành 8 nhóm độc lập và chuẩn hóa bên trong từng ảnh. Độ chính xác của `GroupNorm` hoàn toàn độc lập với kích thước batch, đảm bảo huấn luyện cực kỳ ổn định.

---

## 5. LUỒNG 3: BỘ GIẢI MÃ DECODER & CƠ CHẾ SKIP CONNECTIONS

### 5.1. Tích chập chuyển vị (Transposed Convolution)
Bộ giải mã sử dụng `nn.ConvTranspose2d(kernel_size=2, stride=2)` để nhân đôi chiều cao và chiều rộng của feature map sau mỗi tầng.

### 5.2. Tầm quan trọng sống còn của Skip Connections
* **Vấn đề:** Sau khi qua 3 lần MaxPool ở Encoder, các chi tiết vị trí không gian chính xác của vạch kẻ (vốn chỉ dày vài pixel) đã bị mờ nhạt đi rất nhiều.
* **Giải pháp:** Cơ chế Skip Connection lấy trực tiếp bản đồ đặc trưng có độ phân giải cao từ tầng tương ứng ở Encoder ghép nối (`torch.cat`) vào Decoder:
  * Decoder tầng 1 ghép với Feature `f3` ($45 \times 80$).
  * Decoder tầng 2 ghép với Feature `f2` ($90 \times 160$).
  * Decoder tầng 3 ghép với Feature `f1` ($180 \times 320$).
* **Kết quả:** Mạng vừa nắm bắt được ngữ cảnh toàn cục (đây là mặt đường, kia là bầu trời), vừa giữ được đường nét sắc nhọn, không bị nhòe ở biên vạch sơn.

---

## 6. LUỒNG 4: HÀM MẤT MÁT KẾT HỢP (`DiceBCELoss`)

### 6.1. Nghịch lý mất cân bằng điểm ảnh (Class Imbalance)
Trong một bức ảnh giao thông kích thước $360 \times 640 = 230,400$ pixels:
* Pixel mặt đường, bầu trời, cây cối: $\approx 226,000$ pixels (**98%**).
* Pixel vạch kẻ làn đường: $\approx 4,400$ pixels (**2%**).

Nếu chỉ dùng hàm Cross-Entropy (BCE) thông thường, mô hình chỉ cần dự đoán tất cả các pixel là $0$ (nền) thì độ chính xác điểm ảnh (Pixel Accuracy) đã đạt tới **98%**, nhưng thực chất mô hình hoàn toàn vô dụng vì không bắt được vạch đường nào!

### 6.2. Công thức toán học của `DiceBCELoss`
Để khắc phục triệt để, ta kết hợp 2 hàm mất mát:
$$\mathcal{L}_{\text{Total}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

1. **Binary Cross-Entropy Loss ($\mathcal{L}_{\text{BCE}}$):**
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^{N} \Big[ y_i \log(\sigma(p_i)) + (1 - y_i) \log(1 - \sigma(p_i)) \Big]$$
   Giúp ổn định gradient ở cấp độ từng điểm ảnh riêng lẻ.

2. **Dice Loss ($\mathcal{L}_{\text{Dice}}$) - Tối ưu hóa trực tiếp chỉ số giao thoa:**
   $$\text{Dice Score} = \frac{2 \sum (p_i \cdot y_i) + \epsilon}{\sum p_i + \sum y_i + \epsilon}$$
   $$\mathcal{L}_{\text{Dice}} = 1 - \text{Dice Score}$$
   Hàm này phạt cực nặng nếu mô hình bỏ sót các pixel vạch kẻ (False Negatives), buộc mạng nơ-ron phải tìm bằng được vùng vạch kẻ màu trắng/vàng.

---

## 7. LUỒNG 5: VÒNG LẶP HUẤN LUYỆN & TỐI ƯU HÓA TRỌNG SỐ

### 7.1. Bộ tối ưu AdamW (Decoupled Weight Decay)
Sử dụng thuật toán tối ưu `AdamW` với tốc độ học $\alpha = 0.0005$ và hệ số phạt trọng số $\lambda = 0.0001$:
$$\theta_{t} = \theta_{t-1} - \alpha \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)$$
`AdamW` tách biệt cơ chế suy giảm trọng số (Weight Decay) ra khỏi gradient động lượng, giúp mô hình nén chặt trọng số và chống học vẹt (overfitting) hiệu quả hơn Adam truyền thống.

### 7.2. Lịch trình hạ bước học (StepLR Scheduler)
Cứ sau mỗi 5 epoch, tốc độ học giảm một nửa ($\gamma = 0.5$):
$$\text{LR}_{\text{new}} = \text{LR}_{\text{old}} \times 0.5$$
Giúp mô hình đi nhanh ở các epoch đầu để tìm vùng trũng loss, sau đó đi chậm rãi và hội tụ sâu vào điểm cực tiểu tối ưu ở các epoch cuối.

---

## 8. LUỒNG 6: HẬU XỬ LÝ & ỔN ĐỊNH LÀN XE CHẠY (`LaneCorridorTracker`)

Sau khi mạng CNN sinh ra mặt nạ nhị phân (`binary_mask`), ta không thể dùng trực tiếp để điều khiển xe vì mặt nạ có thể chứa nhiều vạch khác nhau (làn bên cạnh, dải phân cách, gờ lề đường). Module `LaneCorridorTracker` giải quyết bài toán này qua 4 bước:

```mermaid
flowchart LR
    A["Mặt nạ nhị phân CNN"] --> B["1. Tách Contours riêng biệt"]
    B --> C["2. Lọc dốc nghiêng Inward"]
    C --> D["3. Chấm điểm gần tâm xe Ego-Lane"]
    D --> E["4. Bộ lọc mượt EMA + Giữ làn Hold"]
    E --> F["Tô màu hành lang xanh an toàn"]
```

1. **Trích xuất đường bao (Contour Extraction):** Tìm tất cả các đốm vạch rời rạc bằng `cv2.findContours`.
2. **Ràng buộc góc dốc hướng tâm (Inward Slope Constraint):**
   * Làn trái: Bắt buộc nghiêng về phía bên phải ở đỉnh ($x_{\text{bot}} < x_{\text{top}} - 15$).
   * Làn phải: Bắt buộc nghiêng về phía bên trái ở đỉnh ($x_{\text{bot}} > x_{\text{top}} + 15$).
   * Loại bỏ ngay các vạch nằm xiên ra ngoài lề đường hoặc thanh chắn lan can.
3. **Chấm điểm ưu tiên khoảng cách xe (Ego-Lane Scoring):**
   $$\text{Score} = \frac{\text{Diện tích vạch}}{|x_{\text{vạch}} - x_{\text{tâm xe}}| + 40}$$
   Vạch nào nằm sát 2 bên bánh xe ($x_{\text{center}} = w/2$) sẽ có điểm số cao nhất $\rightarrow$ Chọn đúng 2 vạch của làn xe đang chạy.
4. **Bộ lọc làm mượt thời gian (EMA) & Cơ chế giữ làn (Hold):**
   $$x_{\text{smooth}} = 0.25 \cdot x_{\text{mới}} + 0.75 \cdot x_{\text{cũ}}$$
   Khi xe chạy qua đoạn vạch đứt (không có vạch sơn trong khung hình), thuật toán tự động lưu giữ vị trí làn cũ trong tối đa **15 frames (~0.5 giây)**, giúp hành lang màu xanh không bị chớp giật hay biến mất.

---

## 9. BỘ CÂU HỎI & ĐÁP ÁN PHỤC VỤ BẢO VỆ ĐỒ ÁN

### Câu hỏi 1: Tại sao không dùng nguyên mạng Faster R-CNN trong Bài 03 mà phải chuyển sang Semantic Segmentation?
* **Đáp án:** Vì tờ tiền có hình khối đặc chữ nhật, Bounding Box bao trọn tờ tiền rất khớp. Còn vạch kẻ đường là các dải hẹp, dài và chéo. Nếu dùng Bounding Box bao quanh một dải chéo, bên trong hộp sẽ chứa 90% diện tích là mặt đường nhựa và các xe khác. Phân đoạn điểm ảnh (Semantic Segmentation) dự đoán chuẩn xác hình dạng uốn cong của từng pixel vạch kẻ, là phương pháp chuẩn mực trong công nghệ xe tự lái.

### Câu hỏi 2: Tại sao ở Epoch 1 và 2 chỉ số Dice lại bằng 0, nhưng sang Epoch 4 và 5 lại nhảy vọt lên gần 79%?
* **Đáp án:** Do bài toán mất cân bằng lớp cực lớn (vạch kẻ chỉ chiếm 1-2% diện tích). Ở 2 epoch đầu tiên, mạng nơ-ron học triệt tiêu 98% diện tích nền (bầu trời, cây cối) nên xác suất pixel vạch kẻ chưa đủ lớn để vượt ngưỡng $0.5$. Khi nền đã được làm sạch, từ Epoch 4 các trọng số tập trung vào vạch kẻ đường và xác suất vượt ngưỡng $0.5$, giúp chỉ số Dice bùng nổ lên **78.57%**.

### Câu hỏi 3: Kiến trúc `LaneSegNet` có bao nhiêu tham số và tốc độ xử lý như thế nào?
* **Đáp án:** Mạng có tổng cộng **430,849 tham số** (dung lượng lưu trữ chỉ khoảng $1.7\text{ MB}$). Do được thiết kế tinh gọn với 4 khối tích chập và kênh tối đa là 128, mô hình đạt tốc độ xử lý hơn **25 - 30 FPS ngay cả khi chạy trên CPU**, đáp ứng hoàn toàn yêu cầu thời gian thực của hệ thống nhúng trên ô tô.

### Câu hỏi 4: Khi gặp vạch kẻ đứt đoạn (Dashed Line), hệ thống xử lý như thế nào để hành lang xanh không bị gián đoạn?
* **Đáp án:** Hệ thống kết hợp 2 kỹ thuật:
  1. Hồi quy tuyến tính nối các đoạn vạch đứt thẳng hàng thành một đường biên duy nhất.
  2. Bộ nhớ đệm giữ làn (Lane Hold Mechanism) trong lớp `LaneCorridorTracker`: Nếu trong 1 vài frame không nhìn thấy vạch đứt, bộ nhớ sẽ lưu giữ tọa độ của frame trước trong tối đa 15 frames, giúp hành lang dẫn đường luôn liên tục và ổn định.
