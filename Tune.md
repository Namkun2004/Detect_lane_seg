# Cẩm Nang Tinh Chỉnh Thông Số (Tuning Guide) - Phát Hiện Làn Đường

Tài liệu này tổng hợp toàn bộ công thức toán học, cơ sở số liệu và hướng dẫn tinh chỉnh (tuning) các siêu tham số trong quy trình xử lý ảnh phát hiện làn đường xe tự hành (`Detect_lane.py`).

---

## 1. Tổng quan các siêu tham số trong Pipeline

```mermaid
flowchart LR
    A["GaussianBlur<br/>(ksize)"] --> B["Canny<br/>(th1, th2)"]
    B --> C["ROI Mask<br/>(polygon ratios)"]
    C --> D["HoughLinesP<br/>(rho, theta, th, minLen, maxGap)"]
    D --> E["average_lanes<br/>(slope_threshold)"]
```

---

## 2. Chi tiết công thức và cơ sở số liệu từng nhóm tham số

### Nhóm 1: Vùng quan tâm ROI (`roi_polygon`)
Định nghĩa đa giác hình thang theo luật phối cảnh 3D (perspective projection).

```python
polygon = np.array([[
    (int(x_bottom_left * w), h - 1),
    (int(x_top_left * w), int(y_top * h)),
    (int(x_top_right * w), int(y_top * h)),
    (int(x_bottom_right * w), h - 1),
]], dtype=np.int32)
```

| Tham số | Giá trị mặc định | Ý nghĩa & Cơ sở số liệu | Khi nào cần tune? |
| :--- | :---: | :--- | :--- |
| `y_top` | `0.60` | Độ cao cắt đường chân trời ($60\%$ chiều cao từ trên xuống). | • **Xe lên dốc/camera góc cao:** Giảm xuống `0.50 - 0.55`.<br>• **Đường đông đúc, nhiều xe trước:** Tăng lên `0.65 - 0.70` để tránh bắt nhầm đuôi xe. |
| `x_top_left`, `x_top_right` | `0.45` & `0.55` | Độ rộng đáy trên tại điểm tụ (rộng $10\%$ ở giữa). | • **Đường thẳng:** Giữ nguyên `0.45 - 0.55`.<br>• **Đường ôm cua phải:** Mở rộng sang phải `0.40 - 0.75`.<br>• **Đường ôm cua trái:** Mở rộng sang trái `0.25 - 0.60`. |
| `x_bottom_left`, `x_bottom_right` | `0.10` & `0.90` | Độ rộng mặt đường sát mũi xe. | • Mở rộng mép cua sát biên: `0.05` và `0.98`. |

---

### Nhóm 2: Phát hiện biên Canny (`cv2.Canny`)

```python
edges = cv2.Canny(blur, threshold1=50, threshold2=150)
```

#### Công thức toán học:
1. Độ lớn Gradient Sobel:
   $$G = \sqrt{G_x^2 + G_y^2}$$
2. Phân loại 3 mức theo ngưỡng kép:
   $$\text{Edge}(x, y) = \begin{cases} 255 & \text{khi } G \ge \text{threshold2} \text{ (Cạnh mạnh, chắc chắn giữ)} \\ 255 & \text{khi } \text{threshold1} \le G < \text{threshold2} \text{ và nối với cạnh mạnh} \\ 0 & \text{khi } G < \text{threshold1} \text{ (Nhiễu, xóa hoàn toàn)} \end{cases}$$

#### Hướng dẫn tinh chỉnh:
* **Tỷ lệ chuẩn Canny:** $\text{threshold2} \approx 2 \times \text{threshold1}$ đến $3 \times \text{threshold1}$.
* **Vạch sơn mờ / chói nắng / ngược sáng:** Hạ xuống `(30, 90)` hoặc `(40, 120)` để tăng độ nhạy.
* **Mặt đường gồ ghề / nhiều sỏi đá / vết nứt:** Tăng lên `(70, 200)` để loại bỏ cạnh rác.

---

### Nhóm 3: Biến đổi Hough xác suất (`cv2.HoughLinesP`)

```python
lines = cv2.HoughLinesP(roi, rho=1, theta=np.pi/180, threshold=20, minLineLength=25, maxLineGap=120)
```

#### A. Độ phân giải không gian tham số: `rho` và `theta`
* **Công thức tọa độ cực Hesse:**
  $$\rho = x \cos\theta + y \sin\theta$$
* **Ma trận tích lũy (Accumulator):**
  $$\text{Kích thước} = \left(\frac{2 \cdot \sqrt{W^2 + H^2}}{\text{rho}}\right) \times \left(\frac{180^\circ}{\text{theta}}\right)$$
* **Khuyến nghị:** Luôn giữ $\mathbf{\rho = 1\text{ px}}$ và $\mathbf{\theta = 1^\circ \ (\pi/180\text{ rad})}$ để đảm bảo độ chính xác vị trí ở mức từng pixel.

#### B. Ngưỡng bầu phiếu: `threshold`
* **Nguyên lý:** Số lượng pixel cạnh tối thiểu cùng nằm trên một vector đường thẳng.
* **Quy tắc toán học bắt buộc:**
  $$\mathbf{threshold} \le \mathbf{minLineLength}$$
  *(Nếu $\text{threshold} > \text{minLineLength}$, đoạn thẳng ngắn không bao giờ đủ số phiếu để tồn tại).*
* **Đường thẳng rõ:** Chọn `threshold = 30 - 50`.
* **Đường cong / vạch ở xa bị thu nhỏ:** Hạ xuống `threshold = 15 - 20`.

#### C. Độ dài tối thiểu: `minLineLength`
* **Công thức Euclidean:**
  $$L = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2} \ge \mathbf{minLineLength}$$
* **Đường thẳng:** Chọn `40 - 60\text{ px}` để loại bỏ hoàn toàn các vết nứt nhỏ.
* **Đường cong (Piecewise Linear Approximation):** Đường cong bản chất được máy tính bẻ thành nhiều đoạn thẳng ngắn nối tiếp. Do đó phải hạ xuống **`20 - 25 px`** để thuật toán không xóa mất các mắt xích của đường cong.

#### D. Khoảng cách bắc cầu: `maxLineGap`
* **Công thức Euclidean:**
  $$\text{Gap} = \sqrt{(x_b - x_a)^2 + (y_b - y_a)^2} \le \mathbf{maxLineGap}$$
* **Cơ sở thực tế:** Vạch đứt quãng ngoài đời có khoảng trống từ $60 - 100\text{ px}$ trên ảnh.
* Đặt **`maxLineGap = 100 - 120 px`** để đảm bảo:
  $$\text{Gap}_{\text{thực tế}} < \text{maxLineGap} \implies \text{Luôn tự động hàn gắn thành làn liền mạch!}$$

---

### Nhóm 4: Lọc độ dốc (`average_lanes`)

```python
slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
if abs(slope) < 0.3:
    continue
```

* **Công thức độ dốc:**
  $$\text{slope} = \frac{y_2 - y_1}{x_2 - x_1}$$
* **Quy tắc phân loại (Trục Y hướng xuống):**
  * $\text{slope} < 0$: Làn **Trái** (nghiêng từ trái sang phải hướng lên trên).
  * $\text{slope} > 0$: Làn **Phải** (nghiêng từ phải sang trái hướng lên trên).
* **Ngưỡng lọc ngang (`abs(slope) < 0.3`):**
  * Loại bỏ viền ngang đáy ảnh ($\text{slope} = 0.000$).
  * Loại bỏ gờ giảm tốc, vết nứt ngang đường.
  * Nếu đường cua rất dốc ngang, có thể hạ xuống `0.2`.

---

## 3. Các bộ thông số mẫu theo kịch bản thực tế (Presets)

### Kịch bản 1: Đường thẳng tiêu chuẩn (Cao tốc / Quốc lộ)
```python
# ROI
polygon = [(0.10*w, h), (0.45*w, 0.60*h), (0.55*w, 0.60*h), (0.90*w, h)]
# Canny
canny = (50, 150)
# Hough
hough = dict(rho=1, theta=np.pi/180, threshold=30, minLineLength=40, maxLineGap=100)
# Slope Filter
slope_thresh = 0.3
```

### Kịch bản 2: Đường đèo dốc / Khúc cua gắt (như ảnh `lane.png`)
```python
# ROI: Mở rộng vùng quét sang phải để bao trọn khúc cua
polygon = [(0.10*w, h), (0.40*w, 0.60*h), (0.75*w, 0.60*h), (0.98*w, h)]
# Canny: Tăng độ nhạy với vạch trắng bên mép
canny = (40, 120)
# Hough: Hạ ngưỡng để bắt các mẩu ngắn của đường cong
hough = dict(rho=1, theta=np.pi/180, threshold=20, minLineLength=25, maxLineGap=120)
# Slope Filter
slope_thresh = 0.25
```

### Kịch bản 3: Thời tiết xấu / Trời mưa / Ngược sáng chói lóa
```python
# Làm mờ mạnh hơn để triệt tiêu bóng nước phản chiếu
blur_ksize = (7, 7)
# Canny: Hạ ngưỡng dưới để vớt vạch mờ
canny = (30, 90)
# Hough: Tăng khoảng cách nối vì vạch bị đứt đoạn nhiều
hough = dict(rho=1, theta=np.pi/180, threshold=15, minLineLength=20, maxLineGap=150)
```

---

## 4. Bảng kiểm tra xác thực số liệu (Checklist)

Khi chạy kiểm tra với ảnh/video mới, hãy kiểm tra các số liệu sau:
1. `len(lines)` trong Hough: Nên nằm trong khoảng **$10 - 40$ đoạn**. Nếu $> 100$ đoạn nghĩa là đang bị nhiễu sỏi đá (cần tăng `threshold`/`Canny`). Nếu $< 5$ đoạn nghĩa là đang bỏ sót vạch (cần hạ `threshold`/`minLineLength`).
2. `abs(slope)` của các đoạn vạch: Thường dao động từ **$0.50$ đến $0.90$**. Các đoạn $< 0.3$ phải bị loại bỏ.
3. Độ dài $L$ của vạch sơn: Vạch chính nên có $L > 100\text{ px}$.
