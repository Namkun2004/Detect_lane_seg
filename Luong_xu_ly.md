# Sơ đồ luồng phát hiện làn đường

## Luồng chương trình

```mermaid
flowchart TD
    A["Bắt đầu: chạy Detect_lane.py kèm đường dẫn ảnh hoặc video"] --> B{"Có đối số đường dẫn?"}
    B -- "Không" --> C["In hướng dẫn sử dụng"]
    C --> Z["Kết thúc"]
    B -- "Có" --> D["Lấy đường dẫn từ sys.argv[1]"]
    D --> E{"Đuôi tệp là jpg, jpeg, png hoặc bmp?"}

    E -- "Ảnh" --> F["Đọc dữ liệu bằng np.fromfile"]
    F --> G["Giải mã ảnh bằng cv2.imdecode"]
    G --> H{"Đọc ảnh thành công?"}
    H -- "Không" --> I["In thông báo không đọc được ảnh"]
    I --> Z
    H -- "Có" --> J["Gọi process(frame)"]
    J --> K["Hiển thị ảnh Canny, ROI và kết quả"]
    K --> L["Chờ phím bất kỳ"]
    L --> Y["Đóng các cửa sổ"]

    E -- "Video" --> M["Mở video bằng cv2.VideoCapture"]
    M --> N{"Còn đọc được khung hình?"}
    N -- "Có" --> O["Gọi process(frame)"]
    O --> P["Hiển thị kết quả"]
    P --> Q{"Nhấn q?"}
    Q -- "Có" --> R["Giải phóng video"]
    Q -- "Không" --> N
    N -- "Không" --> R
    R --> Y
    Y --> Z
```

## Luồng xử lý một khung hình (`process`)

```mermaid
flowchart TD
    A["Khung hình màu BGR"] --> B["Chuyển sang ảnh xám: cv2.cvtColor"]
    B --> C["Làm mờ Gaussian 5x5: cv2.GaussianBlur"]
    C --> D["Phát hiện cạnh: cv2.Canny, ngưỡng 50 và 150"]
    D --> E["Tạo vùng quan tâm hình thang: region_of_interest"]
    E --> F["Tìm các đoạn thẳng: cv2.HoughLinesP"]
    F --> G["Gom và phân loại đoạn thẳng: average_lanes"]
    G --> H["Bỏ đoạn thẳng đứng và đoạn có độ dốc nhỏ"]
    H --> I["Chia làn trái/phải theo dấu độ dốc"]
    I --> J["Lấy trung bình hệ số từng nhóm"]
    J --> K["Tạo đoạn làn đại diện bằng make_line"]
    K --> L["Vẽ các làn tìm được lên lớp phủ màu xanh"]
    L --> M["Trộn lớp phủ với khung hình gốc"]
    M --> N["Trả về ảnh kết quả, ảnh Canny và ảnh ROI"]
```

## Vai trò các hàm

- `main()`: nhận đường dẫn, phân nhánh xử lý ảnh hoặc video, rồi hiển thị kết quả.
- `process(frame)`: thực hiện toàn bộ các bước nhận diện trên một khung hình.
- `region_of_interest(edges)`: chỉ giữ cạnh trong vùng hình thang phía trước xe.
- `average_lanes(lines, h)`: lọc và gom các đoạn Hough thành làn trái/phải đại diện.
- `make_line(y1, y2, slope, intercept)`: chuyển hệ số đường thẳng thành tọa độ đoạn làn để vẽ.
