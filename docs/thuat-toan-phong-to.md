# Thuật toán phóng to design lên file in

Tài liệu này giải thích phần phóng to (upscale) của design-tool: design nhỏ (thường khoảng 1000 đến 1500 px) được phóng lên file in 3000x4000, 300 DPI, nền trong suốt. Mục tiêu là nét sắc, không răng cưa, và không có viền trắng hoặc đen quanh design khi in lên áo màu.

Code nằm ở `design_tool/upscale.py`. Lệnh chạy là `phong_to.py` (chỉ phóng to) và `tach_nen.py --upscale` (tách nền rồi phóng).

## 1. Mô hình AI

Tool dùng các mô hình Real-ESRGAN của Xintao Wang, giấy phép BSD-3-Clause, nên dùng thương mại được. Mô hình chạy bằng thư viện ncnn của Tencent (giấy phép BSD-3-Clause):

- Máy có GPU hỗ trợ Vulkan thì chạy trên GPU. Vulkan có sẵn trong driver của NVIDIA, AMD và Intel, kể cả card đời cũ như Quadro K620.
- Máy không có GPU như vậy thì chạy trên CPU.
- Không cần cài CUDA hay PyTorch.

| Tên | Mô hình | Phù hợp | Thời gian bước phóng màu trên CPU (ảnh 1254 px, máy thử 4 luồng) |
|---|---|---|---|
| `general` (mặc định) | realesr-general-x4v3, khử nhiễu 0,5 | Đa dụng: hoạt hình, thêu, vân vẽ tay, chữ | Khoảng 12 giây |
| `anime` | RealESRGAN_x4plus_anime_6B | Hoạt hình nét phẳng; nét rất sắc nhưng làm phẳng vân | Khoảng 80 giây |
| `best` | RealESRGAN_x4plus | Ảnh chụp; mịn hơn, có thể làm mất vân nhỏ | Khoảng 4 phút |
| `fast` | realesr-animevideov3 | Dùng để phóng kênh trong suốt | Khoảng 5 giây |

Tool chọn `general` làm mặc định sau khi so sánh 4 mô hình và cách phóng thường (Lanczos) trên file mẫu: design hoạt hình, design thêu và sticker. Kết quả so sánh:

- Cả 4 mô hình đều sắc hơn hẳn Lanczos.
- `general` giữ vân mũi thêu tốt nhất trong nhóm nhanh, mép trơn.
- `best` mịn hơn, nhưng làm mất bớt vân thêu và chậm khoảng 25 lần.
- `anime` cho nét rất sắc, nhưng làm phẳng vân và đôi khi ám xám nhẹ trên vùng trắng.

Bản ncnn chính thức của Real-ESRGAN không có `realesr-general-x4v3`. Vì vậy repo kèm theo `tools/pth_to_ncnn.py`, một công cụ chuyển file `.pth` gốc sang ncnn mà không cần PyTorch:

- Công cụ đọc file `.pth` bằng bộ giải pickle giới hạn, chỉ cho phép đúng kiểu tensor, nên không chạy mã lạ trong file.
- Nó ghi lớp mạng ra đúng định dạng ncnn.
- Công cụ đã được kiểm chứng bằng cách chuyển lại mô hình animevideov3 rồi so với bản ncnn chính thức. Hai kết quả lệch tối đa 1/255, tức là chỉ khác do làm tròn số.

Mô hình `general` và `fast` có sẵn trong repo (tổng 3,6 MB). Mô hình `anime` và `best` được tự tải từ trang phát hành chính thức của Real-ESRGAN khi dùng lần đầu, và tool kiểm tra mã SHA-256 của file trước khi dùng.

## 2. Các bước

### Bước 1. Cắt sát nội dung

Tool tìm khung nhỏ nhất chứa các pixel có alpha > 10. Kích thước design trên file in được tính theo đúng khung này, nên phần trong suốt thừa quanh ảnh gốc không làm design bị nhỏ đi.

Khi phóng, tool lấy thêm 4 px quanh khung để mô hình có ngữ cảnh ở mép mềm. Xong thì cắt lại đúng khung.

### Bước 2. Tính kích thước và vị trí trên khổ

Quy ước giống phần dựng file in của hệ thống pod-agent-system:

- Design rộng tối đa 90% khổ (2700 px trên khổ 3000) và cao tối đa 90% khổ (3600 px trên khổ 4000).
- Design luôn cách mép khổ ít nhất 150 px.
- Theo chiều ngang, design nằm giữa khổ.
- Theo chiều dọc, mặc định ở vị trí ngực áo: mép trên design cách mép trên khổ 11% chiều cao (440 px). Nếu design quá cao thì đẩy lên để giữ lề dưới 150 px.
- Tùy chọn `--place center` đặt design giữa khổ. `--place top` đặt sát lề trên 150 px.

### Bước 3. Loang màu ra vùng trong suốt

Pixel trong suốt của file PNG vẫn có màu ẩn, thường là trắng (nền cũ) hoặc đen. Nếu đưa thẳng ảnh vào mô hình, mô hình sẽ thấy một mép giả giữa design và màu ẩn đó. Sau khi phóng, màu ẩn lan vào mép design, gây viền trắng khi in lên áo tối.

Cách tool tránh lỗi này:

- Pixel có alpha từ 16 trở lên giữ nguyên màu.
- Mỗi pixel còn lại lấy màu của pixel design gần nhất (dùng biến đổi khoảng cách).
- Vùng cách mép quá 6 px được làm mờ để mô hình không thấy các sọc do loang. Vùng này trong suốt hoàn toàn nên không lộ ra trên file in.

Nhờ vậy, quanh mép design chỉ có màu của chính design, và mép sau khi phóng không bị ám màu nền.

### Bước 4. Phóng phần màu theo từng ô

Ảnh được chia thành các ô vuông:

| Thiết bị | Mô hình nhẹ (`general`, `fast`) | Mô hình nặng (`anime`, `best`) |
|---|---|---|
| CPU | ô 384 px | ô 192 px |
| GPU | ô 256 px | ô 128 px |

GPU dùng ô nhỏ hơn để vừa card 2 GB.

Mỗi ô được lấy thêm 16 px ngữ cảnh mỗi phía, phóng x4, rồi chỉ giữ phần giữa. Nhờ vậy không lộ đường nối giữa các ô. Ở mép ảnh, phần ngữ cảnh được lấy bằng cách phản chiếu ảnh.

Test tự động so sánh kết quả chia ô 32 px với kết quả chạy cả ảnh một lần: chênh lệch trung bình dưới 0,5/255.

Ô nào không chạm pixel design nào (tính cả phần ngữ cảnh) thì bỏ qua cho nhanh.

### Bước 5. Phóng kênh trong suốt

Kênh alpha (ảnh xám) được phóng bằng mô hình `fast`, nên mép ra sắc và trơn chứ không mờ như nội suy thường. Tool chỉ chạy AI ở các ô có mép. Ô toàn đục hoặc toàn trong suốt được lấy thẳng giá trị, nhờ vậy bước này nhanh gần gấp đôi.

### Bước 6. Thu về đúng kích thước và làm sạch

- Kết quả x4 được thu về kích thước đích bằng nội suy INTER_AREA. Đây là cách thu nhỏ cho ảnh mịn nhất.
- Nếu ảnh gốc quá nhỏ, cần phóng hơn x4, phần còn thiếu dùng nội suy Lanczos, và báo cáo ghi cảnh báo chất lượng.
- Nếu ảnh gốc đã đủ lớn (không cần phóng), tool chỉ thu nhỏ, không chạy AI.
- Alpha dưới 8 được đặt về 0. Mục đích là không còn pixel gần như trong suốt, vì máy in DTG có thể in chúng thành vệt mờ.
- Alpha trên 247 được đặt về 255.
- Pixel trong suốt hoàn toàn được đặt màu đen, nên file PNG nhẹ hơn.

### Bước 7. Đặt lên khổ và ghi file

Design được đặt lên khổ trong suốt theo vị trí ở bước 2, rồi ghi ra file PNG RGBA với thông tin 300 DPI.

## 3. GPU

- `--gpu auto` (mặc định) dùng GPU Vulkan đầu tiên tìm thấy. Thiết bị Vulkan giả lập bằng CPU (ví dụ llvmpipe) bị bỏ qua, vì chạy CPU trực tiếp còn nhanh hơn.
- Nếu GPU báo lỗi giữa chừng, ví dụ thiếu bộ nhớ, tool tự chuyển sang CPU và chạy tiếp.
- `--gpu off` bắt buộc chạy CPU. `--gpu on` bắt buộc chạy GPU, và báo lỗi nếu không có GPU.
- Card yếu hoặc ít bộ nhớ thì giảm `--tile`, ví dụ `--tile 128`.

Nhánh GPU đã được kiểm tra trong môi trường không có card thật, bằng Vulkan giả lập (llvmpipe). Kết quả khớp với CPU: lệch tối đa 5/255, trung bình 0,08/255. Tốc độ trên card thật, ví dụ Quadro K620, cần đo trên máy thật.

## 4. Thông số

| Thông số | Giá trị | Ý nghĩa |
|---|---|---|
| `crop_alpha` | 10 | Pixel có alpha lớn hơn mức này mới tính là nội dung khi cắt sát |
| `fill` | 0,90 | Design chiếm tối đa 90% chiều rộng và chiều cao khổ |
| `margin` | 150 px | Lề an toàn tới mép khổ |
| `chest_ratio` | 0,11 | Mép trên design ở 11% chiều cao khổ |
| `bleed_alpha` | 16 | Pixel có alpha thấp hơn mức này được loang màu |
| `tile_pad` | 16 px | Ngữ cảnh mỗi phía của ô |
| Làm sạch alpha | dưới 8 thành 0, trên 247 thành 255 | Bỏ pixel gần như trong suốt |
