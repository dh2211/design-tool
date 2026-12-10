# design-tool: tách nền design POD / sticker

Tool chạy ngay trên máy, không cần internet, không tốn phí API. Dùng để:

- Tách nền trắng (hoặc một màu) của design do AI vẽ, ra PNG trong suốt. Mép sạch, không còn quầng trắng hay xám khi in lên áo tối.
- Tự nhận ra sticker (viền trắng + nét cắt xám mờ ở mép). Khi đó tool vẽ lại viền trắng đều, mép mịn, bỏ bóng xám. Nếu chỉ cần phần design thì bỏ hẳn viền.
- Chạy hàng loạt cả thư mục và ghi báo cáo cho từng file.

## Cài đặt (Windows, làm một lần)

1. Cài Python 3.10 trở lên từ <https://www.python.org/downloads/>. Khi cài, tick ô **Add python.exe to PATH**.
2. Tải repo về (nút **Code** → **Download ZIP**) rồi giải nén.
3. Mở thư mục vừa giải nén, gõ `cmd` vào thanh địa chỉ rồi Enter. Trong cửa sổ đen, chạy:

   ```
   pip install -r requirements.txt
   ```

Phần AI là tùy chọn, chỉ cần cho ảnh nền phức tạp (ảnh chụp, gradient, hoa văn):

```
pip install -r requirements-ai.txt
```

Lần đầu dùng AI, tool tự tải model BiRefNet (bản lite khoảng 224 MB, giấy phép MIT). Máy có card NVIDIA thì cài thêm `onnxruntime-gpu` để chạy nhanh hơn.

## Dùng nhanh

**Cách 1, kéo thả:** kéo file ảnh hoặc cả thư mục ảnh thả vào `tach-nen.bat`. Kết quả nằm trong thư mục `ket-qua-tach-nen` cạnh file .bat, kèm ảnh xem trước trên nền đen, đỏ và trắng (`*_xem-truoc.jpg`).

**Cách 2, dòng lệnh:**

```
python tach_nen.py anh/ -o ket-qua/                          # tự nhận sticker hay không
python tach_nen.py anh/ -o ket-qua/ --mode cutout            # chỉ lấy design, bỏ viền sticker
python tach_nen.py anh/ -o ket-qua/ --mode sticker           # luôn ra sticker có viền trắng
python tach_nen.py a.png -o out/ --mode sticker --border 20  # ép viền dày 20 px
python tach_nen.py anh/ -o ket-qua/ --border 0               # coi như không phải sticker
python tach_nen.py anh/ -o ket-qua/ --preview                # thêm ảnh xem trước
```

## Các chế độ

| `--mode` | Ảnh sticker (có viền trắng + nét cắt) | Ảnh thường |
|---|---|---|
| `auto` (mặc định) | Giữ dạng sticker: vẽ lại viền trắng đều, dày bằng viền gốc, bỏ nét cắt xám và bóng | Tách nền, giữ nguyên design |
| `sticker` | Như trên | Thêm viền trắng (mặc định 1.2% cạnh ngắn, hoặc theo `--border`) |
| `cutout` | Bỏ viền trắng, nét cắt và bóng, chỉ giữ design | Tách nền, giữ nguyên design |

## Tùy chọn

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `-o`, `--out` | Thư mục ghi kết quả | `ket-qua-tach-nen` |
| `--border N` | Độ dày viền sticker (px). `0` nghĩa là không phải sticker | Đo từ ảnh gốc |
| `--border-color #RRGGBB` | Màu viền | `#ffffff` |
| `--holes keep/remove/ai` | Vùng nền bị bao kín (lòng chữ O, khe giữa tay và thân): `keep` giữ, `remove` xóa hết, `ai` để AI quyết | `keep` |
| `--ai auto/on/off` | `auto` chỉ dùng AI khi cần (nền không đồng màu hoặc `--holes ai`) | `auto` |
| `--model lite/full/file.onnx` | Model AI | `lite` |
| `--tol N` | Ngưỡng "giống màu nền", từ 0 đến 255 | Tự tính theo độ nhiễu ảnh |
| `--light-tol N` | Pixel xám nhạt tới mức này mới được coi là bóng hoặc nét cắt | `110` |
| `--pad N` | Nới khung ảnh (px) | Sticker: viền + 3 |
| `--dpi N` | DPI ghi vào PNG | `300` |
| `--recursive` | Quét cả thư mục con | tắt |
| `--preview` | Ghi thêm ảnh xem trước | tắt |

## Kết quả

- PNG RGBA 300 dpi, cùng kích thước ảnh gốc. Riêng sticker được nới thêm lề (viền + 3 px) để viền không bị cắt.
- `bao-cao.json` ghi cho từng file: màu nền, có phải sticker không, độ dày viền đo được, số giây xử lý. File nào lỗi thì ghi lỗi và chạy tiếp file sau.
- Tool không bao giờ ghi đè ảnh gốc. Nếu thư mục ra trùng thư mục vào, file kết quả có đuôi `_tach-nen.png`.

## Cách hoạt động

Tóm tắt (chi tiết trong [docs/thuat-toan-tach-nen.md](docs/thuat-toan-tach-nen.md)):

1. Đọc màu nền và mức nhiễu từ dải mép ảnh.
2. Loang từ mép ảnh qua các pixel giống màu nền, rồi qua bóng đổ (pixel xám nhạt và mịn). Khối xám có mép sắc, khối nhạt có vân (bọt sóng thêu) và nét mảnh không bị loang vào, nên không bị ăn mất.
3. Nhận sticker bằng nét cắt xám mờ chạy song song với nội dung mà phía trong là dải trắng. Độ dày viền là khoảng cách tới nét cắt.
4. Làm sạch mép: mỗi pixel mép được coi là pha trộn giữa màu nội dung và màu nền. Tool tính độ trong suốt theo tỉ lệ pha, rồi trả lại màu thật cho pixel. Nhờ vậy mép không còn ám trắng khi in lên áo tối.
5. Sticker: vẽ lại miếng giấy bằng cách nới đều nội dung và lấp các khe lõm hẹp, cho đường cắt trơn và mép khử răng cưa.

## Giới hạn đã biết

- **Nội dung trắng hoặc xám nhạt chạm thẳng nền trắng mà không có nét viền** (ví dụ mây trắng không viền): màu sắc không phân biệt được với nền hay bóng, nên có thể bị ăn. Cách xử lý: dùng `--ai on` (AI giữ lại vùng nó chắc chắn là nội dung) hoặc sửa ảnh gốc.
- **Sticker không có nét cắt** (viền trắng trùng màu nền, không có đường xám): tool không tự nhận ra. Dùng `--mode sticker --border N`.
- **Chế độ `cutout` với sticker có phần design trắng chạm viền trắng:** mép phần trắng đó có thể hơi răng cưa. Chế độ mặc định (giữ viền) không bị.
- **Ảnh JPEG nén có bóng đổ:** có thể sót vài chấm bóng sát mép. Nên dùng PNG gốc.
- **Nền ảnh chụp, gradient hoặc hoa văn:** cần cài phần AI.
- Chưa có chức năng upscale. Đây là bước tiếp theo.

## Kiểm thử

```
python -m unittest discover -s tests -v
```

Bộ test tự sinh design giả lập có đáp án đúng từng pixel: đĩa màu viền đen, khối nhạt có vân (giống bọt sóng thêu), hình gai nhọn tạo khe hẹp, bong bóng trắng viền đen, khối xám nhạt không viền, chữ màu. Các biến thể gồm có hoặc không có bóng đổ, có hoặc không có viền sticker (10, 14, 16, 24 px), có nhiễu, nén JPEG, nền màu, ảnh đã trong suốt. Mỗi ca kiểm tra:

- độ trùng khớp vùng nội dung;
- số pixel thừa nằm ngoài nội dung (bóng, quầng, vụn);
- sai số màu ở mép khi đặt lên nền đen;
- khối nhạt có vân không bị ăn;
- độ dày viền đo được;
- viền sticker dựng lại trắng tinh và không còn bóng xám.

Đã chạy thử với Python 3.13, numpy 2.5, opencv-python-headless 5.1, scipy 1.18, Pillow 13 và onnxruntime 1.32.
