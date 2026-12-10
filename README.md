# design-tool: tách nền và phóng to design POD / sticker

Tool chạy ngay trên máy, không tốn phí API. Dùng để:

- Tách nền trắng (hoặc một màu) của design do AI vẽ, ra PNG trong suốt. Mép sạch, không còn quầng trắng hay xám khi in lên áo tối.
- Tự nhận ra sticker (viền trắng + nét cắt xám mờ ở mép). Khi đó tool vẽ lại viền trắng đều, mép mịn, bỏ bóng xám. Nếu chỉ cần phần design thì bỏ hẳn viền.
- Phóng to design lên file in 3000x4000, 300 DPI bằng AI Real-ESRGAN: nét sắc, mép trong suốt trơn, không viền trắng. Design được đặt sẵn ở vị trí ngực áo.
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

Lần đầu dùng AI tách nền, tool tự tải model BiRefNet (bản lite khoảng 224 MB, giấy phép MIT). Máy có card NVIDIA đời mới có thể cài thêm `onnxruntime-gpu` để chạy nhanh hơn. Card đời cũ như Quadro K620 có thể không chạy được `onnxruntime-gpu`, khi đó cứ dùng bản thường.

Phần phóng to không cần cài thêm gì: `requirements.txt` đã có thư viện `ncnn`. Máy có card đồ họa hỗ trợ Vulkan (NVIDIA, AMD, Intel) thì tool tự chạy trên card, không có thì chạy bằng CPU. Không cần cài CUDA.

## Dùng nhanh

**Cách 1, kéo thả** file ảnh hoặc cả thư mục ảnh vào một trong ba file .bat:

| File | Làm gì | Kết quả nằm ở |
|---|---|---|
| `tach-nen.bat` | Chỉ tách nền, giữ kích thước gốc | `ket-qua-tach-nen` |
| `tach-nen-phong-to.bat` | Tách nền rồi phóng lên file in 3000x4000 | `ket-qua-tach-nen` (ảnh tách nền) và `ket-qua-tach-nen\file-in-3000x4000` (file in) |
| `phong-to.bat` | Chỉ phóng to (dùng cho PNG đã trong suốt sẵn) | `ket-qua-phong-to` |

Mỗi kết quả có kèm ảnh xem trước trên nền đen, đỏ và trắng (`*_xem-truoc.jpg`).

**Cách 2, dòng lệnh:**

```
python tach_nen.py anh/ -o ket-qua/                          # tự nhận sticker hay không
python tach_nen.py anh/ -o ket-qua/ --mode cutout            # chỉ lấy design, bỏ viền sticker
python tach_nen.py anh/ -o ket-qua/ --mode sticker           # luôn ra sticker có viền trắng
python tach_nen.py a.png -o out/ --mode sticker --border 20  # ép viền dày 20 px
python tach_nen.py anh/ -o ket-qua/ --border 0               # coi như không phải sticker
python tach_nen.py anh/ -o ket-qua/ --preview                # thêm ảnh xem trước
python tach_nen.py anh/ -o ket-qua/ --upscale                # tách nền rồi phóng lên file in 3000x4000
python phong_to.py anh/ -o ket-qua/                          # chỉ phóng to PNG đã trong suốt
python phong_to.py a.png --place center                      # đặt design giữa khổ thay vì ngực áo
python phong_to.py a.png --size 4500x5400 --model best       # khổ khác, mô hình lớn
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

## Phóng to lên file in

Tùy chọn của `phong_to.py`. Cũng dùng được với `tach_nen.py --upscale`, khi đó tên mô hình là `--upscale-model`.

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--size RỘNGxCAO` | Khổ in | `3000x4000` |
| `--model` | Mô hình phóng, xem bảng dưới | `general` |
| `--place chest/center/top` | Vị trí design trên khổ: ngực áo, giữa khổ, hoặc sát lề trên | `chest` |
| `--fill` | Design chiếm tối đa bao nhiêu phần chiều rộng/cao của khổ | `0.9` |
| `--margin N` | Lề an toàn tối thiểu tới mép khổ (px) | `150` |
| `--no-canvas` | Chỉ xuất design đã phóng, không đặt lên khổ | tắt |
| `--gpu auto/on/off` | `auto`: dùng card đồ họa nếu có, không thì dùng CPU | `auto` |
| `--tile N` | Cạnh ô xử lý. Giảm xuống (ví dụ 128) nếu card báo thiếu bộ nhớ | tự chọn |

| Mô hình | Dùng khi | Thời gian mỗi design 1254 px, CPU 4 luồng |
|---|---|---|
| `general` (mặc định) | Đa dụng: hoạt hình, thêu, vân vẽ tay, chữ | Khoảng 16 đến 18 giây |
| `anime` | Hoạt hình nét phẳng, cần nét thật sắc | Khoảng 1,5 phút |
| `best` | Ảnh chụp. Mịn hơn nhưng có thể làm mất vân nhỏ | Khoảng 4 đến 5 phút |

Mô hình `general` có sẵn trong repo. Lần đầu dùng `anime` hoặc `best`, tool tự tải gói mô hình chính thức của Real-ESRGAN (khoảng 47 MB) và kiểm tra mã SHA-256 của file.

Vị trí mặc định giống quy ước file in của hệ thống pod-agent-system:

- design rộng hoặc cao tối đa 90% khổ (2700 x 3600 px trên khổ 3000x4000);
- nằm giữa theo chiều ngang;
- mép trên ở 440 px (11% chiều cao), tức vị trí ngực áo;
- luôn cách mép khổ ít nhất 150 px.

## Kết quả

- Tách nền: PNG RGBA 300 dpi, cùng kích thước ảnh gốc. Riêng sticker được nới thêm lề (viền + 3 px) để viền không bị cắt.
- Phóng to: PNG RGBA 300 dpi đúng khổ in (mặc định 3000x4000), nền trong suốt.
- `bao-cao.json` (tách nền) và `bao-cao-phong-to.json` (phóng to) ghi cho từng file các thông tin sau. File nào lỗi thì ghi lỗi và chạy tiếp file sau.
  - Tách nền: màu nền, có phải sticker không, độ dày viền đo được.
  - Phóng to: kích thước design, vị trí trên khổ, mô hình, chạy bằng CPU hay GPU.
  - Cả hai: số giây xử lý.
- Tool không bao giờ ghi đè ảnh gốc. Nếu thư mục ra trùng thư mục vào, file kết quả có đuôi `_tach-nen.png` hoặc `_phong-to.png`.

## Cách hoạt động

Tóm tắt (chi tiết trong [docs/thuat-toan-tach-nen.md](docs/thuat-toan-tach-nen.md)):

1. Đọc màu nền và mức nhiễu từ dải mép ảnh.
2. Loang từ mép ảnh qua các pixel giống màu nền, rồi qua bóng đổ (pixel xám nhạt và mịn). Khối xám có mép sắc, khối nhạt có vân (bọt sóng thêu) và nét mảnh không bị loang vào, nên không bị ăn mất.
3. Nhận sticker bằng nét cắt xám mờ chạy song song với nội dung mà phía trong là dải trắng. Độ dày viền là khoảng cách tới nét cắt.
4. Làm sạch mép: mỗi pixel mép được coi là pha trộn giữa màu nội dung và màu nền. Tool tính độ trong suốt theo tỉ lệ pha, rồi trả lại màu thật cho pixel. Nhờ vậy mép không còn ám trắng khi in lên áo tối.
5. Sticker: vẽ lại miếng giấy bằng cách nới đều nội dung và lấp các khe lõm hẹp, cho đường cắt trơn và mép khử răng cưa.

Phóng to (chi tiết trong [docs/thuat-toan-phong-to.md](docs/thuat-toan-phong-to.md)):

1. Cắt sát nội dung và tính kích thước vừa khổ in.
2. Loang màu design ra vùng trong suốt. Mô hình không thấy màu nền ẩn (thường là trắng), nên mép sau khi phóng không bị viền trắng.
3. Phóng phần màu bằng Real-ESRGAN theo từng ô có chồng mép, nên không lộ đường nối. Ô trong suốt hoàn toàn được bỏ qua.
4. Phóng kênh trong suốt bằng một mô hình nhanh, chỉ ở các ô có mép, cho mép sắc và trơn.
5. Thu về đúng kích thước, bỏ các pixel gần như trong suốt (để máy in không in vệt mờ), rồi đặt lên khổ.

## Giới hạn đã biết

- **Nội dung trắng hoặc xám nhạt chạm thẳng nền trắng mà không có nét viền** (ví dụ mây trắng không viền): màu sắc không phân biệt được với nền hay bóng, nên có thể bị ăn. Cách xử lý: dùng `--ai on` (AI giữ lại vùng nó chắc chắn là nội dung) hoặc sửa ảnh gốc.
- **Sticker không có nét cắt** (viền trắng trùng màu nền, không có đường xám): tool không tự nhận ra. Dùng `--mode sticker --border N`.
- **Chế độ `cutout` với sticker có phần design trắng chạm viền trắng:** mép phần trắng đó có thể hơi răng cưa. Chế độ mặc định (giữ viền) không bị.
- **Ảnh JPEG nén có bóng đổ:** có thể sót vài chấm bóng sát mép. Nên dùng PNG gốc.
- **Nền ảnh chụp, gradient hoặc hoa văn:** cần cài phần AI.
- **Phóng to ảnh quá nhỏ:** ảnh cần phóng hơn 4 lần (nội dung nhỏ hơn khoảng 700 px) vẫn ra file, nhưng phần vượt 4 lần chỉ phóng thường. Báo cáo sẽ ghi cảnh báo. Nên dùng ảnh gốc từ 1000 px trở lên.
- **Chữ rất nhỏ hoặc chi tiết li ti:** AI có thể vẽ lại hơi khác bản gốc. Nên xem ảnh xem trước trước khi đăng bán.

## Kiểm thử

```
python -m unittest discover -s tests -v
```

Test phần tách nền (`tests/test_bgremove.py`): bộ test tự sinh design giả lập có đáp án đúng từng pixel: đĩa màu viền đen, khối nhạt có vân (giống bọt sóng thêu), hình gai nhọn tạo khe hẹp, bong bóng trắng viền đen, khối xám nhạt không viền, chữ màu. Các biến thể gồm có hoặc không có bóng đổ, có hoặc không có viền sticker (10, 14, 16, 24 px), có nhiễu, nén JPEG, nền màu, ảnh đã trong suốt. Mỗi ca kiểm tra:

- độ trùng khớp vùng nội dung;
- số pixel thừa nằm ngoài nội dung (bóng, quầng, vụn);
- sai số màu ở mép khi đặt lên nền đen;
- khối nhạt có vân không bị ăn;
- độ dày viền đo được;
- viền sticker dựng lại trắng tinh và không còn bóng xám.

Test phần phóng to (`tests/test_upscale.py`) kiểm tra các điểm sau:

- kích thước và vị trí design trên khổ (ngực áo, giữa, lề trên);
- mép không ám màu nền ẩn khi in lên áo tối;
- alpha sạch;
- ảnh không có kênh trong suốt;
- ảnh đủ lớn thì không chạy AI;
- ảnh quá nhỏ thì có cảnh báo;
- chia ô không lộ đường nối;
- chạy trọn lệnh `phong_to.py` ra file 3000x4000, 300 DPI.

Đã chạy thử với Python 3.13, numpy 2.5, opencv-python-headless 5.1, scipy 1.18, Pillow 13, ncnn 1.0.20261020 và onnxruntime 1.32.

## Giấy phép mô hình

Mô hình phóng to là của dự án [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), giấy phép BSD-3-Clause, dùng thương mại được. Nguồn gốc từng file xem trong [models/README.md](models/README.md).
