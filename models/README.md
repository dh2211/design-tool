# Mô hình phóng to (Real-ESRGAN, chạy bằng ncnn)

Các mô hình đều của dự án [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
(tác giả Xintao Wang, giấy phép BSD-3-Clause, dùng thương mại được; xem
`LICENSE-Real-ESRGAN.txt`).

| Tên trong tool | File | Có sẵn trong repo? | Nguồn |
|---|---|---|---|
| `general` (mặc định) | `realesr-general-x4v3.param/.bin` | Có (2,4 MB) | Chuyển từ `realesr-general-x4v3.pth` + `realesr-general-wdn-x4v3.pth` (bản phát hành v0.2.5.0), trộn trọng số 0,5/0,5 như mức khử nhiễu mặc định của Real-ESRGAN. Chuyển bằng `tools/pth_to_ncnn.py`. |
| `fast` (phóng kênh trong suốt) | `realesr-animevideov3-x4.param/.bin` | Có (1,2 MB) | Nguyên bản trong gói `realesrgan-ncnn-vulkan-20220424` (v0.2.5.0). |
| `anime` | `realesrgan-x4plus-anime.param/.bin` | Không, tool tự tải khi cần | Gói `realesrgan-ncnn-vulkan-20220424-ubuntu.zip` (v0.2.5.0), kiểm tra mã SHA-256 trước khi dùng. |
| `best` | `realesrgan-x4plus.param/.bin` | Không, tool tự tải khi cần | Như trên. |

Tạo lại mô hình `general` (không cần PyTorch):

```
python tools/pth_to_ncnn.py realesr-general-x4v3.pth --mix realesr-general-wdn-x4v3.pth --strength 0.5 -o models/realesr-general-x4v3
```

Mã SHA-256 của file `.pth` gốc đã dùng:

- `realesr-general-x4v3.pth`: `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`
- `realesr-general-wdn-x4v3.pth`: `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca`
