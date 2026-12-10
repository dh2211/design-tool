# Thuật toán tách nền design POD / sticker

Tài liệu này giải thích code trong `design_tool/bgremove.py`. Mỗi bước nêu nó làm gì, vì sao làm vậy, và ngưỡng mặc định.

## Bài toán

Design do AI vẽ thường nằm trên nền trắng gần như đồng màu. Trong ảnh có thể có thêm:

- **viền sticker:** một miếng giấy trắng bao quanh nội dung, mép ngoài là nét cắt xám mờ (lúc đứt quãng, lúc đậm lúc nhạt);
- **bóng đổ:** dải xám mờ, chuyển màu từ từ, nằm cạnh nội dung hoặc ngoài nét cắt;
- **nội dung nhạt:** bọt sóng thêu màu kem, mặt trăng nhạt, khối xám, chữ xám.

Đầu ra cần đạt bốn điều:

1. Không dính pixel nền ở mép. Nếu dính, khi in lên áo tối sẽ hiện quầng trắng hoặc xám.
2. Giữ đủ nội dung, kể cả phần nhạt.
3. Sticker có viền trắng đều, mép mịn, không còn nét cắt hay bóng xám.
4. Chạy được với file bất kỳ, không cần chỉnh tay từng file.

Các ký hiệu dùng bên dưới:

- **d** = độ lệch màu so với nền, tính theo kênh lệch nhiều nhất, từ 0 đến 255.
- **B** = màu nền.
- **noise** = mức nhiễu nền.

## 1. Đọc nền (`estimate_background`)

- Lấy dải mép ảnh dày 1% cạnh ngắn (ít nhất 2 px).
- Màu nền là trung vị các pixel trong dải. `share` là tỉ lệ pixel lệch không quá 16. `noise` là phân vị 95% độ lệch của các pixel đó.
- Nền coi là đồng màu khi `share ≥ 0.5`, và là nền sáng khi trung bình các kênh ≥ 180.
- Nếu ≥ 50% dải mép có alpha < 128 thì ảnh đã trong suốt sẵn. Khi đó tool chỉ dọn mép: bỏ quầng mờ cách lõi quá 1 px và bỏ mảnh vụn.
- Ngưỡng "giống nền" `tol = clip(2·noise + 10, 12, 40)`. Nền sạch cho tol = 12, ảnh nén nhiều nhiễu cho tol cao hơn.

## 2. Tách nền và bóng đổ (`segment_plain`)

**Nền ngoài R:** loang 4-liên thông từ mép ảnh qua các pixel có `d ≤ tol`. Loang 4-liên thông thì vùng nền không lọt được qua khe chéo 1 px của nét viền, nhưng vẫn vào được khe hẹp giữa tóc và lá.

**Bóng đổ** chỉ xét khi nền sáng. Một pixel là bóng khi thỏa cả hai điều kiện:

- **Xám nhạt (LN):** `tol < d ≤ 110` và gần như không màu. "Không màu" nghĩa là khoảng cách tới trục xám (đường nối đen với màu nền) không quá `ntol = max(5, 2·noise)`. Trước khi đo, ảnh được lọc trung vị 5×5 riêng kênh màu để khử nhiễu màu và khối màu của JPEG. Độ sáng không bị lọc.
- **Mịn:** `|Laplacian|` của ảnh xám đã làm mờ Gauss σ=1 không quá `stol = max(4, 1.5·noise)`. Bóng là dải chuyển màu đều nên gần 0. Mép nét, vân, chữ có mép sắc và nét cắt mảnh thì lớn.

**Khối xám phẳng có mép sắc** (`flat_gray_content`) là nội dung thật, ví dụ khối xám hay chữ xám to. Tool tìm vùng LN có độ dốc không quá `max(1.5, noise/2)` và diện tích ≥ `max(30, 2e-5·H·W)`. Vùng đó được coi là nội dung nếu vành 5 px quanh nó có ≥ 5% pixel sáng hơn hẳn (`d ≤ min(md − 8, md/2)`, với md là trung vị d của vùng). Lý do: bóng luôn tan dần vào nền, còn khối xám thì kết thúc đột ngột. Thiếu bước này, vùng loang sẽ đi từ bóng của một khối xám tràn vào chính khối đó.

**Loang qua chỗ rộng** (`flood_wide`): chỉ đi qua tâm các ô 3×3 mà cả 9 pixel đều đi được (nền, hoặc bóng mịn không thuộc khối xám phẳng). Vùng loang ghép với R, giữ phần chạm mép ảnh, rồi nới thêm 1 px vào pixel nền hoặc xám nhạt kề bên. Kết quả là **R2**. Yêu cầu "chỗ rộng" giúp vùng loang không chui qua khe 1–2 px, ví dụ chấm sáng ở mép khối nhạt.

## 3. Nhận diện sticker (`find_sticker`)

Viền trắng của sticker trùng màu nền, còn nét cắt thường đứt quãng, nên không dựa được vào việc nét cắt khép kín. Dấu hiệu dùng ở đây là: **quanh thân nội dung, ở cùng một khoảng cách, có nét xám mờ mà phía trong nó là màu trắng.**

1. **Thân nội dung:** phần không phải nền trong `~R2`. Riêng phần xám nhạt thì bỏ các dải mảnh ≤ 6 px (phép mở bán kính 3, tức nét cắt và chân bóng), nhưng giữ khối xám dày. Bỏ mảnh vụn. Gọi `dK` là khoảng cách từ mỗi pixel tới thân.
2. **Pixel nét cắt:** xám nhạt, `d > max(4, 2·noise + 2)`, ngoài thân, `dK ≥ 3`. Đi ngược về phía thân 2, 3 hoặc 4 px (theo hướng giảm `dK`) phải gặp pixel trắng. Điều kiện này loại bóng đổ, vì phía trong bóng là bóng hoặc nội dung chứ không phải dải trắng.
3. **support(t):** tỉ lệ pixel ở khoảng cách t (làm tròn, t ≥ 6) có pixel nét cắt trong vòng 1 px. Nếu đỉnh ≥ 0.35 thì ảnh là sticker. Mép trong của nét cắt là t nhỏ nhất có support ≥ 75% đỉnh (gọi là `t_in`). **Độ dày viền = t_in + 1**, tức tới giữa nét cắt. Lấy mép trong vì bóng ngay ngoài nét cắt có thể kéo đỉnh ra xa.
4. Khi đã là sticker, tool bỏ các phần sau khỏi nội dung:
   - phần dải trắng còn bị nét cắt bao kín, loang qua chỗ rộng từ pixel trắng sát mép trong nét cắt;
   - nét cắt: các đoạn dài ≥ 10 px ở `dK ≥ viền/2` (viền AI vẽ không đều), cộng 2 px xám nhạt quanh nó;
   - bóng ngoài nét cắt: xám nhạt ở `dK ≥ viền + 2`, nối với nền hoặc với nét cắt;
   - đoạn nét cắt vẽ đậm: thành phần mảnh, ≥ 90% xám thuần, dài ≥ `max(30, 2·viền)`, chạy song song phần dày của nội dung. "Song song" nghĩa là khoảng cách trung bình bằng 0.5–1.6 lần viền và độ lệch chuẩn không quá `max(2, 0.15·viền)`. Nét chuyển động hay tia sáng vẽ hướng ra ngoài không đạt điều kiện song song nên được giữ.

## 4. Lõi nội dung K

- K là phần còn lại. Bỏ mảnh vụn nhỏ hơn `max(24, 4e-6·H·W)` px.
- Bóc tối đa 2 px xám nhạt còn dính ở mép (chân bóng dốc sát nội dung) để bước 5 tính lại. Riêng quanh khối xám phẳng thì không bóc.
- **Vùng nền bị bao kín** (`--holes`): `keep` giữ (mặc định, vì có thể là nội dung trắng như lòng bong bóng chữ). `remove` xóa mọi vùng màu nền kín ≥ 50 px. `ai` chỉ xóa vùng mà AI cho xác suất nội dung < 0.35.
- **Túi nền** (`remove_pockets`): nền lọt vào đầu khe hẹp giữa lông, tóc hay lá nhưng vùng loang không tới được. Điều kiện để bỏ:
  - mảng màu nền ≤ `max(64, 1e-4·H·W)` px;
  - cách nền ngoài ≤ 3 px;
  - xung quanh tương phản rõ (trung vị d ≥ 40).

  Chấm sáng trong khối nhạt có xung quanh cũng nhạt nên được giữ.

## 5. Làm sạch mép (`refine_edges`)

Chỉ xét dải mép, gồm phần K sâu ≤ 2 px và phần ngoài K ≤ 1.5 px. Mỗi pixel I được coi là pha trộn giữa màu nội dung F và màu nền B: `I = α·F + (1 − α)·B`.

- **Chọn F:** thử mọi pixel K trong cửa sổ 7×7 có tương phản mạnh với nền (`|B − F| ≥ 40`). Với mỗi F, α là hình chiếu của `B − I` lên `B − F`, sai số là phần còn lại. Chọn F có `sai số − 0.15·|B − F|` nhỏ nhất (ưu tiên F tương phản mạnh).
- **Gán α:**
  - nếu sai số ≤ `max(20, 4·noise + 10)` thì dùng α vừa tính;
  - nếu pixel nằm ngoài K và không giải thích được thì α = 0 (là nền);
  - nếu pixel nằm trong K và không giải thích được thì α = 1 (nội dung thật, ví dụ khối nhạt).
- **Lõi cứng** là phần K sâu > 2 px hoặc có α ≥ 0.5. Pixel mờ cách lõi cứng quá 1 px được đặt về 0, vì đó là bóng hoặc quầng chứ không phải khử răng cưa. Pixel có α < 0.04 cũng về 0.
- **Khử màu nền:** `F_est = (I − (1 − α)·B) / α`, trộn với F theo α (α nhỏ thì tin F hơn). Mép bớt ám trắng khi in lên áo tối.

## 6. Dựng sticker (`build_sticker`)

- `core` = lấp lỗ vùng có α ≥ 0.5.
- Miếng giấy = `erode(dilate(core, 2w), w)`, tức nới đều nội dung w px rồi đóng các khe lõm bán kính w. Kết quả là đường cắt trơn như sticker thật, máy cắt cắt được.
- Alpha ở mép bằng `clip(khoảng cách vào trong − w, 0, 1)`, nên mép mịn và không răng cưa.
- Nội dung được phủ lên nền màu viền (mặc định trắng). Ảnh được nới lề `w + 3` px.

## 7. Nền không đồng màu (cần AI)

Áp dụng cho ảnh chụp, gradient hay hoa văn: dùng BiRefNet (ONNX, giấy phép MIT) qua onnxruntime.

- Vùng nội dung là nơi xác suất ≥ 0.5.
- Màu nền tại mỗi điểm mép lấy bằng trung bình vùng nền lân cận (nơi xác suất ≤ 0.1).
- Mép được làm sạch như bước 5.

Với ảnh nền trắng, AI chỉ dùng khi bật `--ai on`. Khi đó AI cứu lại những mảng nhạt bị coi là bóng mà nó chắc chắn là nội dung (xác suất trung bình ≥ 0.6). AI không dùng để cứu viền sticker, vì AI thường coi viền sticker là nội dung.

## Ngưỡng mặc định

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `tol` | `clip(2·noise + 10, 12, 40)` | giống màu nền |
| `light_tol` | 110 | xám nhạt tới mức này mới xét là bóng hoặc nét cắt |
| `ntol` | `max(5, 2·noise)` | "không màu" |
| `stol` | `max(4, 1.5·noise)` | "mịn" |
| support sticker | ≥ 0.35 | tỉ lệ chu vi có nét cắt |
| viền tối đa | 8% cạnh ngắn | |
| dải mép | 2 px trong, 1.5 px ngoài | |
| tương phản F | ≥ 40 | |
