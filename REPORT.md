# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603190
Link fork GitHub: https://github.com/44244432664/K5-L2-Lab-Day18-NguyenHaiDang-2A202603190-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce RTX 3060 Laptop, PyTorch 2.11.0+cu128.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Tập so cấu hình gồm 24 ảnh thật và tập train gồm 30 ảnh thật. Sau khi rà nhãn và chạy `labels`, tập so cấu hình có 101 box car, 33 box person; so với nhãn gán sẵn có 131 box giữ nguyên, 1 chỉnh, 2 thêm và 11 xóa. Tập train có 135 box car, 13 box person; có 145 box giữ nguyên, 0 chỉnh, 3 thêm và 32 xóa. Các số giữ, chỉnh, thêm, xóa là phép đối chiếu của công cụ với nhãn gán sẵn.

Một lỗi cần phân biệt là phần mui xe gắn camera ở sát mép dưới ảnh: tại `r030.jpg` đã bỏ một box car và tại `r056.jpg` đã bỏ hai box car chồng nhau trên phần mui; box của xe phía trước trong `r056.jpg` được giữ lại. Phần sát biên dễ bị nhầm thành một xe khác khi nhìn nhanh, nên cần đối chiếu ngữ cảnh và phần vật thể nhìn thấy. Kết quả rà được lưu trong hai XML và ảnh tổng quan `results/test_labels.jpg`, `results/train_labels.jpg`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 51.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.8 | 65.3 | 34.4 | 81.0 |
| synth_only | 49.0 | 50.9 | 47.0 | 100.0 |

Với `synth_only`, AP50 trên ảnh mô phỏng là 100.0 và trên ảnh thật là 49.0, nên gap bằng 100.0 − 49.0 = 51.0 điểm AP50. Trong `results/synth_only_misses.jpg`, ảnh `r028.jpg` có nhiều box đỏ bị bỏ sót, gồm xe bị che một phần ở mép phải; các xe chồng lấn có thể khiến việc phát hiện hoặc khớp box khó hơn, nhưng ảnh này không chứng minh nguyên nhân. Ảnh mô phỏng trong `results/synth_only_batch.jpg` có hình người và môi trường dựng, trong khi ảnh thật có ánh sáng và cảnh giao thông chụp thực tế. Hai tập đánh giá gồm những ảnh khác nhau, vì vậy gap là chênh lệch quan sát được giữa hai tập, không xác định riêng tác động của một yếu tố.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Giữ `real=1`, seed 0, 400 bước theo cấu hình, `imgsz=480` và `freeze=10` cho các lượt. Không dùng bộ lọc điều kiện hay danh sách loại: toàn bộ 448 ảnh synthetic đủ điều kiện, trong đó xem mẫu sáu ảnh cho mỗi tổ hợp ngày/đêm, mưa, sương; đây không phải kiểm tra bằng mắt toàn bộ 448 ảnh. Theo thứ tự chọn cố định của seed 0, nhóm 100 ảnh là tập con của nhóm 200 ảnh.

Lượt `mix_200` thêm 200 ảnh synthetic với giả thuyết tăng độ đa dạng có thể cải thiện ảnh thật. AP50 đạt 64.0, tăng 14.2 điểm so với `real_only`; tiếp theo giảm số synthetic để so lượng. `mix_100` dùng 100 ảnh, đạt 59.2, thấp hơn `mix_200` 4.8 điểm; tiếp theo giữ cùng nhóm ảnh và thử lật ngang để đo riêng augmentation đơn giản.

Lượt `mix_100_flip` thêm `fliplr=0.5`, dự kiến giúp model thích nghi với hướng đối tượng; AP50 đạt 66.6, tăng 7.4 điểm so với `mix_100`. Trong `results/mix_100_flip_batch.jpg`, xe và người vẫn nhận ra được và các box hiển thị bám theo vật thể sau lật. Tiếp theo thêm mosaic để thử augmentation nâng cao. `mix_100_flip_mosaic` thêm `mosaic=0.5`, với giả thuyết ghép cảnh có thể giúp học vật nhỏ; AP50 đạt 63.2, giảm 3.4 điểm so với chỉ lật. Ảnh `results/mix_100_flip_mosaic_batch.jpg` có cảnh ghép, vật ở rìa bị cắt và bố cục đường không liên tục; các box nhìn thấy có vẻ bám theo phần vật hiển thị. Đây chỉ là ảnh mẫu của batch, không chứng minh mọi ảnh biến đổi đều đúng. Do điểm chung thấp hơn, chưa chọn thêm mosaic.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.8 | 65.3 | 34.4 | 53.0 | 71.0 | 81.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 49.0 | 50.9 | 47.0 | 38.1 | 92.7 | 100.0 |
| mix_100_flip | 30+100+0 | 400 | 480 | 10 | 66.6 | 69.8 | 63.4 | 59.7 | 80.0 | 100.0 |
| mix_200 | 30+200+0 | 400 | 480 | 10 | 64.0 | 70.4 | 57.5 | 59.0 | 79.8 | 100.0 |
| mix_100_flip_mosaic | 30+100+0 | 400 | 480 | 10 | 63.2 | 71.2 | 55.3 | 60.4 | 75.0 | 99.8 |
| mix_100 | 30+100+0 | 400 | 480 | 10 | 59.2 | 67.7 | 50.8 | 55.2 | 77.1 | 100.0 |

Chọn `mix_100_flip` theo AP50 chung cao nhất trên 24 ảnh thật: 66.6, cao hơn `real_only` 16.8 điểm AP50. So với baseline, AP50 car tăng từ 65.3 lên 69.8 và person tăng từ 34.4 lên 63.4. Mosaic có AP50 car cao hơn cấu hình được chọn (71.2 so với 69.8), nhưng AP50 person thấp hơn (55.3 so với 63.4), nên có sự đánh đổi giữa hai lớp.

Các cấu hình đều được chọn và so trên cùng 24 ảnh thật, nên kết quả có thể nhạy với mẫu nhỏ và việc thử nhiều lượt; chưa có kết quả trên tập chấm riêng của Coach. Mỗi cấu hình chỉ chạy một seed. Công cụ làm tròn ngân sách bước thành cả epoch: `mix_200` chạy 406 batch, các cấu hình 130 ảnh chạy 408 batch, và số lần mỗi ảnh được thấy khác nhau. Vì vậy không thể quy toàn bộ khác biệt giữa hai lượng synthetic chỉ cho số ảnh.
