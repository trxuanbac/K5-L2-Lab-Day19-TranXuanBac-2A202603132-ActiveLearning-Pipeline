# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo.** Cả ba vòng dùng `yolo26n.pt` pretrained trên COCO, huấn luyện 50 epoch ở kích thước 640 với `freeze=23`. Mỗi vòng khởi tạo lại từ cùng bộ trọng số COCO và dùng toàn bộ nhãn train đã có đến vòng đó.
- **Bộ test.** 30 ảnh từ ba đoạn ghi R04, R05 và R06, mỗi đoạn 10 ảnh. Tổng cộng có 104 box gồm 85 `car`, 9 `truck` và 10 `pedestrian`. Nhãn test và mã SHA-256 được commit trước khi chạy baseline.
- **Cách chọn vòng 0.** Dùng `tools/al.py init --seed 42` để tạo danh sách có thể tái lập, lấy ảnh luân phiên từ bảy đoạn ghi của pool. Sáu đoạn đóng góp ba ảnh mỗi đoạn và R10 đóng góp hai ảnh. Giãn các ảnh cùng đoạn ít nhất ba giây để giảm trùng lặp và phủ nhiều tình huống ngay từ đầu.
- **Quy ước khi gán nhãn.** Áp dụng ngưỡng cao 16 px và vẽ sát phần nhìn thấy theo guideline. Pickup thùng thấp như ở `d19_037.jpg` mang lớp `car`. Với ảnh kéo rơ-moóc như `d19_220.jpg`, box chỉ bao phần xe kéo.

## 2. Kết quả từng phase

AP50 là diện tích dưới đường precision–recall của từng lớp ở ngưỡng IoU 0,50. mAP50 là trung bình AP50 của ba lớp có nhãn test. Precision, recall và F1 trong bảng dùng ngưỡng confidence 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.727 | 0.816 | 0.769 | 0.792 | 0.832 | 0.471 | 0.879 |
| round0 | 20 | 0.740 | 0.816 | 0.808 | 0.812 | 0.896 | 0.673 | 0.650 |
| round1 | 35 | 0.801 | 0.809 | 0.856 | 0.832 | 0.909 | 0.728 | 0.765 |
| round2 | 50 | 0.781 | 0.773 | 0.885 | 0.825 | 0.921 | 0.685 | 0.739 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 11 / 4 / 8 / 5 | `d19_167.jpg` có điểm bất định 0,9742. Rơ-moóc ở giữa ảnh che xe kéo. Dạng lưới và đèn phía sau khiến model có thể nhầm rơ-moóc với thân xe. |
| round2 | 15 / 15 | 40 / 6 / 2 / 4 / 7 | `d19_192.jpg` có điểm bất định 0,6823. Xe màu trắng ở nền bị người đi bộ và một xe khác che một phần. Pre-label có hai box gần trùng ở vùng này mang hai lớp `car` và `truck`. |

Điểm bất định lấy từ `results/round0/scores.csv` và `results/round1/scores.csv`. Số chỉnh sửa lấy từ `labels/round1.edits.json` và `labels/round2.edits.json`.

## 4. Phân tích

- **So với baseline COCO.** Ở vòng 2, mAP50 tăng từ 0,727 lên 0,781. AP50 của `car` tăng từ 0,832 lên 0,921, `truck` tăng từ 0,471 lên 0,685 và `pedestrian` giảm từ 0,879 xuống 0,739. `truck` cải thiện nhiều nhất, khoảng 0,213 điểm AP50, và vẫn có AP50 thấp nhất ở vòng 2. Bộ test có 9 box `truck`. Việc nhầm pickup với xe chở hàng có thể ảnh hưởng đáng kể đến kết quả lớp này. `pedestrian` là lớp duy nhất giảm so với baseline. Tập train cuối có 13 box người đi bộ, ít hơn 143 box `car`. Số mẫu ít và các ca khuất hoặc trong bóng râm có thể góp phần vào kết quả này.
- **Diễn biến giữa các vòng.** Vòng 1 có mAP50 cao nhất, 0,801. Từ vòng 1 sang vòng 2, recall tăng từ 0,856 lên 0,885 và precision giảm từ 0,809 xuống 0,773 ở confidence 0,25. Tổng số dự đoán sai tăng từ 21 lên 27 ở ngưỡng này. AP50 của `truck` và `pedestrian` cùng giảm, kéo mAP50 vòng 2 xuống 0,781.
- **Ví dụ bỏ sót.** Ở `d19_042.jpg`, vòng 2 bỏ sót người đi bộ bên phải, cạnh hàng cây. CSV không có dự đoán `pedestrian` ở vùng nhãn tại confidence từ 0,25. Người này nằm trong bóng râm và box chỉ rộng khoảng 12 px, nên model có ít chi tiết để phân biệt người với nền cây tối.
- **Ví dụ nhận nhầm.** Ở `d19_037.jpg`, vòng 2 dự đoán chiếc pickup là `truck` với confidence 0,502. Box dự đoán có IoU khoảng 0,957 so với box `car` đã duyệt. Thùng sau và móc kéo có thể khiến model nhầm pickup thùng thấp với xe chở hàng chuyên dụng. Hai ví dụ đối chiếu từ `labels/test.xml` và `results/round2/test_predictions.csv`.
- **Ảnh được chọn qua active learning.** Vòng 0 lấy mẫu theo seed và trải qua bảy đoạn ghi. Vòng 1 và 2 ưu tiên ảnh có dự đoán bất định, tập trung lần lượt vào năm và sáu đoạn ghi. Các ảnh như `d19_167.jpg` và `d19_192.jpg` có xe bị che, rơ-moóc hoặc nhiều xe chồng nhau, tạo cơ hội sửa những kiểu lỗi cụ thể của model.

## 5. Giới hạn

- Bộ test có 30 ảnh từ ba đoạn ghi. Các khung hình cùng đoạn có thể giống nhau về góc camera, bối cảnh và ánh sáng. Lớp `truck` và `pedestrian` có ít box test, nên một vài lỗi có thể làm AP50 thay đổi rõ. Các kết quả mô tả ba đoạn test này và cần thêm dữ liệu độc lập để đánh giá khả năng tổng quát.
- Dừng ở vòng 2 sau khi hoàn thành hai vòng active learning bắt buộc. `models/final.pt` lấy từ checkpoint vòng 2. Nếu có thêm hai giờ, bước tiếp theo là rà danh sách vòng 3, bổ sung ảnh có người đi bộ bị che hoặc trong bóng râm từ pool, và đo lại theo cấu hình hiện tại. Một tập đánh giá từ các đoạn ghi khác sẽ giúp kiểm tra khả năng tổng quát mà vẫn giữ nguyên bộ test Day 19.
