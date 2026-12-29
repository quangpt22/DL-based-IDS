# 1D-CNN cho CIC-IDS2017

Chép nguyên thư mục `models/cnn1d` vào repo DL-based-IDS. Dùng branch `models/cnn1d`. Chạy từ gốc repo. Không đưa dữ liệu, môi trường Python hoặc artifacts lên Git.

## Cài đặt trên Windows PowerShell

Dùng Python 3.11 hoặc 3.12. Nếu đã có môi trường của nhóm, chỉ cần cài requirements bằng Python của môi trường đó.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r models/cnn1d/requirements.txt
.\.venv\Scripts\python.exe -m pytest -q models/cnn1d/tests
```

Các lệnh dưới đây dùng biến PowerShell trỏ đến Python vừa cài.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m models.cnn1d.inspect_data
& $python -m models.cnn1d.run_all --dataset normal --validation-only
& $python -m models.cnn1d.run_all --resume
```

- Pytest chạy độc lập trên dữ liệu giả. Kiểm tra tích hợp ghi file vào thư mục tạm của pytest.
- Chạy thật cần data/data.py và data/processed_v1 của nhóm cùng các thư viện riêng của data.py. Module tìm load_split trong data rồi data.data. Không tự đọc CSV hay NPZ.
- inspect_data kiểm tra train và val của cả năm dataset. Nếu thiếu lớp hoặc sai tên Web Attack, kiểm tra lại phiên bản dữ liệu với người phụ trách.
- --validation-only chỉ tune và ghi tuning.json. Không dùng test để điều chỉnh cấu hình hoặc cách tính threshold.
- Không có `--resume`, mọi lượt tuning và huấn luyện bắt đầu từ epoch 1, bỏ qua checkpoint cũ và vẫn ghi checkpoint mới.
- Với --resume, chương trình kiểm tra mã lần chạy trong checkpoints/<dataset>/active.json trước khi dùng lại tuning, checkpoint và kết quả seed. Khi bắt đầu mới cả nhóm, các bộ chưa tới lượt cũng được đánh dấu chờ để không dùng nhầm kết quả cũ sau gián đoạn.
- Nếu mã Python trong models/cnn1d, cấu hình, dữ liệu train hoặc validation thay đổi, chương trình yêu cầu chạy mới. Nếu chỉ test thay đổi, kết quả đánh giá được tính lại. Không chạy hai tiến trình đồng thời trong cùng thư mục.
- Tệp cũ không có mã lần chạy vẫn đọc được để báo cáo nhưng không dùng để resume. Sao lưu results trước khi chạy, vì chạy mới hoặc resume thiếu trạng thái cục bộ sẽ ghi kết quả mới vào cùng đường dẫn.
- Mặc định chạy cả năm bộ. Để chạy riêng dùng --dataset với normal, zeroday_DDoS, zeroday_PortScan, zeroday_Web_Attack hoặc zeroday_Bot. Khi đó bảng tổng hợp có hậu tố tên dataset.
- Dùng --config đường_dẫn.yaml cho bản config riêng. device auto chọn CUDA nếu có, có thể đặt cpu. Giữ seed 0, 1, 2 cho lần chạy chính thức.

## Kết quả

Mỗi results/<dataset>/ có tuning.json, seed0.json đến seed2.json, training_seed*.png và confusion_matrix_seed*.csv. Ma trận có hàng là nhãn thật, cột là dự đoán. Với zero-day đây là ma trận open-set. JSON chứa lịch sử train, epoch tốt nhất, config, thời gian vòng học tính bằng giây, thứ tự nhãn, threshold và metric. Normal dùng threshold null. destination_breakdown đếm số flow, destination_fractions lưu tỉ lệ.

results/summary.csv có một hàng mỗi dataset, cột *_mean và *_std dùng độ lệch chuẩn mẫu qua ba seed. Các metric có cấu trúc lồng nhau nằm trong JSON. Với normal, kiểm tra tên key benign_false_positive_rate và attack_detection_rate khi ghép bảng nhóm.

Checkpoint ở artifacts/<dataset>/seed0/model.pt. Chỉ mở checkpoint tin cậy, dùng đúng thứ tự feature và scaler của dataset gốc. Ví dụ từ Python tại gốc repo

```python
from models.cnn1d.model import CNN1DClassifier
from models.cnn1d.inspect_data import load
from models.cnn1d.evaluate import score

d = load("zeroday_DDoS")
m = CNN1DClassifier.load("models/cnn1d/artifacts/zeroday_DDoS/seed0")
p = m.predict_proba(d["X_val"][:10])
pred = m.classes_[p.argmax(1)]
print(["SUSPICIOUS" if s > m.threshold else d["classes"][i]
       for i, s in zip(pred, score(p))])
```

## Đọc mã

1. inspect_data.py kiểm tra đầu vào. model.py định nghĩa CNN và ánh xạ global ID.
2. train.py huấn luyện, tuning.py chọn cấu hình theo macro-F1 trên validation của từng bộ.
3. evaluate.py chọn ngưỡng và tính metric. run_all.py điều phối, lưu kết quả và biểu đồ.

## Tái lập thí nghiệm Colab

Mở CNN1D_Training_Colab.ipynb, chọn GPU, chạy Run all và cấp quyền Drive. Kết quả trong repo lấy từ lần chạy full_v1_0ca7f3f2da48 trên CIC-IDS2017 processed_v1. Notebook ghi vào MyDrive/IDS_CNN1D. Giữ nguyên RUN_TAG và mã nguồn khi tiếp tục. Mỗi lượt giữ hai checkpoint luân phiên gồm trọng số, AdamW, lịch sử, trạng thái early stopping và RNG của Torch.

Trên máy cá nhân, hãy sao lưu thư mục results trước khi chạy mới. Git không chứa weights hoặc checkpoints. Lệnh --resume cần các tệp cục bộ này để bỏ qua các seed đã chạy. Không dùng lại artifacts hoặc checkpoints từ thí nghiệm khác.

Hai khối tích chập học tương tác giữa các cột lân cận. Adaptive pooling giữ kích thước đầu vào bộ phân loại cố định cho cả số cột chẵn và lẻ. Thứ tự cột không có cấu trúc không gian tự nhiên nên lợi ích của CNN cần được kiểm chứng. Loss dùng trọng số lớp của train. Tuning và early stopping dùng macro-F1 validation. Với zero-day, điểm nghi ngờ là 1 trừ xác suất lớn nhất. Ngưỡng tối đa hóa Youden J trên validation với mẫu dự đoán sai làm positive. Nếu một nhóm có dưới 30 mẫu, dùng ngân sách báo nhầm 1% trên nhóm đúng hoặc toàn bộ validation nếu không có mẫu đúng.
