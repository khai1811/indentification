# YOLO project

```
data/raw/images/      ảnh gốc
data/raw/labels/      nhãn YOLO (.txt, cùng tên với ảnh)
data/processed/       dataset do lệnh preprocess tạo ra
src/preprocessing/    chia dữ liệu, sinh data.yaml
src/train/            huấn luyện
src/inference/        nhận diện
src/visualization/    biểu đồ dataset, quá trình train, kết quả nhận diện
src/main.py           CLI
kaggle/               notebook train trên Kaggle (xem kaggle/README.md)
runs/                 kết quả train, infer và biểu đồ
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Sử dụng

```bash
python src/main.py preprocess --classes person car --val 0.2 --test 0.1
python src/main.py train --model yolo11n.pt --epochs 100 --batch 16
python src/main.py infer --weights runs/train/exp/weights/best.pt --source anh.jpg

# Vẽ biểu đồ vào runs/charts/, chọn một hoặc nhiều loại
python src/main.py visualize --data data/processed/data.yaml
python src/main.py visualize --run runs/train/exp --predictions runs/infer/exp

# Train tiếp khi bị ngắt giữa chừng
python src/main.py train --model runs/train/exp/weights/last.pt --resume
```

`preprocess --raw` nhận một thư mục dataset bất kỳ: nếu có sẵn `data.yaml` thì dùng luôn,
nếu không thì tìm `images/` và `labels/` rồi chia train/val/test.

Thứ tự trong `--classes` phải khớp với class id trong file nhãn. Có thể thay bằng
file `data/raw/classes.txt`, mỗi dòng một class.

## Tham số train

Lệnh `train` nhận mọi tham số train của Ultralytics, đúng tên trong
[tài liệu](https://docs.ultralytics.com/usage/cfg/). Danh sách được đọc từ bản đang cài.

```bash
python src/main.py train --optimizer AdamW --lr0 0.001 --cos_lr --mosaic 0.5 --freeze 10
python src/main.py train --amp False --cache disk --classes 0,2 --device 0,1

# Để cấu hình trong file YAML; tham số gõ trên CLI được ưu tiên hơn
python src/main.py train --cfg my_config.yaml --epochs 50
```

Khi `--resume`, Ultralytics chỉ cho đổi một số tham số (batch, device, workers...);
các tham số khác bị bỏ qua và có cảnh báo.

Mỗi thư mục trong `src/` có `cli.py` khai báo tham số, phần xử lý nằm ở file riêng.

Nếu chạy lại với cùng `--name`, thư mục kết quả được đánh số thêm (`exp-2`, ...).
Xem đủ tham số: `python src/main.py train --help`.
