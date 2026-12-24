# Chạy trên Kaggle

- `hull_damage_detection.ipynb`: notebook, chỉ gọi CLI
- `pack_source.py`: đóng gói `src/` thành `source/yolo-src.zip`
- `source/`: dataset chứa mã nguồn, upload lên Kaggle
- `kernel-metadata.json`: cấu hình khi đẩy notebook bằng Kaggle CLI

## Cách 1: dùng web

1. Chạy `python kaggle/pack_source.py`.
2. Trên Kaggle, tạo dataset mới tên `yolo-src` và upload `kaggle/source/yolo-src.zip`.
3. Tạo notebook, import `kaggle/hull_damage_detection.ipynb`, bật GPU T4 và Internet.
4. Bấm Add Input để gắn `yolo-src` và `ship-hull-detection`.
5. Run All. Nếu Kaggle gắn dataset ở đường dẫn khác thì sửa `SOURCE` và `DATASET` trong notebook.

## Cách 2: dùng Kaggle CLI

Đăng nhập bằng `kaggle auth login` với tài khoản `khimchng`. Dùng tài khoản khác thì đổi tên này
trong `source/dataset-metadata.json`, `kernel-metadata.json` và notebook.

```bash
python kaggle/pack_source.py
kaggle datasets create -p kaggle/source   # chỉ lần đầu
kaggle kernels push -p kaggle
kaggle kernels output khimchng/hull-damage-detection -p kaggle/output
```

## Khi sửa code trong `src/`

```bash
python kaggle/pack_source.py
kaggle datasets version -p kaggle/source -m "update"
```

Trên web: mở dataset `yolo-src`, chọn New Version và upload lại file zip. Sau đó cập nhật
phiên bản dataset trong notebook.
