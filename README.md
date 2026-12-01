# Data Preprocessing Project: Time Series and Text

Đồ án tiền xử lý dữ liệu cho hai loại dữ liệu: **chuỗi thời gian (Time Series)** và **văn bản (Text)**. Sản phẩm là một Jupyter Book song ngữ Việt–Anh, mỗi kỹ thuật được trình bày theo trình tự lý thuyết → triển khai → phân tích.

| | |
|---|---|
| Sinh viên | 'Nguyễn Khang Hy' |
| MSSV | `24127280` |
| GitHub Pages | `[nguyenkhanghy/data-preprocessing-project](https://github.com/nguyenkhanghy/data-preprocessing-project)` |

> **Trạng thái:** đang thực hiện. Các notebook chưa có kết quả thực nghiệm được ghi rõ trong từng notebook.

## 1. Mục tiêu

- Phần (a) Time Series: EDA, nội suy giá trị thiếu, kiểm định tính dừng, phân rã chuỗi, trích xuất đặc trưng thời gian, phát hiện bất thường, dự báo bằng Random Forest.
- Phần (b) Text: EDA và định luật Zipf, chuẩn hóa văn bản, so sánh tokenization, stop words, stemming/lemmatization, vector hóa văn bản.
- Mọi kết luận được dẫn từ kết quả thực nghiệm sinh ra bởi chính mã trong repository.

## 2. Dataset

| Phần | Dataset | Nguồn |
|---|---|---|
| (a) Time Series | Beijing PM2.5, dữ liệu theo giờ 2010–2014 | UCI Machine Learning Repository, id 381: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data (DOI 10.24432/C5JS49; license CC BY 4.0 theo trang UCI) |
| (b) Text | IMDB, phân loại cảm xúc nhị phân | Hugging Face: https://huggingface.co/datasets/stanfordnlp/imdb |

Dữ liệu thô **không** được đưa lên repository; mã tải dữ liệu nằm trong `src/data.py`.

## 3. Cấu trúc repository

```text
data-preprocessing-project/
├── README.md
├── requirements.txt          # toàn bộ thư viện (kèm requirements-book.txt)
├── requirements-book.txt     # chỉ Jupyter Book, dùng cho quy trình deploy
├── pyproject.toml
├── book/                     # nguồn Jupyter Book
│   ├── _config.yml, _toc.yml, index.md, references.md
│   ├── time_series/          # notebook 01–09
│   ├── text/                 # notebook 10–17
│   └── report/               # chương báo cáo
├── src/                      # mã dùng chung (config, data, ts_utils, text_utils)
├── data/raw, data/processed  # dữ liệu tải về và dữ liệu trung gian (không đưa lên Git)
├── results/                  # số liệu thực nghiệm dạng JSON/CSV
└── .github/workflows/deploy.yml
```

## 4. Cài đặt môi trường

Môi trường làm việc: Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.config               # in phiên bản Python và các thư viện đã cài
```

## 5. Tải và kiểm tra dữ liệu

Chạy từ thư mục gốc của repository:

```bash
python -m src.data beijing         # tải (nếu chưa có cache) và kiểm tra Beijing PM2.5
python -m src.data imdb            # tải (nếu chưa có cache) và kiểm tra IMDB
```

Nếu không tải tự động được Beijing PM2.5, tải tệp CSV từ trang UCI ở trên và lưu thành `data/raw/beijing_pm25/data.csv`.

## 6. Chạy notebook

Mở Jupyter và chạy notebook theo thứ tự 01 → 09 (Time Series) và 10 → 17 (Text) trong thư mục `book/`. Mỗi notebook tự nạp mã từ `src/`, nên có thể chạy độc lập. Seed cố định trong `src/config.py`.

Notebook được chạy trên máy cục bộ và lưu kèm kết quả; quy trình deploy không chạy lại notebook.

## 7. Build Jupyter Book

```bash
jupyter-book build book/
```

Kết quả nằm ở `book/_build/html/index.html`.

## 8. Triển khai (GitHub Pages)

Mỗi lần push lên nhánh `main`, GitHub Actions (`.github/workflows/deploy.yml`) build book và đăng lên GitHub Pages. Cần chọn Settings → Pages → Source: **GitHub Actions** trong repository.

## 9. Tài liệu tham khảo

Xem `book/references.md`.
