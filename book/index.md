# Data Preprocessing Project

## Tiền xử lý dữ liệu chuỗi thời gian và văn bản / Time Series and Text Preprocessing

Đồ án thực hiện quy trình khám phá, tiền xử lý và phân tích hai loại dữ liệu:

- **Phần A – Time Series:** Bộ dữ liệu Beijing PM2.5 từ UCI Machine Learning Repository (Dataset ID: 381).
- **Phần B – Text:** Bộ dữ liệu IMDB từ Hugging Face (`stanfordnlp/imdb`).

**Sinh viên:** Nguyễn Khang Hy | **MSSV:** 24127280

### Giới thiệu

Đồ án tập trung nghiên cứu và triển khai các kỹ thuật tiền xử lý dữ liệu cho hai nhóm dữ liệu có đặc điểm khác nhau: dữ liệu chuỗi thời gian và dữ liệu văn bản. Nội dung bao gồm phân tích dữ liệu ban đầu, xử lý dữ liệu thiếu, khám phá đặc trưng, biến đổi dữ liệu, xây dựng biểu diễn đặc trưng và đánh giá kết quả bằng các phương pháp phù hợp.

Cuốn sách được trình bày song ngữ Việt–Anh: phần giải thích chính bằng tiếng Việt, giữ nguyên các thuật ngữ chuyên ngành bằng tiếng Anh; mã nguồn và tên biến sử dụng tiếng Anh.

### Cấu trúc và phương pháp thực hiện

Mỗi kỹ thuật được trình bày theo trình tự:

1. **Lý thuyết / Theory:** Giới thiệu mục tiêu, cơ sở lý thuyết và nguyên lý của kỹ thuật.
2. **Triển khai / Implementation:** Trình bày cách áp dụng kỹ thuật bằng Python và các thư viện được sử dụng.
3. **Phân tích / Analysis:** Đánh giá kết quả thực nghiệm, so sánh các phương pháp và thảo luận những hạn chế.

Các notebook được tổ chức thành hai phần chính:

- **Time Series Preprocessing:** Phân tích và tiền xử lý dữ liệu Beijing PM2.5, kiểm định tính dừng, phân rã chuỗi thời gian, phát hiện bất thường, xây dựng đặc trưng, dự báo bằng Random Forest và phân tích Granger causality.
- **Text Preprocessing:** Phân tích dữ liệu IMDB, chuẩn hóa văn bản, tokenization, stopword analysis, stemming và lemmatization, vectorization, Word2Vec và Sentence Transformer.

### Thực nghiệm và tái lập

Các notebook được thực thi trên dữ liệu thực tế trong môi trường Python cục bộ. Kết quả thực nghiệm được lưu trong các notebook và những tệp tổng hợp tương ứng trong thư mục `results/`.

Dữ liệu thô được quản lý riêng và không đưa trực tiếp vào Git repository. Mã nguồn, notebook, tài liệu và các kết quả tổng hợp cần thiết được lưu trong repository để phục vụ việc xây dựng và xem lại đồ án.

Quy trình triển khai GitHub Pages được sử dụng để build và xuất bản Jupyter Book. Việc build sách không thay thế cho quá trình thực thi notebook; kết quả thực nghiệm được tạo và kiểm tra riêng trước khi xuất bản.

### Mã nguồn / Source Code

Mã nguồn, Jupyter notebooks và lịch sử phát triển của đồ án được lưu tại:

[GitHub Repository – Data Preprocessing Project](https://github.com/nguyenkhanghy/data-preprocessing-project)