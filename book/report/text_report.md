# Báo cáo tiền xử lý văn bản (IMDB) / Text Preprocessing Report

## Tóm tắt (Abstract)

Báo cáo trình bày quy trình tiền xử lý và biểu diễn văn bản trên 50.000 đánh giá phim của IMDB (25.000 huấn luyện, 25.000 kiểm tra; hai lớp cân bằng), theo trình tự: phân tích khám phá, chuẩn hóa, tokenization, stop words, stemming/lemmatization và vector hóa. Với mỗi kỹ thuật, báo cáo nêu mục tiêu, cách đo, kết quả và điều kiện để kết quả đó đúng.

Các kết luận chính (notebook 11–17):

1. Phần lớn "độ bẩn" của dữ liệu nằm ở thẻ HTML (58,7% văn bản, hầu như toàn bộ là thẻ `<br />`) và ở khác biệt chữ hoa/chữ thường và dấu câu; URL, mention và hashtag gần như không xuất hiện và không ảnh hưởng đo được.
2. Chuẩn hóa làm từ vựng giảm 71,4% (280.617 xuống 80.174 từ khác nhau), trong đó bước bỏ ký tự đặc biệt chiếm phần lớn và cũng là bước cải thiện độ chính xác nhiều nhất của hồi quy logistic (+1,0 điểm phần trăm).
3. BPE tự cài đặt (8.000 phép hợp nhất) cho từ vựng nhỏ hơn mức từ khoảng 10 lần, không có ký hiệu chưa biết, với chuỗi dài hơn khoảng 16%.
4. **Không có kỹ thuật nào trong stop words, stemming hay lemmatization cải thiện nhất quán mọi mô hình:** loại stop words cải thiện rõ Naive Bayes nhưng không cải thiện hồi quy logistic; stemming làm Naive Bayes kém đi.
5. Phân tích 123 văn bản trùng giữa train và test cho thấy kết luận về các kỹ thuật không đổi; chỉ chỉ số OOV mức câu bị ảnh hưởng đáng kể.
6. Về biểu diễn: thêm bigram làm số chiều tăng khoảng 5,6 lần (27.965 lên 156.427) nhưng tăng độ chính xác của SVM tuyến tính 2,8 điểm phần trăm (0,8767 lên 0,9046); thêm trigram chỉ tăng thêm 0,26 điểm phần trăm. Không biểu diễn nào (BoW, TF-IDF, Word2Vec tự cài đặt, Sentence Transformer) tách được hai lớp theo hình học cosine (Silhouette theo nhãn thật không quá 0,069), và các chỉ số không giám sát này **không dự đoán được** độ chính xác phân loại.
7. Sentence Transformer tiền huấn luyện (`all-MiniLM-L6-v2`, không tinh chỉnh) đạt 0,8141 trên test, thấp hơn TF-IDF 1–2-gram (0,9046) khoảng 9 điểm phần trăm và thấp nhất trong sáu biểu diễn đã thử; độ chính xác giảm theo độ dài văn bản (khoảng 40% văn bản test bị cắt ở 256 token). Kết quả chỉ áp dụng cho mô hình nhỏ, không tinh chỉnh, cùng bộ phân loại tuyến tính.

## 1. Giới thiệu và câu hỏi nghiên cứu

Tiền xử lý văn bản thường được thực hiện theo một chuỗi bước quen thuộc, nhưng tác động của từng bước phụ thuộc dữ liệu và mô hình phía sau. Báo cáo trả lời các câu hỏi sau, mỗi câu bằng thực nghiệm có kiểm soát:

- **C1.** Dữ liệu IMDB có những đặc điểm gì cần xử lý (độ dài, nhiễu HTML, ký tự lạ, phân phối từ, trùng lặp)?
- **C2.** Mỗi bước chuẩn hóa thay đổi từ vựng, độ dài và chất lượng phân loại bao nhiêu? Bước nào có thể bỏ?
- **C3.** Các chiến lược tokenization (từ, câu, ký tự, subword BPE) khác nhau thế nào về kích thước từ vựng, OOV, độ dài chuỗi và chi phí?
- **C4.** Loại stop words, stemming và lemmatization có luôn cải thiện kết quả không?
- **C5.** Các biểu diễn BoW, TF-IDF (n-gram), Word2Vec và Sentence Transformer khác nhau thế nào về số chiều, độ thưa, cấu trúc không gian và hiệu năng?

## 2. Dữ liệu và phương pháp luận chung

**Dữ liệu.** IMDB (`stanfordnlp/imdb`, Hugging Face): `train` 25.000 và `test` 25.000 văn bản, mỗi split 12.500 `neg` và 12.500 `pos`; thêm 50.000 văn bản không nhãn (`unsupervised`), chỉ dùng để đếm trùng lặp. Báo cáo **không trích dẫn nội dung** các bài đánh giá (điều kiện sử dụng và công bố của dataset chưa được xác minh); chỉ có số liệu tổng hợp, danh sách từ và câu ví dụ do dự án tự viết.

**Nguyên tắc kiểm soát rò rỉ và lựa chọn.**
- Từ vựng, BPE, idf, Word2Vec và mọi bộ vector hóa chỉ học trên train; bộ vector hóa của các mô hình đánh giá được fit **bên trong từng fold** (ngoại lệ: idf của TF-IDF khi chọn $C$ ở notebook 17, xem mục 3.7).
- Mọi lựa chọn (bước chuẩn hóa, danh sách stop words, phương pháp stemming) được thực hiện bằng cross-validation **chỉ trên train**, theo **quy tắc khai báo trước khi chạy**. Test chỉ dùng để báo cáo.
- Cross-validation dùng `StratifiedGroupKFold` 5 fold với nhóm là mã băm văn bản gốc (các bản sao thừa không rơi vào cả fold huấn luyện lẫn kiểm tra), cùng một bộ fold ở mọi notebook (so sánh ghép cặp). Hai mô hình đánh giá: Naive Bayes đa thức trên số đếm (NB) và hồi quy logistic trên TF-IDF (LR).
- Ngưỡng 0,001 độ chính xác (0,1 điểm phần trăm) dùng trong các quy tắc chọn là **lựa chọn của dự án**, nhỏ hơn dao động giữa các fold (độ lệch chuẩn khoảng 0,004–0,007); nó không phải kiểm định thống kê.

**Văn bản trùng giữa train và test.** Có 123 văn bản trùng chính xác (123 dòng ở mỗi bên). Kết quả chính luôn dùng **split chính thức nguyên vẹn**; hai phân tích độ nhạy được báo cáo song song: **S1** (bỏ 123 dòng test trùng khi đánh giá) và **S2** (bỏ 123 dòng trùng khỏi train khi học từ vựng).

## 3. Kết quả

### 3.1 Phân tích khám phá (notebook 11)

| Nội dung | Kết quả |
|---|---|
| Độ dài văn bản (số từ, trung vị) | `neg` 174 và `pos` 174; trung bình 230,9 và 236,7; Mann–Whitney p = 0,655, rank-biserial = 0,003 |
| Độ dài (số ký tự, trung vị) | `neg` 976,5 và `pos` 982; p = 0,876 |
| Train so với test | trung vị 174 và 172 từ; KS D = 0,0158 (p = 0,0037): khác biệt có ý nghĩa thống kê nhưng nhỏ |
| Thẻ HTML | 58,67% văn bản; thẻ `br` có 101.870 lần xuất hiện, mọi thẻ khác không quá 14 lần; biểu thức HTML tổng quát và chặt cho cùng kết quả (14.667 văn bản) |
| Thực thể HTML | 7 văn bản (0,028%) |
| Ký tự ngoài ASCII | 9,39% văn bản; theo số lần xuất hiện: chữ cái 43,8%, **nhóm ký tự điều khiển và định dạng (C) 43,3%**, chủ yếu là các ký tự điều khiển C1 (U+0096, U+0085, U+0097), dấu câu 6,6%, ký hiệu 5,8% |
| Hashtag-like / mention / URL | 232 / 9 / 103; trong 232 chuỗi giống hashtag có 214 chuỗi **chỉ gồm chữ số** (ví dụ xếp hạng) |
| Số và điểm đánh giá | 33,9% văn bản có token là số; 7,9% có dạng `x/y` |
| Từ vựng (tokenizer EDA) | 80.085 từ khác nhau, 5.806.464 token; 38,3% số từ chỉ xuất hiện một lần; TTR toàn bộ 0,0138 |
| TTR ở cùng số token (khoảng 500.000) | `neg` 0,0521 ± 0,0004; `pos` 0,0546 ± 0,0004; TTR theo văn bản: trung vị 0,6585 và 0,6514 (p = 1,7·10⁻⁹, rank-biserial = 0,044); Spearman giữa độ dài và TTR theo văn bản là −0,813 |
| Zipf | hệ số $s$ theo khoảng hạng: 0,898 (1–100), **1,057** (10–1.000; $R^2=0{,}999$; khoảng tin cậy 95% 1,055–1,059), 1,236 (100–10.000), 1,616 (toàn bộ; $R^2=0{,}975$); `neg` 1,073 và `pos` 1,052 ở khoảng 10–1.000 |

**Diễn giải.** Hai lớp có phân phối độ dài gần như giống nhau (không khác biệt có ý nghĩa), nên độ dài không phải tín hiệu phân loại. Nhiễu HTML là thẻ ngắt dòng, nên bước loại thẻ là vệ sinh dữ liệu và không cần thận trọng với văn bản bị cắt nhầm (biểu thức chặt và tổng quát trùng nhau). Ký tự ngoài ASCII phần lớn là ký tự điều khiển và chữ có dấu; giả thuyết (chưa kiểm tra) là dấu hiệu của lỗi mã hóa ký tự ở nguồn. Phần lớn chuỗi giống hashtag là số xếp hạng chứ không phải hashtag, nên quy tắc chỉ xóa hashtag bắt đầu bằng chữ cái là cần thiết để không xóa nhầm thông tin. Hệ số Zipf quanh 1 ở vùng hạng giữa (10–1.000) và tăng dần ở phần đuôi, phù hợp với đường rank–frequency cong xuống ở các hạng thấp (phần đuôi có nhiều từ hiếm). TTR của hai lớp khác nhau nhẹ khi kiểm soát độ dài, nhưng TTR phụ thuộc mạnh vào độ dài văn bản (tương quan −0,81), nên so sánh TTR phải ở cùng số token.

**Trùng lặp** (cũng thuộc notebook 11): train có 96 bản sao thừa (92 văn bản lặp), test 199 (191), `unsupervised` 493 (482). Có 123 văn bản trùng giữa train và test; **cả 123 văn bản có nhãn giống nhau** ở hai split; 95 thuộc `neg` và 28 thuộc `pos` ở phía test; độ dài của chúng tương tự phần còn lại (trung vị 170 và 172 từ; p = 0,753). Khi khớp sau chuẩn hóa nhẹ vẫn là 123, nên không có trùng lặp ẩn thêm ở mức này. Bỏ các dòng trùng khỏi test để lại 12.405 `neg` và 12.472 `pos`. Số văn bản trùng với `unsupervised` là 354 (train) và 266 (test).

### 3.2 Chuẩn hóa văn bản (notebook 12)

Pipeline tám bước: `html`, `lower`, `url`, `mention`, `hashtag`, `special`, `numbers`, `whitespace`, mỗi bước có điều kiện cụ thể (chỉ xóa thẻ HTML thật; hashtag phải bắt đầu bằng chữ; số chỉ khi cả token là số; dấu nháy đơn giữ giữa hai chữ cái; chữ có dấu đưa về ASCII).

| Giai đoạn cộng dồn | từ khác nhau | giảm so với bước trước | giảm so với thô |
|---|---|---|---|
| thô (tách khoảng trắng) | 280.617 | – | – |
| `html` | 264.854 | −5,62% | −5,62% |
| `lower` | 236.053 | −10,87% | −15,88% |
| `url`, `mention`, `hashtag` | 235.961 | −0,04% tổng cộng | −15,91% |
| `special` | 80.739 | **−65,78%** | −71,23% |
| `numbers` | 80.174 | −0,70% | **−71,43%** |
| `whitespace` | 80.174 | 0 | −71,43% |

Độ dài trung bình sau toàn bộ pipeline là 232,2 token (thô: 233,8), trung vị 173; thống kê Kolmogorov–Smirnov giữa phân phối độ dài trước và sau mỗi bước không quá 0,010.

**Ablation (CV 5 fold trên train).** Độ chính xác LR tăng từ 0,8796 (thô) lên 0,8903 (đầy đủ); bước `special` đóng góp nhiều nhất cho LR (0,8834 lên 0,8932 khi thêm vào), còn bước `numbers` làm LR giảm nhẹ (0,8932 xuống 0,8903). NB gần như không đổi (0,8436 thô; 0,8437 đầy đủ). Theo quy tắc đã khai báo (loại một bước tùy chọn chỉ khi bỏ nó tăng độ chính xác ở **cả** hai mô hình thêm ≥ 0,001), **không bước nào bị loại**: bỏ `numbers` tăng LR 0,0029 nhưng chỉ tăng NB 0,0008; bỏ `special` làm LR giảm 0,0074; biến thể giữ `!` và `?` làm NB giảm 0,0012. Các bước `url`, `mention`, `hashtag` có tác động bằng 0 hoặc dưới 0,0001 (đề yêu cầu báo cáo bước không có tác động). Cấu hình cuối: đầy đủ tám bước, `keep_punct = ''`; độ chính xác CV của cấu hình này là NB 0,8437 và LR **0,8903**.

**Diễn giải.** Bước làm từ vựng giảm nhiều nhất (`special`, −65,8%) không chỉ gộp biến thể mà còn tách dấu câu dính vào từ ("great!" và "great" trở thành một); với biểu diễn thưa, đó là phần lợi chính, nên LR hưởng lợi rõ. Ngược lại, bước `numbers` loại cả điểm đánh giá ("10/10"), một tín hiệu cảm xúc, nên làm LR kém đi; kết quả này gợi ý một biến thể giữ riêng số điểm (chưa thử). Việc quyết định giữ `numbers` là kết quả của quy tắc có ngưỡng cố định chứ không phải bằng chứng mạnh rằng nó có lợi.

### 3.3 So sánh tokenization (notebook 13)

BPE tự cài đặt (chỉ mục ngược và heap lười), kiểm chứng bằng cách so với cài đặt ngây thơ (120 phép hợp nhất trùng hoàn toàn) và bằng việc mã hóa tái tạo đúng kết quả huấn luyện. OOV học từ vựng trên train, đo trên test chính thức.

| Chiến lược | từ vựng (train) | OOV token | OOV type | độ dài trung bình (test) | thời gian |
|---|---|---|---|---|---|
| từ, tách khoảng trắng (tham chiếu) | 80.174 | 1,00% | 38,07% | 226,97 | 1,7 s |
| từ, NLTK | 73.965 | 0,90% | 36,50% | 231,42 | 29,8 s |
| câu, NLTK | 302.622 | 96,71% | 98,66% | 12,21 | 14,4 s |
| ký tự | 38 | 0% | 0% | 1.233,57 | 3,4 s |
| BPE, 8.000 phép hợp nhất | 8.073 | UNK 0% | – | 263,86 | 6,2 s |

Quét BPE: số subword mỗi văn bản giảm từ 448,8 (500 phép hợp nhất) xuống 236,2 (32.000); số subword mỗi từ OOV mức từ giảm từ 4,52 xuống 2,59, trong khi từ đã biết cần 1,95 đến 1,03.

**Diễn giải.** Ba đại lượng (từ vựng, độ dài, OOV) không thể cùng nhỏ: ký tự đổi OOV lấy chuỗi dài gấp khoảng 5 lần từ; từ giữ chuỗi ngắn nhưng còn OOV; BPE nằm giữa và có thể điều chỉnh. Mức từ có 1,0% token OOV nhưng 38,1% số từ khác nhau là OOV, tức OOV nằm ở đuôi hiếm; giữ 50.000 từ phổ biến nhất chỉ làm OOV token tăng từ 1,0% lên 1,4%. OOV mức câu gần như tuyệt đối, và điều đó là bản chất của đơn vị này chứ không phải lỗi. NLTK giảm nhẹ OOV (1,00% xuống 0,90%) nhờ tách dạng rút gọn, nhưng thời gian gấp khoảng 18 lần. **Độ nhạy:** 123 văn bản trùng chỉ làm OOV mức câu đổi đáng kể (96,71% lên khoảng 97,22% ở cả S1 và S2); với mức từ, ký tự và BPE chênh lệch không quá 0,01 điểm phần trăm, nên thứ hạng giữa các chiến lược không đổi.

### 3.4 Stop words (notebook 14)

Năm cấu hình: không loại, danh sách NLTK, danh sách NLTK giữ lại 21 từ phủ định, danh sách scikit-learn, và 100 từ phổ biến nhất theo dữ liệu.

| Danh sách | token bị loại | từ vựng | độ chính xác NB (CV) | độ chính xác LR (CV) | NB test | LR test |
|---|---|---|---|---|---|---|
| không loại | 0% | 80.174 | 0,8437 | 0,8903 | 0,8130 | 0,8893 |
| NLTK | 48,3% | −0,23% | 0,8589 (+0,0152) | 0,8912 (+0,0009) | 0,8256 | 0,8881 |
| NLTK giữ từ phủ định | 47,0% | −0,21% | 0,8582 (+0,0145) | 0,8914 (+0,0012) | 0,8266 | 0,8882 |
| scikit-learn | 52,9% | −0,39% | 0,8539 (+0,0102) | 0,8890 (−0,0013) | 0,8210 | 0,8842 |
| 100 từ phổ biến nhất | 50,5% | −0,12% | 0,8590 (+0,0153) | 0,8862 (−0,0041) | 0,8243 | 0,8814 |

**Mutual Information** giữa từ và nhãn: danh sách NLTK làm mất 3,1% tổng MI; MI trung bình trên toàn từ vựng **giảm** (không tăng) từ 9,5·10⁻⁵ xuống khoảng 9,2·10⁻⁵ vì từ bị loại mang nhiều thông tin hơn trung bình (khoảng 13 lần). Các từ phủ định nằm trong nhóm thông tin cao nhất: `no` hạng 12, `don't` hạng 38 trên 80.174 từ, và đều nghiêng về lớp `neg`.

**Diễn giải.** Loại stop words **cải thiện rõ và nhất quán Naive Bayes** (+1,0 đến +1,5 điểm phần trăm ở cả 5 fold, lặp lại trên test) nhưng **không cải thiện hồi quy logistic** (thay đổi từ −0,0041 đến +0,0012; trên test LR kém đi ở cả bốn danh sách). Giả thuyết (chưa kiểm tra): NB cộng log-xác suất trên mọi token nên khoảng một nửa số token là từ chức năng tạo ra nhiều số hạng nhỏ; LR với TF-IDF đã hạ trọng số từ phổ biến. Giữ từ phủ định không tạo khác biệt đo được (NB −0,0007, LR +0,0002), dù MI của chúng cao. Theo quy tắc đã khai báo (cần tăng ≥ 0,001 ở cả hai mô hình) stop words **không được nhận** vào pipeline; kết quả nằm sát ngưỡng (ứng viên NLTK có ΔLR = +0,00092) và phụ thuộc vào việc chọn ứng viên theo trung bình hai mô hình.

### 3.5 Stemming và lemmatization (notebook 15)

| Phương pháp | từ vựng | giảm từ vựng | Collision Rate | LR (CV) | NB (CV) | LR test | NB test |
|---|---|---|---|---|---|---|---|
| không biến đổi | 80.174 | – | – | 0,8903 | 0,8437 | 0,8893 | 0,8130 |
| Porter | 56.754 | 29,2% | 44,2% | 0,8889 | 0,8398 | 0,8865 | 0,8063 |
| Snowball | 49.899 | 37,8% | 57,2% | 0,8888 | 0,8400 | 0,8868 | 0,8042 |
| WordNet (danh từ) | 72.596 | 9,5% | 18,8% | 0,8914 | 0,8426 | 0,8870 | 0,8109 |
| WordNet (nhiều loại từ) | 64.031 | 20,1% | 32,1% | 0,8888 | 0,8416 | 0,8860 | 0,8088 |

Độ bao phủ của WordNet: 53,8% số từ khác nhau và 71,2% số token của train.

**Diễn giải.** Mức gộp: Snowball > Porter > WordNet (nhiều loại từ) > WordNet (danh từ). Nhóm từ lớn nhất của stemmer gộp các từ khác nghĩa (ví dụ gom "organs" với "organization", "animal" với "animation", "general" với "generous"): dấu hiệu của over-stemming. **Mức gộp cao không đi cùng độ chính xác cao**: Porter và Snowball làm NB kém đi ở cả 5 fold (khoảng −0,004) và hướng này lặp lại trên test; WordNet gần như trung tính. Hai biến thể WordNet khác nhau chỉ ở cách chọn loại từ nhưng khác nhau rõ về mức gộp (giảm từ vựng 9,5% so với 20,1%), cho thấy vai trò của thông tin loại từ (POS); chưa thử bộ gán nhãn POS theo ngữ cảnh. Theo quy tắc đã khai báo, stemming và lemmatization **không được nhận** vào pipeline; ứng viên WordNet (danh từ) nằm sát ngưỡng ở cả hai mô hình (ΔLR = +0,00116 và ΔNB = −0,00104).

### 3.6 Vector hóa: BoW, TF-IDF, Word2Vec (notebook 16)

Năm biểu diễn được xây trên văn bản chuẩn hóa đầy đủ (không loại stop words, không stemming, theo quyết định ở mục 3.4 và 3.5): BoW 1-gram (`min_df=2`), TF-IDF 1-gram, 1–2-gram và 1–3-gram (`min_df=5`, `sublinear_tf=True`), và Word2Vec (skip-gram với negative sampling **tự cài đặt** bằng NumPy, 100 chiều, mean pooling). Mọi bộ vector hóa và Word2Vec chỉ học trên train. Cosine Similarity, Silhouette, K-Means và ARI tính trên **mẫu con 5.000 văn bản của train** (2.500 mỗi lớp), t-SNE trên 3.000 văn bản, seed 42; cùng mẫu con này được dùng lại ở notebook 17. Vì `min_df` của BoW (2) và TF-IDF (5) được khai báo khác nhau, số chiều của BoW và TF-IDF 1-gram không so sánh trực tiếp.

**Số chiều và độ thưa (train).**

| Biểu diễn | Số chiều | Phần tử khác 0 mỗi văn bản | Sparsity Ratio |
|---|---|---|---|
| BoW 1-gram (`min_df=2`) | 47.099 | 138,65 | 0,99706 |
| TF-IDF 1-gram (`min_df=5`) | 27.965 | 136,60 | 0,99512 |
| TF-IDF 1–2-gram (`min_df=5`) | 156.427 | 288,14 | 0,99816 |
| TF-IDF 1–3-gram (`min_df=5`) | 263.538 | 353,47 | 0,99866 |
| Word2Vec mean (100 chiều) | 100 | 100,00 | 0,00000 |

Với 1–3-gram, nâng `min_df` từ 2 lên 5, 10 và 20 làm số đặc trưng giảm từ 919.046 xuống 263.538, 122.780 và 59.443.

**Cấu trúc không gian (mẫu 5.000 văn bản).**

| Biểu diễn | Cosine cùng lớp | Cosine khác lớp | Hiệu | p hoán vị | Silhouette (nhãn thật) | Silhouette (K-Means, $k=2$) | ARI (K-Means so với nhãn) |
|---|---|---|---|---|---|---|---|
| BoW 1-gram | 0,53592 | 0,53263 | 0,00329 | 0,00498 | 0,00704 | 0,11979 | 0,00385 |
| TF-IDF 1-gram | 0,06778 | 0,06540 | 0,00238 | 0,00498 | 0,00255 | 0,00571 | 0,05703 |
| TF-IDF 1–2-gram | 0,02825 | 0,02706 | 0,00119 | 0,00498 | 0,00122 | 0,00275 | 0,02528 |
| TF-IDF 1–3-gram | 0,02071 | 0,01979 | 0,00093 | 0,00498 | 0,00095 | 0,00216 | 0,04341 |
| Word2Vec mean | 0,96180 | 0,95863 | 0,00317 | 0,00498 | 0,06883 | 0,31811 | 0,04358 |

p-value 0,00498 bằng $1/201$, giá trị nhỏ nhất đạt được với 200 hoán vị, nên chỉ cho biết p ≤ 0,005 và không phân biệt được mức mạnh giữa các biểu diễn.

**Độ chính xác của bộ phân loại tuyến tính** (`LinearSVC`, $C=1$ cố định cho mọi biểu diễn, chỉ để tham khảo; S1 là bỏ 123 dòng test trùng):

| Biểu diễn | Test | S1 |
|---|---|---|
| BoW 1-gram | 0,8840 | 0,8839 |
| TF-IDF 1-gram | 0,8767 | 0,8761 |
| TF-IDF 1–2-gram | 0,9046 | 0,9042 |
| TF-IDF 1–3-gram | 0,9072 | 0,9067 |
| Word2Vec mean | 0,8485 | 0,8485 |

**Word2Vec tự cài đặt.** Cài đặt được kiểm chứng: sai khác lớn nhất giữa gradient giải tích và sai phân hữu hạn là 2,12·10⁻⁹, 2,10·10⁻⁹ và 2,87·10⁻⁹ (ba tensor), nhỏ hơn ngưỡng 10⁻⁶; trên văn bản tổng hợp 20 chủ đề (tự sinh, không lấy từ dataset), mất mát giảm từ 2,140 xuống 1,780 và precision@5 của các từ lân cận cùng chủ đề là 1,000 (mức ngẫu nhiên 0,05). Trên train IMDB: từ vựng 29.832 từ (tần suất ≥ 5) phủ 98,56% số token, 5.721.749 token huấn luyện và khoảng 16,6 triệu cặp (tâm, ngữ cảnh) mỗi epoch; siêu tham số khai báo trước (100 chiều, cửa sổ động tối đa 5, 5 từ âm, subsampling $10^{-4}$, 3 epoch, AdaGrad theo hàng); mất mát trung bình theo epoch 2,5852; 2,5121; 2,4951 (mức giảm thu hẹp từ 0,0731 xuống 0,0170); thời gian 169 giây trên CPU. Không có văn bản nào không chứa từ nào của từ vựng Word2Vec. Từ lân cận phản ánh cách dùng từ: `terrible` gần `horrible` (0,86) và `awful` (0,86), `excellent` gần `superb` (0,84), `boring` gần `pointless` (0,84) và `dull` (0,83), `movie` gần `film` (0,85). Cũng có nhiễu ở các từ hiếm (ví dụ `summery`, `impersonations` gần `good`; `poonam` gần `love`). Các cặp mẫu: `good`–`great` 0,781, `bad`–`terrible` 0,793, `good`–`bad` 0,746, `great`–`terrible` 0,448.

**Diễn giải.**

- **n-gram.** Từ 1-gram lên 1–2-gram, số chiều tăng khoảng 5,6 lần (27.965 lên 156.427) và số phần tử khác 0 mỗi văn bản tăng khoảng 2,1 lần, đổi lại độ chính xác tăng 0,0279 (0,8767 lên 0,9046); lên 1–3-gram, số chiều tăng thêm khoảng 1,7 lần (263.538) nhưng độ chính xác chỉ tăng thêm 0,0026 (0,9072). Lợi ích giảm nhanh trong khi chi phí chiều tăng. Mức tăng khi thêm bigram phù hợp với giả thuyết rằng thứ tự cục bộ và phủ định có ích, nhưng không có thí nghiệm riêng cho phủ định (ví dụ chỉ bỏ các bigram chứa từ phủ định), nên chưa phải bằng chứng cho riêng phủ định. Đây là kết quả của một lần chạy, không có khoảng tin cậy.
- **Hai lớp chồng lấp trong hình học cosine ở mọi biểu diễn.** Hiệu cosine cùng lớp và khác lớp có ý nghĩa thống kê nhưng rất nhỏ (0,00093 đến 0,00329); Silhouette theo nhãn thật không quá 0,06883 và ARI của K-Means không quá 0,05703. K-Means cho Silhouette cao hơn nhãn thật ở BoW (0,11979) và Word2Vec (0,31811), nhưng các cụm đó gần như không trùng nhãn cảm xúc (ARI ≤ 0,05703); *giả thuyết* (chưa kiểm chứng): cấu trúc mà K-Means thấy phản ánh nguồn biến thiên khác, ví dụ độ dài hoặc chủ đề. t-SNE không cho thấy biểu diễn nào tách hai lớp rõ; ở Word2Vec chỉ có xu hướng lệch nhẹ về một hướng. Cosine tuyệt đối khác nhau rất nhiều giữa các biểu diễn (khoảng 0,02 với TF-IDF 1–3-gram, 0,54 với BoW, 0,96 với Word2Vec), nên hiệu cosine không so sánh trực tiếp giữa các biểu diễn; Cosine trung bình 0,96 của Word2Vec gợi ý một thành phần chung do từ phổ biến chi phối (giả thuyết).
- **Chỉ số không giám sát không dự đoán độ chính xác.** Silhouette theo nhãn thật không quá 0,06883 và ARI không quá 0,05703 nhưng độ chính xác từ 0,8485 đến 0,9072; khi thêm n-gam, Silhouette và hiệu cosine **giảm** (TF-IDF: 0,00255, 0,00122, 0,00095) trong khi độ chính xác **tăng**. Lý do hợp lý: các chỉ số này coi mọi chiều có trọng số như nhau, còn bộ phân loại tuyến tính học trọng số riêng cho từng đặc trưng.
- **Word2Vec nắm khả năng thay thế lẫn nhau hơn là phân cực cảm xúc.** `good`–`bad` (0,746) gần bằng các cặp đồng nghĩa `good`–`great` (0,781) và `bad`–`terrible` (0,793), và cao hơn nhiều `great`–`terrible` (0,448); trong 8 từ gần nhất của `love` có `hate`. Giải thích theo giả thuyết phân bố (chưa kiểm chứng riêng): skip-gram học độ tương tự về ngữ cảnh xuất hiện. Word2Vec có Silhouette cao nhất nhưng độ chính xác thấp nhất trong năm biểu diễn (0,8485); notebook không tách được nguyên nhân giữa mean pooling (bỏ thứ tự và phủ định), huấn luyện chỉ trên 25.000 văn bản với 3 epoch (mất mát còn giảm chậm, không thể kết luận đã hội tụ) và siêu tham số chưa tinh chỉnh.
- **Độ nhạy:** kết quả chính và S1 chênh lệch không quá 0,0006, nên 123 văn bản trùng hầu như không ảnh hưởng.
- **Lưu ý khi so với các mục trước:** độ chính xác ở đây dùng `LinearSVC` với $C=1$ cố định, còn các mục 3.2 đến 3.5 dùng hồi quy logistic; hai nhóm số liệu không so sánh trực tiếp.

### 3.7 Sentence Transformer (notebook 17)

Mô hình tiền huấn luyện nhỏ `all-MiniLM-L6-v2` (`sentence-transformers` 6.3.0, `torch` 2.15.0, thiết bị `mps`) cho embedding 384 chiều, giới hạn đầu vào 256 token, **không tinh chỉnh** trên IMDB nên không có rò rỉ khi tạo embedding. Đầu vào là văn bản **chuẩn hóa nhẹ** (`html`, `url`, `mention`, `hashtag`, `whitespace`; giữ chữ hoa, dấu câu, số) vì mô hình được huấn luyện trên văn bản tự nhiên. Biểu diễn so sánh là TF-IDF 1–2-gram (`min_df=5`) trên **cùng mẫu con và cùng quy trình đo** như notebook 16. Linear SVM chọn $C$ trong $\{0{,}01;\ 0{,}1;\ 1;\ 10;\ 100\}$ bằng `StratifiedGroupKFold` 5 fold chỉ trên train; test chỉ để báo cáo; so sánh ghép cặp bằng McNemar chính xác. **Đối chiếu với notebook 16:** hàng TF-IDF 1–2-gram ở notebook 17 trùng từng chữ số với notebook 16 (cosine, p hoán vị, Silhouette, ARI) và độ chính xác test (0,9046; S1 0,9042) cũng trùng vì cả hai dùng $C=1$ (ở notebook 17, $C=1$ là giá trị CV chọn).

**Cấu trúc không gian (mẫu 5.000 văn bản).**

| Biểu diễn | Cosine cùng lớp | Cosine khác lớp | Hiệu | p hoán vị | Silhouette (nhãn thật) | Silhouette (K-Means) | ARI |
|---|---|---|---|---|---|---|---|
| TF-IDF 1–2-gram (156.427 chiều, thưa) | 0,02825 | 0,02706 | 0,00119 | 0,00498 | 0,00122 | 0,00275 | 0,02528 |
| Sentence Transformer (384 chiều, dày) | 0,29888 | 0,28844 | 0,01045 | 0,00498 | 0,01498 | 0,05737 | 0,02171 |

**Linear SVM** (độ lệch chuẩn CV qua 5 fold trong ngoặc):

| Biểu diễn | $C$ chọn | CV | Test | S1 |
|---|---|---|---|---|
| TF-IDF 1–2-gram | 1 | 0,9055 (0,0031) | 0,9046 | 0,9042 |
| Sentence Transformer | 1 | 0,8178 (0,0049) | 0,8141 | 0,8143 |

McNemar trên test chính thức: 3.305 văn bản chỉ TF-IDF đúng và 1.041 văn bản chỉ Sentence Transformer đúng ($p \approx 2{,}8\cdot10^{-271}$); trên S1: 3.277 và 1.041 ($p \approx 3{,}5\cdot10^{-266}$). Thời gian trong một lần chạy trên `mps`: embedding khoảng 46 giây mỗi split (train, test), dựng TF-IDF khoảng 10 giây; chọn $C$ và huấn luyện SVM khoảng 10 giây với embedding và 35 giây với TF-IDF.

**Cắt ngắn văn bản dài.** 41,1% văn bản train và 40,1% văn bản test dài hơn 256 token; trung vị độ dài test là 219 token và mô hình giữ lại 69,4% số token của test (bỏ khoảng 30,6%). Độ chính xác test theo nhóm độ dài (token):

| Nhóm độ dài | Số văn bản | TF-IDF | Sentence Transformer | Chênh lệch |
|---|---|---|---|---|
| ≤ 128 | 3.154 | 0,9074 | 0,8564 | −0,0510 |
| 129–256 | 11.824 | 0,9076 | 0,8408 | −0,0667 |
| 257–512 | 6.936 | 0,9012 | 0,7907 | −0,1106 |
| > 512 | 3.086 | 0,8983 | 0,7210 | −0,1773 |

**Cách chuẩn hóa đầu vào (mẫu 5.000 văn bản).** Chuẩn hóa nhẹ so với chuẩn hóa đầy đủ: hiệu cosine 0,01045 so với 0,01121; Silhouette theo nhãn thật 0,01498 so với 0,01629; ARI 0,02171 so với 0,02503; độ chính xác CV của SVM ($C=1$) 0,7988 so với 0,8060.

**Cặp câu do dự án tự viết** (chỉ minh họa; cosine TF-IDF và Sentence Transformer):

| Cặp | TF-IDF | Sentence Transformer |
|---|---|---|
| paraphrase, không dùng chung từ | 0,000 | 0,662 |
| đối lập cảm xúc, chỉ khác một từ | 0,502 | 0,768 |
| phủ định, trùng nhiều từ | 0,079 | 0,740 |
| không liên quan | 0,007 | −0,030 |
| giống hệt (đối chứng) | 1,000 | 1,000 |

**Diễn giải.**

- **Sentence Transformer không cải thiện phân loại so với TF-IDF.** Với cùng $C=1$ và cùng bộ phân loại, nó cho độ chính xác test thấp nhất trong sáu biểu diễn của notebook 16 và 17 (0,8141, so với 0,8485 của Word2Vec tự cài đặt, 0,8767 của TF-IDF 1-gram, 0,8840 của BoW, 0,9046 và 0,9072 của TF-IDF 1–2 và 1–3-gram). Kiểm định McNemar cho p cực nhỏ, nhưng p đó chủ yếu phản ánh cỡ mẫu 25.000 và chênh lệch khoảng 9 điểm phần trăm; Sentence Transformer vẫn đúng một mình ở 1.041 văn bản (khoảng 4,2% test), nên hai biểu diễn không bao hàm nhau (việc kết hợp không được thử). Bỏ 123 dòng test trùng đổi độ chính xác không quá 0,0004.
- **Cấu trúc không gian vẫn yếu.** Cả hai không gian có hiệu cosine khác 0 có ý nghĩa nhưng rất nhỏ, Silhouette theo nhãn thật gần 0 (0,00122 và 0,01498) và ARI khoảng 0,02. Cosine tuyệt đối không so sánh trực tiếp giữa các không gian; tính theo tỉ lệ hiệu trên cosine cùng lớp (tính từ bảng), Sentence Transformer khoảng 3,5%, nằm trong khoảng 3,5% đến 4,5% của ba biểu diễn TF-IDF và cao hơn BoW (khoảng 0,6%) và Word2Vec (khoảng 0,3%). Silhouette theo nhãn thật của Sentence Transformer (0,01498) cao hơn BoW và các TF-IDF nhưng thấp hơn Word2Vec (0,06883). Silhouette cao hơn TF-IDF không đi cùng độ chính xác cao hơn; ARI thấp (0,02171) cho thấy các cụm K-Means (Silhouette 0,05737) không bám theo cảm xúc. *Giả thuyết:* chúng bám theo chủ đề hoặc độ dài; chưa kiểm chứng.
- **Cắt ngắn giải thích một phần khoảng cách.** Độ chính xác của Sentence Transformer giảm đơn điệu theo độ dài (0,8564 xuống 0,7210), còn TF-IDF gần như không đổi (0,9074 xuống 0,8983), nên khoảng cách mở rộng từ 5,1 lên 17,7 điểm phần trăm. Mẫu hình này phù hợp với việc mất thông tin ở phần bị cắt, nhưng không phải thực nghiệm kiểm soát; và Sentence Transformer vẫn kém TF-IDF 5,1 đến 6,7 điểm ở các nhóm không bị cắt (≤ 256 token), nên cắt ngắn không giải thích hết khoảng cách. Chưa thử gộp nhiều đoạn (chunking).
- **Cách chuẩn hóa đầu vào ít quan trọng hơn dự kiến.** Chuẩn hóa đầy đủ nhỉnh hơn nhẹ ở mọi chỉ số (SVM +0,0072) trên một mẫu và một lần CV, nên không phải khác biệt chắc chắn; kết quả không ủng hộ giả định rằng giữ chữ hoa và dấu câu giúp mô hình, và độ lớn của nó nhỏ hơn nhiều khoảng cách khoảng 9 điểm với TF-IDF. Vì đầu vào chính đã được khai báo trước, kết quả này được ghi nhận như kiểm tra độ nhạy, không dùng để đổi cấu hình.
- **Độ gần ngữ nghĩa không phải độ gần về cực tính.** Embedding nhận ra paraphrase mà TF-IDF không thấy (0,662 so với 0,000), nhưng hai cặp ngược cảm xúc hoặc có phủ định có cosine (0,768 và 0,740) cao hơn cặp paraphrase; điều này phù hợp với (không chứng minh) độ chính xác phân loại cảm xúc thấp hơn, và cùng hướng với quan sát `good`–`bad` ở Word2Vec (mục 3.6). Chỉ có năm cặp tự viết, nên đây chỉ là minh họa, không phải bằng chứng thống kê. TF-IDF cho cặp phủ định chỉ 0,079 dù nhãn mô tả "trùng nhiều từ"; *giả thuyết:* các dạng từ khác nhau (`loved` và `love`) và pipeline chuẩn hóa; chưa kiểm chứng.
- **Ngoại lệ về rò rỉ:** idf của TF-IDF được học trên toàn bộ train khi chọn $C$ bằng cross-validation (không dùng nhãn, ảnh hưởng nhỏ); độ chính xác CV của TF-IDF vì vậy không hoàn toàn nằm trong từng fold. Độ chính xác test thấp hơn CV 0,0009 (TF-IDF) và 0,0037 (Sentence Transformer).

## 4. Thảo luận tổng hợp

**Không có công thức tiền xử lý chung.** Các kết quả cho thấy cùng một kỹ thuật có hiệu ứng ngược nhau tùy mô hình: loại stop words giúp Naive Bayes +1,5 điểm phần trăm nhưng không giúp hồi quy logistic; stemming làm Naive Bayes kém đi. Hệ quả: tiền xử lý phải được đánh giá cùng mô hình phía sau, không thể quyết định chỉ từ đặc điểm của văn bản.

**Chuẩn hóa kỹ thuật so với chuẩn hóa nội dung.** Các bước mang tính vệ sinh dữ liệu (xóa thẻ HTML, tách dấu câu dính vào từ, chữ thường) có lợi rõ hoặc trung tính và rẻ; các bước làm thay đổi nội dung (xóa số, loại stop words, đưa từ về gốc) có thể mất thông tin cảm xúc (điểm đánh giá, từ phủ định) và cho kết quả phụ thuộc mô hình. Dữ liệu này có rất ít nhiễu mạng xã hội (URL, mention, hashtag), nên các bước tương ứng không có tác động; điều đó không nhất thiết đúng với văn bản khác.

**Đánh đổi trong tokenization.** Từ vựng nhỏ, chuỗi ngắn và không OOV không thể đồng thời đạt được; BPE cho phép chọn điểm cân bằng bằng số phép hợp nhất. Với mô hình túi từ như các mô hình ở đây, mức từ là đủ vì OOV mức token chỉ 1%.

**Biểu diễn: số chiều, độ thưa và hiệu năng (C5).** Với bộ phân loại tuyến tính, các biểu diễn thưa nhiều chiều (TF-IDF 0,8767 đến 0,9072; BoW 0,8840) cho độ chính xác cao hơn các biểu diễn dày ít chiều (Word2Vec tự cài đặt 100 chiều 0,8485; Sentence Transformer 384 chiều 0,8141), và trong nhóm TF-IDF, bigram là điểm cân bằng (trigram chỉ thêm 0,26 điểm phần trăm với số chiều tăng thêm khoảng 1,7 lần). Nguyên nhân của khoảng cách với biểu diễn dày chưa được tách bằng thí nghiệm riêng: các giả thuyết gồm mean pooling bỏ thứ tự và phủ định, Word2Vec huấn luyện ngắn trên dữ liệu nhỏ, và Sentence Transformer được huấn luyện cho tương đồng ngữ nghĩa chứ không cho cực tính (cặp câu ngược cảm xúc vẫn gần nhau, 0,768) cộng với việc cắt ở 256 token. Các chỉ số hình học không giám sát (cosine, Silhouette, ARI, t-SNE) không dự đoán được độ chính xác: TF-IDF có Silhouette gần 0 nhưng chính xác nhất, còn Word2Vec có Silhouette cao nhất nhưng chính xác thấp hơn; vì vậy biểu diễn phải được đánh giá bằng tác vụ đích, cùng nguyên tắc với kết luận về tiền xử lý ở trên.

**Gợi ý áp dụng (chỉ cho dữ liệu và mô hình của báo cáo này).**

| Tình huống | Gợi ý dựa trên kết quả |
|---|---|
| Mô hình tuyến tính trên TF-IDF | pipeline chuẩn hóa đầy đủ; không cần loại stop words hay stemming |
| Naive Bayes | cân nhắc loại stop words (cải thiện +1,0 đến +1,5 điểm phần trăm); tránh stemming |
| Cần xử lý từ hiếm hoặc từ chưa gặp | tách subword (BPE) thay vì mở rộng từ vựng |
| Văn bản mang thông tin ở điểm số | cân nhắc giữ số điểm (`x/y`) thay vì xóa mọi số (chưa thử) |
| Phân loại cảm xúc bằng mô hình tuyến tính | TF-IDF 1–2-gram (0,9046) là điểm cân bằng giữa chiều và độ chính xác; thêm trigram chỉ +0,0026; Sentence Transformer nhỏ không tinh chỉnh (0,8141) không tốt hơn |
| Dùng Sentence Transformer với văn bản dài | lưu ý giới hạn 256 token (khoảng 40% văn bản test bị cắt; độ chính xác giảm theo độ dài); chưa thử gộp nhiều đoạn |

## 5. Hạn chế và mối đe dọa độ tin cậy

- **Quy tắc có ngưỡng.** Ba quyết định (giữ `numbers`, không nhận stop words, không nhận stemming/lemmatization) nằm sát ngưỡng 0,001; một ngưỡng khác có thể đưa đến quyết định khác, dù mọi chênh lệch đều nhỏ so với dao động giữa các fold.
- **CV và test lệch nhau với NB.** Độ chính xác CV của NB (0,8437) cao hơn test (0,8130) khoảng 3,1 điểm phần trăm, còn LR gần như bằng nhau (0,8903 và 0,8893). Giả thuyết (chưa kiểm chứng): các fold của train chứa nhiều đánh giá của cùng một phim trong khi test gồm các phim khác. Hướng tác động của stop words lên NB nhất quán giữa CV và test, nhưng độ lớn tuyệt đối của CV không nên được coi là dự báo cho test.
- **Hai mô hình đánh giá đơn giản** (NB và LR trên túi từ); kết luận chưa áp dụng cho mô hình ngữ cảnh.
- **Một dataset tiếng Anh duy nhất**; chuẩn hóa chữ có dấu thành ASCII không phù hợp ngôn ngữ khác.
- **Trùng lặp:** chỉ xét khớp chính xác và khớp sau chuẩn hóa nhẹ; không phát hiện văn bản gần giống.
- **Chỉ số trên mẫu con** (Cosine, Silhouette, t-SNE ở notebook 16 và 17) chỉ có một lần lấy mẫu.
- **Word2Vec tự cài đặt** dùng siêu tham số khai báo trước (chưa tinh chỉnh), chỉ huấn luyện 3 epoch trên 25.000 văn bản của train (mất mát còn giảm) và chưa so với `gensim`; mean pooling bỏ thứ tự và phủ định.
- **Sentence Transformer:** chỉ một mô hình nhỏ, không tinh chỉnh, giới hạn 256 token (không thử chunking); kết quả theo độ dài là bằng chứng gián tiếp, không phải thực nghiệm kiểm soát; idf của TF-IDF khi chọn $C$ được học trên toàn bộ train (không hoàn toàn nằm trong từng fold); chỉ có năm cặp câu tự viết, chỉ để minh họa. Bộ phân loại `LinearSVC` ở notebook 16 dùng $C=1$ cố định cho mọi biểu diễn, nên độ chính xác ở đó chỉ để tham khảo.
- **Chỉ số không giám sát** (Silhouette, ARI, t-SNE) không phản ánh khả năng phân loại trong dữ liệu này; các giải thích về nguyên nhân (phủ định, mean pooling, độ dài huấn luyện, chủ đề) là giả thuyết chưa kiểm chứng.

## 6. Kết luận

Pipeline chuẩn hóa tám bước được giữ nguyên (giảm từ vựng 71,4%, cải thiện LR 0,8796 lên 0,8903); BPE tự cài đặt cho từ vựng nhỏ hơn mức từ khoảng 10 lần mà không có ký hiệu chưa biết; stop words, stemming và lemmatization không được nhận vào pipeline theo quy tắc đã khai báo, vì hiệu ứng của chúng phụ thuộc mô hình và nằm sát ngưỡng quyết định; trùng lặp train và test chỉ ảnh hưởng đáng kể tới OOV mức câu. Về biểu diễn: thêm bigram tăng số chiều khoảng 5,6 lần và độ chính xác SVM tuyến tính 2,8 điểm phần trăm (TF-IDF 1–2-gram đạt 0,9046), trigram chỉ thêm 0,26 điểm; trong hình học cosine không biểu diễn nào tách được hai lớp (Silhouette theo nhãn thật không quá 0,069) và các chỉ số này không dự đoán độ chính xác; Word2Vec tự cài đặt được kiểm chứng (gradient, văn bản tổng hợp) nhưng đạt 0,8485 và gần như không phân biệt `good` với `bad` (0,746); Sentence Transformer tiền huấn luyện nhỏ không tinh chỉnh đạt 0,8141, thấp nhất trong sáu biểu diễn, và kém đi theo độ dài văn bản do cắt ở 256 token. Các kết luận về biểu diễn áp dụng cho các mô hình, bộ phân loại tuyến tính và cấu hình đã nêu; các giải thích về nguyên nhân là giả thuyết chưa được kiểm chứng bằng thí nghiệm riêng.

## 7. Khả năng tái lập

- **Môi trường:** Python 3.12.6, `.venv`; seed cố định `config.SEED = 42`; phiên bản các thư viện được in ở đầu mỗi notebook và lưu trong `results/text/*_metadata.json`. Dữ liệu NLTK cần `punkt_tab`, `stopwords`, `wordnet`.
- **Thứ tự chạy:** notebook 10, 11, 12 (cập nhật `config.NORMALIZATION_STEPS` sau notebook 12), rồi 13, 14, 15, 16, 17. Notebook 14 và 15 đọc `results/text/12_metadata.json` để kiểm tra kết quả nền khớp notebook 12; mọi notebook đọc `results/text/11_overlap_*_rows.csv` cho phân tích độ nhạy.
- **Notebook 17:** cần `pip install sentence-transformers` (kéo theo PyTorch) và kết nối mạng ở lần chạy đầu để tải mô hình `all-MiniLM-L6-v2`; embedding được lưu vào `data/processed/` (không đưa lên Git) kèm mã băm của văn bản đầu vào nên đổi đầu vào sẽ tự tính lại; phiên bản thư viện và thiết bị được lưu trong `results/text/17_metadata.json`.
- **Kiểm chứng các phần tự cài đặt:** BPE so với bản ngây thơ; thông tin Mutual Information so với `sklearn.metrics.mutual_info_score`; Word2Vec bằng kiểm tra gradient (sai phân hữu hạn) và bằng văn bản tổng hợp có chủ đề đã biết; Ljung–Box (phần chuỗi thời gian) so với `statsmodels`.
- **Dữ liệu thô** không đưa lên Git; tải bằng `src/data.py`.

## 8. Tài liệu tham khảo

1. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies* (pp. 142–150). Association for Computational Linguistics. https://aclanthology.org/P11-1015/

2. Sennrich, R., Haddow, B., & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 1715–1725). Association for Computational Linguistics. https://doi.org/10.18653/v1/P16-1162

3. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1301.3781

4. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. In *Advances in Neural Information Processing Systems 26* (pp. 3111–3119). https://proceedings.neurips.cc/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html

5. Porter, M. F. (1980). An algorithm for suffix stripping. *Program, 14*(3), 130–137. https://doi.org/10.1108/eb046814

6. van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605. https://www.jmlr.org/papers/v9/vandermaaten08a.html

7. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 3982–3992). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410

8. Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort: An Introduction to Human Ecology*. Addison-Wesley Press.