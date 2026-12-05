# Báo cáo phần Time Series / Time Series Report

> **Phạm vi.** Chương này tổng hợp, so sánh và thảo luận kết quả của các notebook 01–09 (phần Time Series, dataset Beijing PM2.5). Mọi con số đều lấy từ output đã lưu của các notebook; cuối chương có bảng truy vết (mục 10). Các ý được đánh dấu *giả thuyết* là suy luận chưa được kiểm chứng bằng thực nghiệm.

## Tóm tắt / Summary

Phần này xây dựng một pipeline tiền xử lý và phân tích cho chuỗi `pm2.5` theo giờ của Bắc Kinh (43.824 giờ, 2010–2014), với tập train 2010–2013 và tập test 2014. Các kết quả chính:

- **Giá trị thiếu (4,72%) tập trung thành các khoảng dài**; nội suy tuyến tính có RMSE thấp nhất ở mọi nhóm độ dài đủ mẫu, nhưng với các khoảng từ 25 giờ trở lên sai số (RMSE 76,69 µg/m³) gần bằng độ lệch chuẩn của chuỗi, nên giá trị điền chỉ là "lấp chỗ trống".
- **`pm2.5` dừng ở dạng gốc** theo ADF, PP và KPSS; chuỗi rất bền (ACF lag 1 = 0,964) và **mùa vụ rất yếu**: chỉ chu kỳ 24 giờ có bằng chứng, và hồ sơ mùa vụ 24 giờ chỉ giải thích khoảng 0,8% phương sai ngoài mẫu. Thành phần tuần không cải thiện.
- **Dự báo một bước:** Random Forest (MAE 11,100 µg/m³) chỉ tốt hơn baseline persistence (11,435) khoảng 2,9%, tuy khác biệt này nhất quán theo thống kê; seasonal naive 24 giờ kém hơn nhiều (59,905). Mô hình chủ yếu là hàm của giá trị giờ trước.
- **Phát hiện bất thường** cho tỷ lệ cờ rất khác nhau tùy phương pháp (1,04% đến 18,23% ở train); không có nhãn nên chỉ so sánh được mức đồng thuận.
- **Granger causality:** 23/42 cặp (song biến) và 21/42 cặp (có điều kiện trên VAR 7 biến) có ý nghĩa sau Holm, nhưng cỡ ảnh hưởng đều nhỏ ($\Delta R^2 \le 0{,}0171$); đây chỉ là khả năng dự báo thống kê, không phải nhân quả thực tế, và phần dư của VAR còn tự tương quan nên các p-value cần được diễn giải thận trọng (mục 7.3).
- Xuyên suốt, **leakage được kiểm soát** (chỉ học trên train, đặc trưng causal, kiểm tra nhiễu loạn tương lai) và các hạn chế được nêu rõ.

*English summary.* We build and evaluate a preprocessing and analysis pipeline for the hourly Beijing PM2.5 series (43,824 hours, 2010–2014; train 2010–2013, test 2014). Missing values (4.72%) occur in long gaps; linear interpolation gives the lowest error in every gap-length group, but for gaps of 25 hours or more its RMSE is close to the series' standard deviation. The series is stationary in levels, strongly persistent and only weakly seasonal (a daily profile explains about 0.8% of out-of-sample variance; a weekly component does not help). For one-step-ahead forecasting a Random Forest improves on persistence by about 2.9% in MAE (statistically consistent, practically small). Anomaly detectors differ widely in flag rate and, without labels, can only be compared by agreement. Granger tests find many statistically significant but small-effect predictive relations among PM2.5 and four meteorological variables; they do not establish causation, and because the VAR residuals remain autocorrelated the p-values should be interpreted with caution (Section 7.3). Leakage controls and limitations are documented throughout.

## 1. Dữ liệu và thiết kế chung (Data and Overall Design)

### 1.1 Dữ liệu

Beijing PM2.5 (UCI, id 381; Chen, 2015): 43.824 dòng theo giờ từ 2010-01-01 00:00 đến 2014-12-31 23:00, 13 cột, không có timestamp trùng hoặc thiếu ([notebook 01](../time_series/01_dataset_analysis.ipynb)). Chỉ `pm2.5` có giá trị thiếu: 2.067 ô (4,72%) trong 214 khoảng thiếu liên tiếp (trung vị 1 giờ, phân vị 90 là 24 giờ, lớn nhất 155 giờ). Theo UCI, PM2.5 đo tại Đại sứ quán Hoa Kỳ còn các biến khí tượng lấy từ sân bay quốc tế Bắc Kinh, tức hai vị trí khác nhau. Bộ dữ liệu được giới thiệu cùng nghiên cứu của Liang et al. (2015) về mức độ nghiêm trọng của ô nhiễm PM2.5 tại Bắc Kinh và vai trò của điều kiện thời tiết.

### 1.2 Chia dữ liệu và nguyên tắc chống rò rỉ

Train là 2010–2013 (35.064 giờ; 1.968 giá trị đã điền, 5,6%) và test là 2014 (8.760 giờ; 99 giá trị đã điền, 1,1%), cắt ở biên năm (`TRAIN_FRACTION = 0,8`, tỉ lệ thực 0,80011). Các nguyên tắc áp dụng xuyên suốt:

1. **Mọi tham số học được chỉ lấy từ train** (hồ sơ mùa vụ, tham số Box–Cox, ngưỡng bất thường, mô hình Isolation Forest, lag, biến đổi để dừng).
2. **Train và test được điền NA riêng**, nên không có quan sát test nào tới được hàng train.
3. **Đặc trưng dự báo chỉ dùng thông tin có ở thời điểm trước**; ma trận chính dùng điền causal (forward fill).
4. **Cross-validation mở rộng theo thời gian**, và tham số tiền xử lý được fit lại trong từng fold.
5. **Test chỉ được chấm sau khi cấu hình đã chốt**; không dùng test để chọn tham số hay đặc trưng.
6. **Không chấm điểm trên giá trị đã nội suy**; cờ `is_imputed` được giữ xuyên suốt.

Chỉ dùng các thư viện được phép; các phương pháp ngoài danh sách được tự cài đặt (kiểm định Phillips–Perron, Ljung–Box, hồi quy đa thức cục bộ, các kiểm định Granger dạng Wald), và các cài đặt chính được đối chiếu với `statsmodels` khi có thể.

### 1.3 Các notebook

| Notebook | Nội dung | Kết quả chính |
|---|---|---|
| [01](../time_series/01_dataset_analysis.ipynb) | Phân tích dataset | Đạt TS-D1; 2.067 ô thiếu trong 214 khoảng; 68,36% ô thiếu nằm trong khoảng ≥ 24 giờ |
| [02](../time_series/02_missing_interpolation.ipynb) | Nội suy giá trị thiếu | Nội suy tuyến tính thắng ở mọi nhóm đủ mẫu |
| [03](../time_series/03_time_series_eda.ipynb) | EDA | Không có xu hướng dài hạn; ACF lag 1 = 0,9643; chỉ chu kỳ 24 giờ rõ |
| [04](../time_series/04_stationarity_testing.ipynb) | Tính dừng | `pm2.5` dừng ở dạng gốc (`level`) |
| [05](../time_series/05_decomposition.ipynb) | Phân rã | STL chu kỳ 24; thành phần tuần không cải thiện ngoài mẫu |
| [06](../time_series/06_feature_engineering.ipynb) | Đặc trưng | 53 đặc trưng, kiểm tra leakage đạt |
| [07](../time_series/07_anomaly_detection.ipynb) | Bất thường | 4 bộ phát hiện, không có nhãn |
| [08](../time_series/08_forecasting_rf.ipynb) | Random Forest | MAE 11,100 so với persistence 11,435 |
| [09](../time_series/09_granger_causality.ipynb) | Granger | 23/42 (song biến) và 21/42 (có điều kiện) cặp có ý nghĩa |

Môi trường: Python 3.12.6, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2; seed cố định `config.SEED = 42`. Thứ tự chạy: 01 → 09 theo số thứ tự (nb 05 trước nb 06; nb 08 tự dựng lại ma trận nhưng đối chiếu với file của nb 06).

## 2. Giá trị thiếu và nội suy (Missing Values and Interpolation)

### 2.1 Cấu trúc của dữ liệu thiếu

Theo độ dài khoảng thiếu ([notebook 02](../time_series/02_missing_interpolation.ipynb)): 112 khoảng dài 1 giờ chỉ chiếm 5,42% số giờ thiếu, còn **20 khoảng từ 25 giờ trở lên chiếm 1.341 giờ, tức 64,88%**. Chỉ báo thiếu **không** phụ thuộc giờ trong ngày ($p = 0{,}999$) hay hướng gió ($p = 0{,}985$) nhưng phụ thuộc tháng ($\chi^2 = 628{,}05$) và năm ($\chi^2 = 961{,}45$), nên không phù hợp với MCAR theo thời gian lịch. Điều này gợi ý *giả thuyết* thiếu do các giai đoạn gián đoạn đo; dữ liệu không cho biết nguyên nhân, và MNAR không kiểm định được.

### 2.2 Thiết kế thí nghiệm

Che giá trị thật rồi khôi phục (20 seed, 2.088 giá trị mỗi lần, mọi phương pháp chấm trên cùng mặt nạ). Hai kịch bản: **A** che điểm đơn lẻ (khoảng 1.883 trong 2.088 điểm là khoảng dài 1 giờ) và **B** che theo block với độ dài lấy từ phân phối khoảng thiếu thật (khoảng 1.076 điểm mỗi lần nằm trong block từ 25 giờ trở lên). Bảy phương pháp: forward fill, linear, `poly2`, `poly3`, `cubic`, `local2`, `local3`. Kiểm chứng cho thấy `method="polynomial"` của pandas thực chất là spline qua `interp1d` và `poly3` trùng `cubic` đến sai số làm tròn (1,32·10⁻¹²), nên chỉ có sáu phương pháp khác nhau về số học.

### 2.3 So sánh

| Phương pháp | A: RMSE | A: MAE | B: RMSE | B: MAE |
|---|---|---|---|---|
| forward fill | 24,98 ± 2,10 | 13,30 ± 0,38 | 85,92 ± 13,98 | 53,07 ± 9,65 |
| **linear** | **15,73 ± 1,85** | **8,48 ± 0,28** | **62,62 ± 14,07** | **38,06 ± 7,71** |
| poly2 | 16,32 ± 2,68 | 8,95 ± 0,30 | 140,95 ± 54,20 | 72,16 ± 19,93 |
| poly3 = cubic | 16,61 ± 2,75 | 9,20 ± 0,30 | 145,06 ± 56,53 | 74,55 ± 20,71 |
| local2 | 30,69 ± 1,85 | 19,02 ± 0,48 | 82,89 ± 13,21 | 53,14 ± 8,06 |
| local3 | 30,47 ± 1,85 | 18,85 ± 0,46 | 84,69 ± 15,64 | 52,95 ± 9,03 |

Friedman cho $p = 1{,}5\cdot10^{-20}$ (A) và $9{,}4\cdot10^{-18}$ (B); Wilcoxon–Holm (hiệu chỉnh đa kiểm định theo Holm, 1979) cho `linear` so với từng phương pháp còn lại có $p < 0{,}0001$ ở B và $p \le 0{,}0121$ ở A. RMSE theo độ dài khoảng thiếu ở kịch bản B (µg/m³):

| Độ dài (giờ) | forward fill | linear | poly2 | poly3/cubic | local2 | local3 |
|---|---|---|---|---|---|---|
| 1 | 24,39 | **14,54** | 14,93 | 15,22 | 30,51 | 30,21 |
| 2–3 | 31,55 | **18,07** | 19,77 | 20,03 | 32,58 | 31,97 |
| 4–12 | 59,30 | **32,93** | 51,56 | 52,43 | 43,27 | 41,09 |
| 13–24 | 78,90 | **54,60** | 89,03 | 91,19 | 67,57 | 66,63 |
| ≥ 25 | 99,93 | **76,69** | 179,11 | 184,75 | 103,02 | 106,41 |

### 2.4 Diễn giải và quyết định

- **Kịch bản A lạc quan hơn nhiều so với B** (RMSE của `linear` 15,73 so với 62,62): chọn phương pháp theo A sẽ đánh giá quá cao chất lượng điền cho dữ liệu thiếu thật, nên quyết định dựa trên B.
- `linear` thắng ở mọi nhóm đủ mẫu. *Giả thuyết:* PM2.5 có các đợt tăng giảm đột ngột nên các phương pháp dựa trên độ cong ngoại suy xu hướng từ hai đầu khoảng rồi dao động ra ngoài biên; ở B, 16–17% giá trị điền của spline là âm.
- Ljung–Box không phân biệt được các phương pháp (ở B đều bị bác bỏ) nhưng cho thấy sai số trong khoảng dài **không phải nhiễu trắng**: tự tương quan lag 1 của sai số từ 0,921 (linear) đến 0,975 (cubic), tức là các độ lệch kéo dài.
- **Quyết định:** `NATURAL_NA_METHOD` là `linear` cho cả 5 nhóm độ dài. Đã điền 2.067 giá trị; độ lệch chuẩn giảm 1,2% (92,05 → 90,94) và tự tương quan tăng không quá 0,005.
- **Cảnh báo:** ở nhóm ≥ 25 giờ (64,88% số giờ thiếu), RMSE 76,69 µg/m³ bằng khoảng 83% độ lệch chuẩn của chuỗi, nên giá trị điền ở đó chỉ nên coi là chỗ trống được lấp. Vì vậy các bước sau luôn giữ cờ `is_imputed` và không chấm điểm trên giá trị đã điền.
- *Chưa thử:* các phương pháp dùng thêm biến khí tượng hoặc mô hình đa biến, nên không có kết luận về chúng.

## 3. Khám phá, tính dừng và phân rã (EDA, Stationarity and Decomposition)

### 3.1 Cấu trúc của chuỗi ([notebook 03](../time_series/03_time_series_eda.ipynb))

- **Không có xu hướng dài hạn:** trung bình theo năm là 102,84; 97,77; 91,12; 101,65; 97,95 (2010–2014), dao động khoảng ±6%.
- **Rất bền, kiểu AR bậc thấp:** ACF lag 1 = 0,9643 và PACF lag 2 = −0,2082, các lag còn lại hầu hết có |PACF| < 0,03. Ứng viên cho số lag $p$: BIC chọn 3, AIC chọn 28, lag có ý nghĩa cuối cùng là 44. Với $n \approx 35.000$, dải tin cậy rất hẹp nên các lag lớn "có ý nghĩa" nhưng nhỏ về độ lớn.
- **Mùa vụ yếu:** hồ sơ theo giờ trong ngày dao động trong khoảng 26,81 µg/m³, theo tháng 34,85 và theo thứ trong tuần chỉ 7,60, so với độ lệch chuẩn 90,21 của train. Periodogram chỉ có gai hẹp rõ ở 24 giờ (và hài bậc hai 12 giờ); không có bằng chứng chắc chắn cho chu kỳ tuần (ACF lag 168 = 0,0169) hay chu kỳ năm (chỉ 4 chu kỳ trong train).
- **Phương sai thay đổi theo đợt:** độ lệch chuẩn cuốn (rolling std) biến thiên 27–48% quanh trung bình của nó.
- **Nội suy gần như không làm méo cấu trúc phụ thuộc:** so sánh theo cặp đủ dữ liệu, ACF chỉ đổi tối đa 0,0073.

### 3.2 Tính dừng ([notebook 04](../time_series/04_stationarity_testing.ipynb))

Quy tắc chọn chuỗi được đặt trước: duyệt các biến đổi từ ít đến nhiều (`level`, `log1p`, `boxcox`, `seasdiff24`, `diff1`, `log1p_diff1`, `boxcox_diff1`, `diff2`) và chọn biến đổi đầu tiên mà ADF (dạng mở rộng của kiểm định Dickey–Fuller; Dickey & Fuller, 1979) và PP (Phillips & Perron, 1988) bác bỏ nghiệm đơn vị, KPSS (Kwiatkowski et al., 1992) không bác bỏ tính dừng (hồi quy có hằng số, mức 5%) và ACF lag 1 lớn hơn −0,4 (chống sai phân quá mức).

- **Cả 8 chuỗi đều "dừng" theo cả ba kiểm định**, với cả hồi quy `c` và `ct`; `level` có ADF = −19,05, PP = −24,77, KPSS = 0,084 (giá trị tới hạn 5% là 0,463). Theo quy tắc, `STATIONARY_CHOICE = "level"`, nên **không cần lấy sai phân**.
- **Sai phân thêm chỉ gây hại:** `diff2` và `seasdiff24` có dấu hiệu over-differencing (phương sai tăng từ 8.138 lên 945,4 và 9.891; ACF lag 1 của `diff2` là −0,375 và ACF lag 24 của `seasdiff24` là −0,309).
- **Phillips–Perron tự cài đặt được kiểm chứng bằng mô phỏng** ($T = 500$, 200 lần): đạt khi H0 đúng với nhiễu độc lập (tỉ lệ bác bỏ 0,050) và có sức mạnh 1,000, nhưng **bác bỏ sai 17,5%** với nhiễu MA(1) có $\theta = -0{,}3$ (ADF: 6,0%). Vì vậy ADF là kiểm định chính, PP chỉ xác nhận; mọi kết luận thỏa cả hai.
- **Diễn giải bằng chứng:** với `level`, ADF và PP bác bỏ giả thuyết có nghiệm đơn vị, còn KPSS không bác bỏ giả thuyết chuỗi dừng, trong cả hai đặc tả hồi quy đã kiểm tra (`c` và `ct`). Đây là bằng chứng hỗ trợ việc chọn chuỗi ở dạng gốc là dừng theo các kiểm định đã thực hiện.
- **Giới hạn:** các kiểm định chỉ kiểm tra nghiệm đơn vị và xu hướng tuyến tính; chúng không chứng minh phương sai không đổi, không chứng minh chuỗi không có mùa vụ, và không có nghĩa mọi đặc tính thống kê của chuỗi đều bất biến theo thời gian.

### 3.3 Phân rã ([notebook 05](../time_series/05_decomposition.ipynb))

Các phân rã — cổ điển, STL (Cleveland et al., 1990) và MSTL (Bandara et al., 2025) — được so sánh trong mẫu bằng Residual Variance Ratio (RVR, phần dư quy về µg/m³) và độ mạnh mùa vụ:

| Phân rã | RVR | Độ mạnh mùa vụ | Tự tương quan lag 1 của phần dư |
|---|---|---|---|
| cổ điển cộng | 0,1895 | 0,0498 | 0,8185 |
| cổ điển nhân ($y+1$) | 0,1855 | n/a | 0,8147 |
| STL chu kỳ 24 (robust) | 0,4021 | 0,0468 | 0,8922 |
| MSTL 24+168 | 0,7645 | 0,0769 | 0,9478 |

- **RVR trong mẫu không so sánh được giữa các cấu hình** vì phụ thuộc vào độ linh hoạt của bộ làm mượt xu hướng: RVR của MSTL (0,7645) lớn hơn của STL (0,4021) dù có thêm một thành phần. Do đó thành phần tuần được kiểm tra **ngoài mẫu**.
- **Mùa vụ tuần:** qua ba fold mở rộng trong train (validation 2011–2013, hồ sơ fit lại từng fold), $R^2$ ngoài mẫu gộp của hồ sơ STL 24 giờ là 0,0080 và của MSTL 24+168 là 0,0041; $\Delta R^2 = -0{,}0040$ với khoảng tin cậy bootstrap theo khối $[-0{,}0086;\ +0{,}00005]$ chứa 0, và điểm ước lượng âm ở cả ba fold. **Không có bằng chứng thành phần tuần cải thiện**, nên mô hình chính giữ chu kỳ 24.
- **Mùa vụ 24 giờ yếu:** hồ sơ chỉ giải thích khoảng 0,8% phương sai ngoài mẫu. Hồ sơ cao nhất ở giờ 1 (+10,050 µg/m³) và thấp nhất ở giờ 16 (−9,060 µg/m³).
- **Hồ sơ cố định thay cho mùa vụ STL:** mùa vụ STL biến động mạnh (độ lệch chuẩn 20,044) và bám theo các đợt ô nhiễm, trong khi hồ sơ cố định học trên train có độ lệch chuẩn 6,126 và áp dụng được cho dữ liệu sau train chỉ bằng nhãn giờ. Hồ sơ học từ 28 ngày cuối còn kém hơn không trừ mùa vụ ($R^2$ −0,0237).

## 4. Đặc trưng thời gian và kiểm soát leakage ([notebook 06](../time_series/06_feature_engineering.ipynb))

### 4.1 Ma trận đặc trưng

Mỗi hàng được đánh chỉ số theo thời điểm đích $\tau$ và dự báo $y_\tau$ từ thông tin có ở $\tau - 1$. Có **53 đặc trưng**: 28 lag, 15 thống kê cuốn (trung bình, độ lệch chuẩn, min, max, độ lệch ở cửa sổ 6, 24, 168 giờ), 4 đặc trưng từ phân rã (hồ sơ mùa vụ học trên train, chuỗi deseasonalized và detrended causal), 6 đặc trưng sin/cos của giờ, thứ và tháng. Đặc trưng ngày lễ **không được đưa vào**: bảng ngày nghỉ lễ Trung Quốc 2010–2014 chưa được xác minh với nguồn chính thức (0/20 dòng verified) và theo quyết định của dự án không dùng ngày chưa xác minh; đây là một hạn chế đã biết so với yêu cầu của đề.

### 4.2 Hàng có "feature window sạch"

Do nội suy tuyến tính dùng quan sát phía sau khoảng thiếu, chỉ các hàng không có giá trị nội suy trong cửa sổ đặc trưng mới thật sự không bị rò rỉ do nội suy. Tỷ lệ hàng sạch (mục tiêu quan sát thật và không có giá trị nội suy trong cửa sổ):

| Phần | Số hàng | `clean_28` | `clean_168` | `clean_720` |
|---|---|---|---|---|
| train | 34.896 | 29.069 (83,30%) | 17.998 (51,58%) | 3.107 (8,90%) |
| test | 8.760 | 7.850 (89,61%) | 4.916 (56,12%) | 137 (1,56%) |

Cửa sổ 720 giờ gần như không còn hàng sạch ở test, nên bị loại khỏi ma trận chính. Đánh giá chính của notebook 08 dùng `clean_168` (4.916 hàng test).

### 4.3 Kiểm tra leakage bằng thực nghiệm

- Nhân 1,5 dữ liệu từ một mốc trong test và dựng lại ma trận với cùng hồ sơ train: mọi đặc trưng của các hàng trước mốc đó **giữ nguyên chính xác** (hiệu tối đa bằng 0,0).
- Đối chứng: một đặc trưng cố tình không causal (trung bình trượt căn giữa) đổi tối đa 18,479 trong cùng thí nghiệm, nên kiểm tra có sức phát hiện.
- Khi hồ sơ mùa vụ fit trên **cả chuỗi**, chuỗi deseasonalized của các hàng **train** đổi tối đa 1,417 khi chỉ sửa dữ liệu test; với hồ sơ fit chỉ trên train thì đổi 0,0.

### 4.4 Quan hệ đặc trưng – mục tiêu

Trên train, `lag_1` có tương quan hạng Spearman cao nhất (0,9649), rồi `deseas_lag1` (0,9585), `lag_2` (0,9206) và `roll6_min` (0,9036); các đặc trưng lịch gần như không tương quan đơn điệu (|ρ| ≤ 0,0430). Điều này báo trước vai trò áp đảo của giá trị giờ trước ở notebook 08.

## 5. Phát hiện bất thường ([notebook 07](../time_series/07_anomaly_detection.ipynb))

Đây là phát hiện **hồi cứu**, không phải dự báo: STL được fit trên toàn chuỗi (kể cả 2014, tức dùng thông tin tương lai) và kết quả không được dùng làm đặc trưng cho notebook 08. Mọi ngưỡng và mô hình Isolation Forest (Liu et al., 2008) chỉ xác định từ train. **Không có nhãn bất thường**, nên không thể kết luận độ chính xác thực sự của phương pháp nào. Bộ phát hiện Robust Z dựa trên median và MAD, với ngưỡng 3,5 theo khuyến nghị dành cho modified Z-score của Iglewicz & Hoaglin (1993).

### 5.1 So sánh

| Phương pháp (ngưỡng đặt trước) | Cờ train | Cờ test | Số sự kiện | Độ dài lớn nhất (giờ) |
|---|---|---|---|---|
| Z-score ($\lvert z\rvert > 3$) | 1,83% | 1,96% | 139 | 46 |
| Robust Z (MAD, $> 3{,}5$) | 3,08% | 4,39% | 210 | 64 |
| STL residual ($> 3{,}5$) | 18,23% | 16,81% | 1.571 | 36 |
| Isolation Forest (train 1%) | 1,04% | 0,98% | 109 | 44 |

- **Robust Z gắn cờ nhiều hơn Z-score** vì median và MAD (72,581 và 47,997) nhỏ hơn trung bình và độ lệch chuẩn (98,843 và 91,237) của chuỗi lệch phải.
- **STL residual với ngưỡng 3,5 gắn cờ 18,23% điểm train**, nên không còn là bộ phát hiện sự kiện hiếm: MAD của phần dư chỉ 9,970 so với đuôi phân phối. Ngưỡng này được giữ như đã đặt trước; so sánh công bằng dùng tỷ lệ cờ chung.
- **Mức đồng thuận (Jaccard).** Ở ngưỡng mặc định, Z-score và Robust Z đồng thuận nhất ($J = 0{,}554$) còn STL residual khác biệt nhất (0,039 đến 0,121). Khi ép cùng tỷ lệ 1% trên train, Z-score và Robust Z trùng hoàn toàn ($J = 1{,}000$): khác biệt giữa chúng hoàn toàn do ngưỡng, còn khác biệt với STL (0,259 và 0,218 với Z-score và Isolation Forest) là do phương pháp.
- **Nội suy:** cờ thô rơi vào điểm đã điền ít hơn tỷ lệ nền ở train (mức làm giàu 0,12 đến 0,26), và ảnh hưởng của cửa sổ có điểm nội suy là nhỏ; ở test số cờ quá ít để kết luận.
- **Đồng thuận:** 632 giờ (142 sự kiện) được ít nhất 3 trong 4 phương pháp gắn cờ, gồm cả các đợt kéo dài (ví dụ 13/01/2013: 21 giờ) lẫn các đỉnh ngắn (ví dụ 23/01/2012 lúc 01:00–03:00, đỉnh 994). Nguyên nhân của các sự kiện chỉ là *giả thuyết*, chưa kiểm chứng.

## 6. Dự báo bằng Random Forest ([notebook 08](../time_series/08_forecasting_rf.ipynb))

### 6.1 Thiết kế

Dự báo một bước: $y_t$ từ thông tin có ở $t - 1$ bằng Random Forest (Breiman, 2001). Mô hình chính dùng ma trận **causal** (forward fill) và được chấm trên `clean_168` (4.916 hàng test); các hàng còn lại có mục tiêu quan sát thật (8.661) là đánh giá phụ. Huấn luyện chỉ trên 32.928 hàng train có mục tiêu quan sát thật. Siêu tham số chọn bằng expanding-window CV (fold 2011–2013, hồ sơ mùa vụ fit lại từng fold); cấu hình được chọn là `max_features = 1,0`, `min_samples_leaf = 20` (hai cấu hình đứng đầu hòa: MAE CV 12,450 và 12,479). Test được chấm một lần. Hai baseline persistence (naive) và seasonal naive, cùng cách đánh giá bằng cross-validation mở rộng theo thời gian, là các thực hành chuẩn của quy trình dự báo chuỗi thời gian (Hyndman & Athanasopoulos, 2021).

### 6.2 Kết quả chính

| Mô hình | MAE (primary) | RMSE (primary) | Skill MAE so với persistence |
|---|---|---|---|
| Persistence ($\hat y_t = y_{t-1}$) | 11,435 | 21,827 | 0 |
| Seasonal naive ($\hat y_t = y_{t-24}$) | 59,905 | 84,632 | −4,239 |
| Random Forest | **11,100** | **21,255** | +0,029 |

Bootstrap theo khối tuần (48 tuần): hiệu ghép đôi RF − persistence là −0,334 MAE (khoảng tin cậy 95% $[-0{,}525;\ -0{,}162]$) và −0,573 RMSE ($[-0{,}873;\ -0{,}344]$): Random Forest tốt hơn persistence **một cách nhất quán qua các tuần, nhưng chỉ khoảng 2,9%**. Seasonal naive kém hơn rất nhiều (khoảng 5,2 lần MAE của persistence), phù hợp với mùa vụ yếu. Trong CV, mô hình chỉ hơn persistence khoảng 0,4% (12,450 so với 12,502) và **kém hơn persistence ở fold 2011** (13,462 so với 13,239).

### 6.3 Ablation và độ nhạy (cùng tập timestamp, $\Delta$MAE so với cấu hình đầy đủ)

| Biến thể | $\Delta$MAE (µg/m³) | Khoảng tin cậy 95% | Có ý nghĩa? |
|---|---|---|---|
| chỉ lag | +0,120 | [0,069; 0,173] | có |
| lag + rolling | +0,101 | [0,046; 0,157] | có |
| bỏ nhóm lag | +0,172 | [0,074; 0,274] | có |
| bỏ nhóm lịch | +0,041 | [0,008; 0,073] | có |
| bỏ rolling | +0,029 | [−0,002; 0,061] | không |
| bỏ phân rã | +0,016 | [−0,015; 0,044] | không |
| $p = 3$ | −0,020 | [−0,069; 0,021] | không |
| $p = 44$ | −0,007 | [−0,041; 0,026] | không |
| chỉ huấn luyện trên hàng sạch | +0,054 | [−0,038; 0,143] | không |
| truyền NaN (không điền) | +0,028 | [−0,013; 0,069] | không |
| ma trận nội suy tuyến tính (phụ, rủi ro rò rỉ) | −0,009 | [−0,041; 0,022] | không |

- **Nhóm lag đóng góp nhiều nhất**; lịch đóng góp nhỏ nhưng có ý nghĩa thống kê; rolling và phân rã không có đóng góp có ý nghĩa thống kê khi bỏ riêng, nhất quán với mùa vụ yếu ở mục 3.3. "Bỏ nhóm lag" vẫn giữ thông tin về $y_{t-1}$ qua `deseas_lag1` và rolling 6 giờ.
- **Không có bằng chứng $p = 28$ tốt hơn $p = 3$** (MAE 11,100 so với 11,080), phù hợp với gợi ý của BIC ở notebook 03.
- **Xử lý giá trị thiếu:** truyền NaN kém rõ rệt ở các hàng không sạch (MAE 12,664 so với 12,200 của forward fill; không hơn persistence ở đó). Ma trận nội suy tuyến tính có MAE thấp hơn ở hàng không sạch (12,100), nhưng ngay cả persistence tính từ ma trận này cũng tốt hơn (12,514 so với 12,647): phù hợp với việc nội suy dùng quan sát phía sau khoảng thiếu, nên đây là dấu hiệu rò rỉ chứ không phải bằng chứng nội suy tốt hơn.

### 6.4 Phân tích sai số

MAE theo giờ cao nhất ở giờ 1 (13,766) và giờ 0 (13,263), thấp nhất ở giờ 17 (9,190). Theo mức nồng độ (phân vị của train), MAE tăng từ 4,904 lên 20,231; Random Forest **kém hơn persistence ở nhóm thấp nhất** (4,904 so với 4,702). Độ lệch trung bình −0,77 µg/m³ (mô hình dự báo cao hơn thực tế). Độ quan trọng đặc trưng cho thấy mô hình gần như chỉ là hàm của giá trị giờ trước: MDI của `lag_1` là 0,9278, và hoán vị `lag_1` làm MAE tăng 80,704 trên validation 2013.

## 7. Nhân quả Granger ([notebook 09](../time_series/09_granger_causality.ipynb))

### 7.1 Thiết kế

Phần này dùng khái niệm nhân quả theo nghĩa Granger (Granger, 1969) trong khung VAR đa biến (Lütkepohl, 2005): $x$ được coi là có ích cho dự báo $y$ khi các giá trị quá khứ của $x$ cải thiện dự báo $y$, nên kết quả là về khả năng dự báo thống kê chứ không phải nhân quả cơ chế. Bảy biến (`pm2.5`, `DEWP`, `TEMP`, `PRES`, `Iws`, `Is`, `Ir`), chỉ dùng train 2010–2013. Mỗi biến được biến đổi để dừng theo **cùng quy tắc** như notebook 04: `pm2.5`, `Is`, `Ir` giữ mức gốc; `DEWP`, `TEMP`, `PRES`, `Iws` ở mức gốc cho kết luận xung đột (ADF/PP bác bỏ nhưng KPSS cũng bác bỏ) nên được chọn `seasdiff24`. **Kết luận Granger của bốn biến này vì vậy là về thay đổi so với cùng giờ hôm trước.** Lag chọn theo BIC của VAR: 25 giờ (AIC chạm trần 48, HQIC chọn 29); lag 25 một phần phản ánh cấu trúc của sai phân 24 giờ. Hai họ kiểm định, mỗi họ 42 cặp có hướng, hiệu chỉnh đa kiểm định Holm (Holm, 1979) riêng: **song biến** (chỉ có $x$ và $y$) và **có điều kiện** trên VAR 7 biến (tốn nhiều bậc tự do hơn và có thể che ảnh hưởng chủ yếu đi qua biến khác). Kiểm định có điều kiện xét liệu biến $x$ có đóng góp thông tin dự báo riêng cho $y$ hay không, sau khi đã đưa 5 biến còn lại vào mô hình. Đây là quan hệ dự báo có điều kiện trong mô hình VAR: nó không chứng minh quan hệ nhân quả ngoài đời thực, và không cho phép khẳng định đã loại bỏ hoàn toàn mọi kênh gián tiếp hay mọi yếu tố gây nhiễu (xem các hạn chế ở mục 7.3 và 9). Cài đặt kiểm định (dạng Wald qua QR) trùng `statsmodels` đến khoảng $10^{-13}$.

### 7.2 Kết quả

| Nội dung | Song biến | Có điều kiện |
|---|---|---|
| Số cặp có ý nghĩa sau Holm (lag 25) | 23/42 | 21/42 |
| Theo thống kê Wald HC1 (chỉ điều chỉnh phương sai thay đổi; Holm) | 27/42 | 22/42 |
| $\Delta R^2$ lớn nhất | 0,0171 (`pm2.5 → DEWP`) | 0,01347 (`TEMP → DEWP`) |
| $\Delta R^2$ trung vị | 0,0017 | 0,0014 |
| Số cạnh bền ở cả lag 25, 48 và 24 | 20/23 | 19/21 |

Lưu ý: hàng HC1 chỉ điều chỉnh sai số chuẩn cho phương sai sai số thay đổi, không xử lý tự tương quan của phần dư; xem mục 7.3.

Có 20 cặp có ý nghĩa ở cả hai kiểm định, 3 cặp chỉ ở song biến (`Iws → TEMP`, `pm2.5 → Iws`, `Iws → pm2.5`), 1 cặp chỉ ở có điều kiện (`Ir → pm2.5`) và 18 cặp không có ý nghĩa ở cả hai.

### 7.3 Diễn giải thận trọng

- Các quan hệ bền tập trung trong nhóm `pm2.5`, `DEWP`, `TEMP`, `PRES`, nhiều cặp hai chiều (9 cặp theo kiểm định có điều kiện). Ví dụ `DEWP → pm2.5` có $\Delta R^2$ 0,0147 (song biến) và 0,0088 (có điều kiện). `Is` và `Ir` gần như cô lập (hai biến đếm thưa, 99,06% và 95,68% giá trị bằng 0), còn `Iws` chỉ có ý nghĩa ở một số cặp và nhạy theo lag hoặc điều kiện hóa.
- Chiều `Iws → pm2.5` mất ý nghĩa khi điều kiện hóa ($\Delta R^2$ từ 0,001865 xuống 0,000387): *giả thuyết* thông tin của `Iws` đã được các biến khác chứa.
- **Ý nghĩa thống kê không đồng nghĩa ý nghĩa thực tế:** p-value Holm có thể nhỏ tới $10^{-109}$ trong khi $\Delta R^2 \le 0{,}0171$.
- **Granger chỉ cho biết khả năng dự báo thống kê, không chứng minh nhân quả thực tế.** Quan hệ hai chiều dày đặc giữa `pm2.5` và các biến khí tượng gợi ý *giả thuyết* về các điều kiện thời tiết chung chưa được mô hình hóa; chiều `pm2.5 → biến khí tượng` không nên đọc như tác động cơ chế.
- **Kiểm tra giả định:** VAR ổn định (môđun nghiệm lớn nhất 0,981); phần dư có phương sai thay đổi rõ ở 7/7 phương trình (nên báo cáo thêm thống kê Wald HC1, bền với phương sai thay đổi) và còn tự tương quan có ý nghĩa thống kê ở 6/7 phương trình (hệ số bậc 1 $\lvert\rho_1\rvert \le 0{,}0111$).
- **Giới hạn của HC1 và tự tương quan:** HC1 điều chỉnh sai số chuẩn trước hiện tượng phương sai sai số thay đổi, nhưng không xử lý tự tương quan của phần dư. Vì kiểm định chẩn đoán ghi nhận tự tương quan ở 6/7 phương trình, các suy luận dựa trên p-value HC1 vẫn có hạn chế và cần được diễn giải thận trọng; kết quả HC1 ở mục 7.2 không nên được xem là bền đồng thời với cả phương sai thay đổi và tự tương quan. Đây là một hạn chế của phân tích. Phân tích HAC/Newey–West hoặc một đặc tả động phù hợp hơn có thể là hướng kiểm tra bổ sung, nhưng chưa được thực hiện trong báo cáo này.

## 8. Thảo luận tổng hợp (Overall Discussion)

### 8.1 Các mạch chung xuyên suốt các notebook

1. **Chuỗi rất bền và mùa vụ yếu quyết định hầu hết kết quả.** ACF lag 1 = 0,9643 (notebook 03) giải thích vì sao persistence là baseline rất mạnh (notebook 08) và seasonal naive 24 giờ kém gấp khoảng 5,2 lần. Mùa vụ 24 giờ chỉ giải thích khoảng 0,8% phương sai ngoài mẫu (notebook 05), nên các đặc trưng phân rã đóng góp ít (notebook 08) và lịch đóng góp nhỏ.
2. **Gợi ý của BIC ở notebook 03 ($p = 3$) được notebook 08 ủng hộ:** $p = 3$, 28, 44 cho MAE gần như bằng nhau. Cấu hình chính vẫn giữ $p = 28$ theo thiết kế đã duyệt từ trước; báo cáo ghi nhận rằng $p = 3$ gọn hơn mà không mất độ chính xác.
3. **Phương sai thay đổi theo đợt xuất hiện nhất quán:** rolling std biến thiên 27–48% (notebook 03), sai số Random Forest tăng theo mức nồng độ (notebook 08) và phần dư của VAR có hiệu ứng phương sai thay đổi ở mọi phương trình (notebook 09), nên các kết luận thống kê dùng thêm thống kê bền với phương sai thay đổi (HC1 ở notebook 09, vốn không xử lý tự tương quan của phần dư; xem mục 7.3) và khoảng tin cậy bootstrap theo khối.
4. **Cấu trúc thiếu dữ liệu ảnh hưởng đến mọi bước sau:** vì 64,88% số giờ thiếu nằm trong khoảng ≥ 25 giờ và sai số nội suy ở đó rất lớn (notebook 02), đánh giá chính của dự báo chỉ dùng các hàng sạch (khoảng 56% số hàng test), và ma trận nội suy tuyến tính chỉ là phân tích phụ vì có nguy cơ rò rỉ.
5. **Một bài học phương pháp:** RVR trong mẫu của các phân rã không so sánh được với nhau (notebook 05); và sai phân theo mùa 24 giờ bị coi là over-differencing cho `pm2.5` (notebook 04) nhưng lại được quy tắc chọn cho bốn biến khí tượng khi chúng ở mức gốc cho kết luận xung đột (notebook 09). Điều này làm lag BIC của VAR phản ánh một phần phép biến đổi.

### 8.2 So sánh các phương pháp, nhận xét phê bình

- **Đơn giản thắng phức tạp ở nhiều nơi:** nội suy tuyến tính hơn spline và hồi quy cục bộ; hồ sơ mùa vụ cố định hơn mùa vụ STL biến động; persistence gần ngang Random Forest. Giá trị của pipeline tiền xử lý đo được nhưng khiêm tốn: toàn bộ nhóm đặc trưng ngoài lag chỉ giảm khoảng 1,1% MAE so với chỉ dùng lag (11,100 so với 11,220).
- **Kiểm soát leakage có giá trị thực tế:** việc fit hồ sơ mùa vụ trên cả chuỗi làm đổi chuỗi deseasonalized của train tối đa 1,417 µg/m³ dù chỉ sửa test, và ma trận nội suy tuyến tính cho kết quả tốt hơn ở các hàng không sạch ngay cả với baseline đơn giản; cả hai là dấu hiệu rò rỉ nếu không được kiểm soát.
- **Các kết quả "thống kê có ý nghĩa nhưng nhỏ"** xuất hiện ở nhiều nơi (RF so với persistence, hiệu ứng Granger), nên báo cáo luôn kèm cỡ ảnh hưởng và khoảng tin cậy.

## 9. Hạn chế và công việc tương lai (Limitations and Future Work)

- **Một năm test (2014) và một lần chia;** khoảng tin cậy bootstrap theo tuần không phản ánh sai lệch hệ thống do chỉ có một năm. Đánh giá chính chỉ dùng khoảng 56% số hàng test (hàng sạch).
- **Nội suy:** nguy cơ lớn nhất ở các khoảng dài; các phương pháp dùng thêm biến khí tượng hoặc đa biến chưa được thử; cơ chế thiếu chưa xác định.
- **Mùa vụ:** hồ sơ cố định, học trên train; chu kỳ năm chỉ có 4 chu kỳ nên chưa đủ cơ sở; không có đặc trưng ngày lễ vì bảng ngày lễ chưa xác minh.
- **Dự báo:** chỉ một bước; baseline chỉ gồm persistence và seasonal naive; chưa so với mô hình chuỗi thời gian cổ điển (ví dụ ARIMA) hay biến đổi mục tiêu (ví dụ log); lưới siêu tham số nhỏ, CV dùng 100 cây, hai cấu hình đầu gần như hòa; ablation dùng cùng siêu tham số của cấu hình đầy đủ.
- **Bất thường:** không có nhãn; ngưỡng là quy ước thông dụng; STL fit trên toàn chuỗi dùng thông tin tương lai; ngưỡng 3,5 không phù hợp cho STL residual.
- **Granger:** kết luận về các chuỗi đã biến đổi; mô hình tuyến tính; biến bị bỏ sót; tác động tức thời không được phát hiện; phần dư còn tự tương quan và phương sai thay đổi (HC1 chỉ điều chỉnh cho phương sai thay đổi, nên các p-value HC1 cần được diễn giải thận trọng; mục 7.3); dòng Box–Cox của `PRES` không đáng tin về số học; `Is`, `Ir` là biến đếm thưa. Phép kiểm định song biến và có điều kiện dùng cùng lag cho mọi cặp.
- **Kiểm định:** PP tự cài đặt có lệch kích thước ở mẫu nhỏ với nhiễu MA(1); các số liệu độ bền ở notebook 04 mới được mô phỏng với $T = 500$.
- **Công việc tương lai:** thêm các mô hình chuỗi thời gian và baseline mạnh hơn, đánh giá nhiều năm test (rolling origin), xác minh bảng ngày lễ để đưa đặc trưng ngày lễ vào, mô hình hóa phương sai thay đổi (ví dụ GARCH, nhưng thư viện chưa được phép), bổ sung kiểm tra Granger bằng sai số chuẩn HAC/Newey–West hoặc một đặc tả VAR động phù hợp hơn (chưa thực hiện trong báo cáo này), và kiểm chứng các giả thuyết về nguyên nhân của các sự kiện bất thường bằng nguồn bên ngoài.

## 10. Bảng truy vết số liệu (Traceability)

| Số liệu | Giá trị | Nguồn |
|---|---|---|
| Số dòng, số ô thiếu, số khoảng thiếu | 43.824; 2.067 (4,72%); 214 | notebook 01, mục 5.4–5.5; `01_pm25_na_runs.csv` |
| Phương pháp nội suy tốt nhất | linear (B: RMSE 62,62) | notebook 02, mục 5.1; `02_imputation_summary.csv` |
| ACF lag 1 của train | 0,9643 | notebook 03, mục 5.2 |
| Chuỗi được chọn (tính dừng) | `level` | notebook 04, mục 5.3; `04_metadata.json` |
| RVR STL / MSTL | 0,4021 / 0,7645 | notebook 05, mục 4.2; `05_decomposition_quality.csv` |
| $\Delta R^2$ mùa vụ tuần | −0,0040 $[-0{,}0086;\ +0{,}00005]$ | notebook 05, mục 4.3; `05_weekly_ablation_pooled.csv` |
| Số đặc trưng; hàng sạch test | 53; 4.916 (`clean_168`) | notebook 06, mục 4.4–4.5; `06_clean_window_summary.csv` |
| Kiểm tra leakage | hiệu tối đa 0,0 | notebook 06, mục 4.6; `06_leakage_audit.json` |
| Tỷ lệ cờ (train) Z / Robust Z / STL / IF | 1,83% / 3,08% / 18,23% / 1,04% | notebook 07, mục 4.3; `07_flag_rates.csv` |
| Jaccard, đồng thuận | 0,554; 632 giờ (142 sự kiện) | notebook 07, mục 4.5–4.6; `07_jaccard_*.csv` |
| MAE RF / persistence / seasonal naive | 11,100 / 11,435 / 59,905 | notebook 08, mục 4.4; `08_evaluation_main.csv` |
| Hiệu RF − persistence (MAE) | −0,334 $[-0{,}525;\ -0{,}162]$ | notebook 08, mục 4.5; `08_bootstrap_main.csv` |
| Ablation | bảng ở mục 6.3 | notebook 08, mục 4.7; `08_ablation_bootstrap.csv` |
| Granger: số cặp có ý nghĩa | 23/42; 21/42 | notebook 09, mục 4.7–4.8; `09_granger_bivariate.csv`, `09_granger_conditional.csv` |
| Độ nhạy theo lag (Granger) | 20/23; 19/21 | notebook 09, mục 4.10; `09_sensitivity_lags.csv` |

## Tài liệu tham khảo (References)

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2025). MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns. *International Journal of Operational Research*, 52(1), 79–98. https://doi.org/10.1504/IJOR.2025.143957 — Bản preprint: arXiv:2107.13462 (2021); đây là bản tiền xuất bản, không phải năm xuất bản của bài báo chính thức.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324

Chen, S. (2015). *Beijing PM2.5* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JS49

Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6, 3–73. (Chưa xác minh được DOI hoặc URL chính thức nên không ghi.)

Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366), 427–431. https://doi.org/10.1080/01621459.1979.10482531

Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424–438. https://doi.org/10.2307/1912791

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. https://www.jstor.org/stable/4615733

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

Iglewicz, B., & Hoaglin, D. C. (1993). *How to detect and handle outliers* (ASQC Basic References in Quality Control: Statistical Techniques, Vol. 16; E. F. Mykytka, Ed.). ASQC Quality Press, Milwaukee, WI. (Không có DOI được xác minh.)

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root: How sure are we that economic time series have a unit root? *Journal of Econometrics*, 54(1–3), 159–178. https://doi.org/10.1016/0304-4076(92)90104-Y

Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., & Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: Severity, weather impact, APEC and winter heating. *Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences*, 471(2182), 20150257. https://doi.org/10.1098/rspa.2015.0257

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17

Lütkepohl, H. (2005). *New introduction to multiple time series analysis*. Springer. https://doi.org/10.1007/978-3-540-27752-1

Phillips, P. C. B., & Perron, P. (1988). Testing for a unit root in time series regression. *Biometrika*, 75(2), 335–346. https://doi.org/10.1093/biomet/75.2.335

*Ghi chú xác minh.* Thông tin xuất bản được đối chiếu với trang tạp chí, nhà xuất bản hoặc cơ sở dữ liệu thư mục ngày 05/12/2026. DOI hoặc URL chỉ được ghi khi đã tra cứu thấy; mục nào chưa xác minh được thì để trống thay vì suy đoán.
