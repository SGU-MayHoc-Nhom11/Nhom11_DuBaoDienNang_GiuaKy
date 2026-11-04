# Dự thảo mục "Thiết kế thực nghiệm" và "Kết quả bước đầu" (Linh)

> Trạng thái: nháp Ngày 5. Mọi con số truy được về `logs/experiment_log.xlsx` (ID ghi trong ngoặc).
> Chỗ có dấu **[ĐIỀN]** cần số từ `06_phan_tich_sai_so.ipynb` sau khi chạy với XGBoost trên máy có đúng phiên bản thư viện.

## 5.x Thiết kế thực nghiệm

**Bài toán.** Hồi quy chuỗi thời gian có giám sát: dự báo công suất tác dụng toàn phần trung bình của giờ t+1 từ thông tin đến hết giờ t.

**Tập dòng dùng chung.** Từ 34.588 dòng đặc trưng, nhóm loại bỏ (1) 168 dòng đầu chuỗi vì chưa đủ lịch sử cho lag/rolling 168 giờ, (2) dòng thiếu nhãn (nhãn không được điền), (3) dòng không tính được Naive t−1 hoặc t−24. Còn **33.817 dòng**, và mọi mô hình, kể cả baseline, được huấn luyện và chấm trên đúng tập dòng này. Lý do: nếu baseline và mô hình học máy được chấm trên các tập dòng khác nhau thì sai số không so sánh trực tiếp được.

**Chia dữ liệu theo thời gian, không xáo trộn.** Chia theo thời điểm của nhãn (giờ t+1): Train gồm nhãn từ 12/2006 đến 11/2009 (**25.545 dòng**, 75,5%), Test gồm nhãn từ 12/2009 đến 11/2010 (**8.272 dòng**, 24,5%). Chia theo thời điểm nhãn để không có nhãn của giai đoạn Test lọt vào Train. Code kiểm tra bằng `assert` rằng Train kết thúc trước khi Test bắt đầu và không trùng mốc thời gian (`src/split.py`). Tỷ lệ khoảng 75/25 cho phép Test chứa đủ bốn mùa. Lưu ý: dữ liệu gốc kết thúc ngày 26/11/2010 nên nhãn Test cuối cùng là 26/11/2010 21:00, tức 11/2010 không đủ tháng.

**Chọn mô hình và tinh chỉnh chỉ trong Train.** Dùng `TimeSeriesSplit` 5 fold: mỗi fold huấn luyện trên quá khứ và kiểm tra trên đoạn kế tiếp. Khoảng 4.260 dòng đầu của Train (xấp xỉ 6 tháng) chỉ làm dữ liệu huấn luyện, không có dự đoán validation. Imputer và scaler fit lại trong từng fold. Chuẩn hóa chỉ áp dụng cho Linear Regression; cây quyết định không cần.

**Baseline.** Naive t−1 (công suất giờ trước), Naive t−24 (cùng giờ ngày trước), Linear Regression có chuẩn hóa. Đây là mốc để đo mức cải thiện của Random Forest và XGBoost.

**Độ đo.** RMSE (tiêu chí chọn cấu hình, vì phạt nặng các đỉnh lớn mà dự báo phụ tải cần quan tâm), MAE (sai số trung bình dễ diễn giải theo kW), R² (tỷ lệ phương sai giải thích được so với dự báo bằng trung bình).

**Tinh chỉnh.** `GridSearchCV` + `TimeSeriesSplit` cho XGBoost, lưới 8 cấu hình (learning_rate ∈ {0,05; 0,1} × max_depth ∈ {3; 6} × n_estimators ∈ {100; 200}), chọn theo RMSE CV-Train. Cấu hình được chốt: learning_rate=0,05, max_depth=6, n_estimators=100 (EXP-013).

**Quy trình với Test.** Cấu hình chốt bằng CV-Train trước khi nhìn Test. Test được chấm một lần (EXP-018 đến EXP-022) bởi Nhung. Phân tích sai số ở mục dưới chỉ dự đoán bằng mô hình đã lưu, không huấn luyện hay chỉnh tham số lại.

**Kiểm soát rò rỉ và công bằng.** Đặc trưng chỉ dùng dữ liệu đến hết giờ t (lag và rolling dùng `shift`), có `assert` kiểm tra; cùng bộ 26 đặc trưng, cùng tập dòng, cùng cách chia cho mọi mô hình; hạt giống `random_state=42`.

## 6.x Kết quả bước đầu

### Bảng Train, CV-Train, Test (RMSE, kW)

| Mô hình | Train | CV-Train | Test | Train so với CV | Test so với CV |
|---|---:|---:|---:|---:|---:|
| Naive t−1 | 0,6955 | 0,6841 | 0,6282 | +1,7% | −8,2% |
| Naive t−24 | 0,9851 | 0,9414 | 0,8411 | +4,6% | −10,7% |
| Linear Regression | 0,6021 | 0,5933 | 0,5471 | +1,5% | −7,8% |
| Random Forest mặc định | 0,1999 | 0,5573 | 0,4841 | −64,1% | −13,1% |
| XGBoost mặc định | 0,3453 | 0,5814 | (không chạy Test) | −40,6% | – |
| XGBoost tối ưu | 0,4697 | 0,5294 | 0,4750 | −11,3% | −10,3% |

Nguồn: EXP-001 đến 006 (Naive, riêng LR lấy EXP-010, EXP-014, EXP-020), EXP-010 đến 022. Naive không có bước huấn luyện nên cột Train của Naive chỉ là sai số trên toàn Train.

### Kết quả Test

| Mô hình | RMSE | MAE | R² |
|---|---:|---:|---:|
| XGBoost tối ưu | 0,4750 | 0,3292 | 0,6504 |
| Random Forest mặc định | 0,4841 | 0,3365 | 0,6367 |
| Linear Regression | 0,5471 | 0,3941 | 0,5361 |
| Naive t−1 | 0,6282 | 0,4156 | 0,3884 |
| Naive t−24 | 0,8411 | 0,5721 | −0,0964 |

### Nhận xét

1. **Mô hình hợp lý và vượt baseline.** XGBoost tối ưu giảm RMSE Test 24,4% so với Naive t−1 (0,6282 → 0,4750) và 13,2% so với Linear Regression. Naive t−24 có R² âm: chép nguyên giá trị cùng giờ hôm trước tệ hơn dự báo bằng trung bình, vì hành vi dùng điện hộ gia đình đổi theo từng ngày chứ không lặp lại chính xác.
2. **Overfitting.** Random Forest mặc định overfit rõ: RMSE Train 0,1999 chỉ bằng khoảng 36% RMSE CV 0,5573. XGBoost mặc định cũng overfit ở mức vừa (0,3453 so với 0,5814). XGBoost sau tinh chỉnh khoảng cách nhỏ hơn rõ (0,4697 so với 0,5294), tức tinh chỉnh vừa giảm lỗi CV từ 0,5814 xuống 0,5294 (−8,9%) vừa giảm overfitting. Linear Regression gần như không overfit (Train 0,6021, CV 0,5933) nhưng sai số cao nhất trong ba mô hình học máy, nên thiên về **underfitting**: quan hệ giữa các đặc trưng và công suất giờ sau không hoàn toàn tuyến tính.
3. **Vì sao Test thấp hơn CV ở mọi mô hình.** RMSE Test thấp hơn CV từ 7,8% đến 13,1%, kể cả với Naive t−1 (−8,2%), vốn không học gì từ dữ liệu. Vì vậy mức giảm này phản ánh giai đoạn Test dễ dự báo hơn các fold validation, không phải do mô hình tốt bất thường. Khi đối chiếu sai số theo mùa ở mục 5 của notebook 06, cần ghi nhận điều này. Không nên diễn giải rằng "mô hình tổng quát hóa tốt hơn dự kiến".
4. **Khoảng cách giữa XGBoost và Random Forest nhỏ.** Trên Test hai mô hình chênh 0,0091 kW (1,9%). Trên CV, độ lệch chuẩn RMSE giữa các fold khoảng 0,05 đến 0,06 kW, lớn hơn mức chênh này, nên không nên kết luận XGBoost "chắc chắn" hơn RF. XGBoost được chọn vì RMSE CV-Train thấp hơn (0,5294 so với 0,5573), nhẹ hơn nhiều (tệp mô hình ~150 KB so với ~56 MB) và huấn luyện nhanh hơn (CV 5 fold: lưới 8 cấu hình mất khoảng 59 giây, RF mặc định 219 giây).
5. **Sai số theo giờ, mùa, ngày thường và cuối tuần.** **[ĐIỀN]** từ `06_sai_so_theo_nhom` sau khi chạy với XGBoost. Gợi ý đối chiếu với EDA của Hân: đỉnh công suất lúc 20h, thấp nhất lúc 4h, mùa đông cao hơn mùa hè.
6. **Mô hình sai ở đâu.** **[ĐIỀN]** từ mục 6 của notebook (10 giờ sai nhiều nhất, sai số theo phân vị công suất). Khi chạy thử với Linear Regression trên Test, sai số tập trung ở nhóm công suất cao nhất (RMSE 0,851 ở phân vị cao nhất so với 0,323 ở phân vị thấp nhất, dự báo thấp hơn thực tế ở các đỉnh). Cần kiểm tra lại xu hướng này với XGBoost trước khi viết vào báo cáo.

### Trả lời RQ3 (nháp)

Mô hình dựa trên cây (Random Forest, XGBoost) cho sai số thấp hơn Linear Regression và hai baseline Naive trên cùng dữ liệu, cùng cách chia và cùng độ đo. Trong hai mô hình cây, XGBoost sau tinh chỉnh thấp hơn nhẹ và ít overfit hơn. Bằng chứng: bảng Train, CV-Train, Test ở trên.

### Hạn chế (ghi thẳng vào báo cáo)

- Test là một năm duy nhất của một hộ gia đình tại Pháp, không suy rộng cho hộ khác.
- Dữ liệu kết thúc 26/11/2010, nên Test thiếu 4 ngày cuối tháng 11.
- Khoảng cách RF và XGBoost nằm trong dao động giữa các fold.
- Khó khăn thật: mất 168 dòng đầu chuỗi do lag 168 giờ; ban đầu hai thành viên dùng hai tập dòng khác nhau (25.546 và 25.788 dòng) nên phải chạy lại toàn bộ so sánh trên tập chung; Random Forest chạy lâu (CV 5 fold khoảng 219 giây).
