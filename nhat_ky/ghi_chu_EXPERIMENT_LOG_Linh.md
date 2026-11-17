# Ghi chú lịch sử EXP-010 và EXP-014

## EXP-010 là kết quả cũ

EXP-010 có trong sheet Experiment_Log hiện tại: XGBoost tối ưu, Test cũ 8.368 nhãn, RMSE 0,4737; MAE 0,3287; R² 0,6511. Cột nhận xét đã ghi “SỐ CŨ: tập 25.788 dòng — không dùng cho kết quả chính”. Giữ dòng này làm lịch sử; không dùng chung với kết quả trên tập Test hiện hành 8.272 dòng.

Lưu ý khi đối chiếu lịch sử: ở các commit 0ace656 và cd05455 (03/11/2026), ID EXP-010 là Linear Regression / CV-Train, RMSE 0,5933 (số này hiện nằm ở EXP-005). Sau bản khôi phục c2433da (04/11/2026), ID EXP-010 được dùng cho XGBoost tối ưu trên Test cũ. Vì vậy khi trích EXP-010 phải ghi kèm commit hoặc ngày của bản workbook.

Bảng kết quả chính dùng EXP-018–022. Riêng XGBoost tối ưu trên tập Test chung là EXP-022, RMSE 0,4750. Không thêm lại EXP-010 dưới mã khác, không coi nó là số còn thiếu và không chạy lại Test để thay số cũ.

## EXP-014 từng có trong lịch sử Git

Các phiên bản tại commit 0ace656 và cd05455 ngày 03/11/2026 từng ghi EXP-014 cho Linear Regression, đánh giá Train, RMSE 0,6021. Bản workbook được khôi phục ở c2433da ngày 04/11/2026 không còn dòng này. Bản hiện tại giữ kết quả Linear Regression Train tương ứng tại EXP-006 (RMSE 0,6021; MAE 0,4288; R² 0,5750); CV-Train là EXP-005 (RMSE 0,5933).

Không tự tạo EXP-014 mới hoặc đánh lại số ID chỉ để lấp khoảng trống. Khoảng trống mã là vấn đề lịch sử của file hợp nhất, không phải bằng chứng cần bổ sung một lần chạy chưa tồn tại.

## Cách đối chiếu

- Đọc sheet Experiment_Log và các ghi chú EXP-010/014 trong Huong_dan của workbook hiện tại.
- Xem lịch sử thay đổi logs/experiment_log.xlsx bằng Git.
- Khi cần mở bản cũ, xuất nội dung workbook từ đúng commit ra một file kiểm tra riêng; không ghi đè workbook đang dùng của nhóm.

Tệp này chỉ giải thích nguồn gốc và cách dùng kết quả; không bổ sung dữ liệu hoặc kết quả thực nghiệm mới.
