# Xử lý ảnh ban đêm

Mã nguồn gồm khử sương Li–Tan–Brown và tăng sáng ảnh thiếu sáng bằng cấu trúc cải tiến của Zero-DCE. Người chạy tự cung cấp ảnh và trọng số.

## Khử sương

Từ thư mục gốc, chạy các lệnh sau.

    python -m pip install -r night_traffic/requirements.txt
    python -m night_traffic.enhance input.jpg -o output.png

## Tăng sáng và giảm nhiễu màu

Chuyển vào thư mục mã tăng sáng bên dưới.

    cd "night_traffic/Zero-DCE_extension/Zero-DCE++"
    python -m pip install -r requirements.txt

Đặt ảnh RGB trong các thư mục con của \`data/test_data/\` và đặt checkpoint tương thích \`Epoch99.pth\` trong \`snapshots_Zero_DCE++/\`. Chạy \`python lowlight_test.py\` để tạo ảnh tăng sáng trong \`data/result_Zero_DCE++/\`.

Dùng \`python adaptive_spatial_blend.py --help\` để xem cách pha ảnh đầu vào với ảnh tăng sáng. Hàm \`filter_chroma_channels\` trong \`chroma_filter.py\` nhận ảnh RGB 8 bit sau bước pha và lọc trung vị hai kênh sắc độ. Mã huấn luyện nằm trong \`lowlight_train.py\`.

Thông tin trích dẫn và giấy phép nằm trong [tài liệu mã nguồn gốc](night_traffic/Zero-DCE_extension/README.md).
