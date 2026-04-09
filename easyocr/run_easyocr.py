import easyocr

reader = easyocr.Reader(['en'], gpu=False)   # tải model (chỉ chạy 1 lần)
result = reader.readtext('path/to/image.jpg')

print(result)