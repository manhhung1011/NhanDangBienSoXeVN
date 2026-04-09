 
import os
import cv2
import argparse
import easyocr
import numpy as np
import re

DEFAULT_OUTPUT_DIR = r"D:\TestAI\Datatrain"
USE_GPU = True

VIETNAM_PROVINCE_CODES = {
    11:"Cao Bằng",12:"Lạng Sơn",14:"Quảng Ninh",15:"Hải Phòng",16:"Hải Phòng",
    17:"Thái Bình",18:"Nam Định",19:"Phú Thọ",20:"Thái Nguyên",21:"Yên Bái",
    22:"Tuyên Quang",23:"Hà Giang",24:"Lào Cai",25:"Lai Châu",26:"Sơn La",
    27:"Điện Biên",28:"Hòa Bình",29:"Hà Nội",30:"Hà Nội",31:"Hà Nội",
    32:"Hà Nội",33:"Hà Nội",34:"Hải Dương",35:"Ninh Bình",36:"Thanh Hóa",
    37:"Nghệ An",38:"Hà Tĩnh",39:"Đồng Nai",40:"Hà Nội",41:"Đà Nẵng",
    42:"Quảng Nam",43:"Đà Nẵng",44:"Quảng Ngãi",45:"Bình Định",46:"Phú Yên",
    47:"Đắk Lắk",48:"Đắk Nông",49:"Lâm Đồng",50:"TP.HCM",51:"TP.HCM",
    52:"TP.HCM",53:"TP.HCM",54:"TP.HCM",55:"TP.HCM",56:"TP.HCM",
    57:"TP.HCM",58:"TP.HCM",59:"TP.HCM",60:"Đồng Nai",61:"Bình Dương",
    62:"Long An",63:"Tiền Giang",64:"Vĩnh Long",65:"Cần Thơ",66:"Đồng Tháp",
    67:"An Giang",68:"Kiên Giang",69:"Cà Mau",70:"Tây Ninh",71:"Bến Tre",
    72:"Bà Rịa - Vũng Tàu",73:"Quảng Bình",74:"Quảng Trị",75:"Huế",
    76:"Quảng Ngãi",77:"Bình Định",78:"Phú Yên",79:"Khánh Hòa",
    80:"Cơ quan TW",81:"Gia Lai",82:"Kon Tum",83:"Sóc Trăng",
    84:"Trà Vinh",85:"Ninh Thuận",86:"Bình Thuận",88:"Vĩnh Phúc",
    89:"Hưng Yên",90:"Hà Nam",92:"Quảng Nam",93:"Bình Phước",
    94:"Bạc Liêu",95:"Hậu Giang",97:"Bắc Kạn",98:"Bắc Giang",
    99:"Bắc Ninh",101:"Hà Nội",102:"TP.HCM"
}
ALPHA_DICT = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'K', 9: 'L', 10: 'M', 11: 'N', 12: 'P',
              13: 'R', 14: 'S', 15: 'T', 16: 'U', 17: 'V', 18: 'X', 19: 'Y', 20: 'Z', 21: '0', 22: '1', 23: '2', 24: '3',
              25: '4', 26: '5', 27: '6', 28: '7', 29: '8', 30: '9', 31: "Background"}

# ALPHA_DICT mở rộng cho tiếng Việt (bao gồm ký tự đặc biệt)
VIETNAMESE_ALPHA_DICT = {
    0: 'A', 1: 'Ă', 2: 'Â', 3: 'B', 4: 'C', 5: 'D', 6: 'Đ', 7: 'E', 8: 'Ê', 9: 'G', 10: 'H', 11: 'I', 12: 'K', 13: 'L', 14: 'M', 15: 'N', 16: 'O', 17: 'Ô', 18: 'Ơ', 19: 'P', 20: 'Q', 21: 'R', 22: 'S', 23: 'T', 24: 'U', 25: 'Ư', 26: 'V', 27: 'X', 28: 'Y', 29: 'Z',
    30: '0', 31: '1', 32: '2', 33: '3', 34: '4', 35: '5', 36: '6', 37: '7', 38: '8', 39: '9', 40: "Background"
}


def post_process(text):
    text = text.strip().upper()
    text = text.replace('O', '0').replace('I', '1')
    match = re.match(r'^(\d{2,3})([A-Z])(\d{4})$', text)
    if match:
        return text, True
    return text, False

def calculate_accuracy(recognized_text, ground_truth):
    """
    Tính accuracy của text nhận diện so với ground truth
    Returns: (accuracy_percentage, correct_chars, total_chars)
    """
    if not ground_truth:
        return 0, 0, len(recognized_text)
    
    recognized = recognized_text.strip().upper()
    ground_truth = ground_truth.strip().upper()
    
    # So sánh ký tự từng cái một
    correct_chars = 0
    max_length = max(len(recognized), len(ground_truth))
    
    for i in range(max_length):
        if i < len(recognized) and i < len(ground_truth):
            if recognized[i] == ground_truth[i]:
                correct_chars += 1
    
    accuracy = (correct_chars / max_length * 100) if max_length > 0 else 0
    return accuracy, correct_chars, max_length

def extract_ground_truth_from_filename(filename):
    """
    Trích xuất ground truth từ tên file
    Định dạng hỗ trợ:
    - image_29A1234.jpg -> 29A1234
    - 72-C112511.jpg -> 72C112511
    - 29A1234_test.jpg -> 29A1234
    """
    name = os.path.splitext(filename)[0]
    # Tìm phần chứa plate number (số-chữ-số)
    # Hỗ trợ: 2-3 số + 1-2 chữ + 4-6 số (với hoặc không dấu -)
    match = re.search(r'(\d{2,3})-?([A-Z]{1,2})-?(\d{4,6})', name)
    if match:
        plate = match.group(1) + match.group(2) + match.group(3)
        return plate
    return None

def draw(image, results):
    detected_texts = []
    for (box, text, conf) in results:
        text, valid = post_process(text)
        text = text.replace(' ', '')
        detected_texts.append((text, conf, valid))

        pts = np.array(box).astype(int)
        color = (0,255,0) if valid else (0,165,255)

        cv2.polylines(image, [pts], True, color, 2)

        x, y = pts[0]
        y = max(y, 30)

        province_code = None
        if text[:3].isdigit():
            province_code = int(text[:3])
        elif text[:2].isdigit():
            province_code = int(text[:2])

        province_name = VIETNAM_PROVINCE_CODES.get(province_code, "Unknown")

        label = f"{text} | {province_name} ({conf:.2f})"

        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x, y - h - 15), (x + w, y), color, -1)

        cv2.putText(image, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return image, detected_texts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True, help="Image or folder path")
    parser.add_argument("--output", "-o", default=None, help="Output filename")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gpu", action="store_true", help="Enable GPU")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU")
    parser.add_argument("--calculate-accuracy", action="store_true", help="Tính accuracy (folder mode)")
    parser.add_argument("--debug", action="store_true", help="Chế độ debug - xem ground truth được trích xuất")
    args = parser.parse_args()

    input_path = args.image
    output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    gpu = not args.no_gpu and (args.gpu or USE_GPU)
    reader = easyocr.Reader(['vi'], gpu=gpu)

    if os.path.isdir(input_path):
        process_folder(input_path, output_dir, reader, args.calculate_accuracy, args.debug)
    else:
        process_single_image(input_path, output_dir, reader, args)

def process_folder(folder_path, output_dir, reader, calculate_accuracy=False, debug=False):
    """
    Xử lý tất cả ảnh trong folder
    """
    files = [f for f in os.listdir(folder_path)
             if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    results_list = []
    total_accuracy = 0
    valid_count = 0
    
    print(f"\n{'='*80}")
    print(f"Xử lý folder: {folder_path}")
    print(f"Tổng số ảnh: {len(files)}")
    if calculate_accuracy:
        print(f"Chế độ: Tính accuracy")
    if debug:
        print(f"Chế độ: Debug (xem ground truth)")
    print(f"{'='*80}\n")
    
    for idx, file in enumerate(files, 1):
        full_path = os.path.join(folder_path, file)
        
        image = cv2.imread(full_path)
        if image is None:
            print(f"[{idx}] {file} - LỖI: Không thể đọc ảnh")
            continue
        
        results = reader.readtext(image)
        image_out, detected_texts = draw(image, results)
        
        out_path = os.path.join(output_dir, f"out_{file}")
        cv2.imwrite(out_path, image_out)
        
        # Lấy text nhận diện đầu tiên (biển số)
        recognized_text = detected_texts[0][0] if detected_texts else "KHÔNG NHẬN DIỆN"
        confidence = detected_texts[0][1] if detected_texts else 0
        is_valid = detected_texts[0][2] if detected_texts else False
        
        # Tính accuracy nếu được yêu cầu
        accuracy_str = ""
        if calculate_accuracy or debug:
            ground_truth = extract_ground_truth_from_filename(file)
            if debug:
                print(f"[{idx}] {file}")
                print(f"    Ground truth trích xuất: {ground_truth}")
                print(f"    Text nhận diện: {recognized_text}")
            if ground_truth:
                accuracy, correct, total = calculate_accuracy(recognized_text, ground_truth)
                total_accuracy += accuracy
                valid_count += 1
                accuracy_str = f" | Accuracy: {accuracy:.1f}% ({correct}/{total})"
            else:
                accuracy_str = " | Accuracy: N/A (không có ground truth)"
        
        if not debug:
            status = "✓" if is_valid else "✗"
            print(f"[{idx}] {file}")
            print(f"    Kết quả: {recognized_text} | Confidence: {confidence:.4f} {accuracy_str} {status}")
        
        results_list.append({
            'file': file,
            'recognized': recognized_text,
            'confidence': confidence,
            'valid': is_valid
        })
    
    # In kết quả tổng hợp
    if calculate_accuracy and valid_count > 0:
        avg_accuracy = total_accuracy / valid_count
        print(f"\n{'='*80}")
        print(f"TỔNG HỢP:")
        print(f"Tổng ảnh xử lý: {len(files)}")
        print(f"Ảnh có ground truth: {valid_count}")
        print(f"Accuracy trung bình: {avg_accuracy:.2f}%")
        print(f"{'='*80}\n")
    
    return results_list

def process_single_image(image_path, output_dir, reader, args):
    """
    Xử lý một ảnh duy nhất
    """
    image = cv2.imread(image_path)
    results = reader.readtext(image)
    
    image, detected_texts = draw(image, results)
    
    if args.output:
        out_path = os.path.join(output_dir, args.output)
    else:
        base = os.path.basename(image_path)
        out_path = os.path.join(output_dir, f"out_{base}")
    
    cv2.imwrite(out_path, image)
    
    print(f"\n{'='*80}")
    print(f"Kết quả OCR: {image_path}")
    print(f"{'='*80}")
    
    for (_, text, conf) in results:
        text, valid = post_process(text)
        text = text.replace(' ', '')
        
        province_code = None
        if text[:3].isdigit():
            province_code = int(text[:3])
        elif text[:2].isdigit():
            province_code = int(text[:2])
        
        province_name = VIETNAM_PROVINCE_CODES.get(province_code, "Unknown")
        
        status = "✓" if valid else "✗"
        print(f"{text} | {province_name} | Confidence: {conf:.4f} {status}")
    
    print(f"Ảnh đầu ra: {out_path}\n")

def test_alpha_dict():
    print("ALPHA_DICT gốc:")
    for k, v in ALPHA_DICT.items():
        print(f"{k}: {v}")
    
    print("\nVIETNAMESE_ALPHA_DICT (mở rộng cho tiếng Việt):")
    for k, v in VIETNAMESE_ALPHA_DICT.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test-alpha":
        test_alpha_dict()
    else:
        main()