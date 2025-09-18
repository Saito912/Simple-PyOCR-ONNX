import os
import argparse
import cv2
import numpy as np

from src.detection import TextDetector
from src.recognition import RecModel
from src.utils import get_rotate_crop_image


def main(args):
    """
    主函数，用于执行完整的 OCR 流程：文本检测 -> 文本识别。
    """
    # ---- 1. 参数校验 ----
    if not os.path.exists(args.image_path):
        print(f"[Error] Image file not found at: {args.image_path}")
        return

    if not os.path.exists(args.det_model_path) or not os.path.exists(args.rec_model_path):
        print(f"[Error] Model file not found. Please check model paths.")
        return

    # ---- 2. 初始化模型 ----
    print("Initializing models...")
    try:
        detector = TextDetector(model_path=args.det_model_path,
                                det_db_thresh=0.3,
                                det_db_box_thresh=0.6,
                                det_db_unclip_ratio=1.2)
        rec_model = RecModel(model_path=args.rec_model_path)
    except Exception as e:
        print(f"[Error] Failed to initialize models: {e}")
        return

    # ---- 3. 执行检测 ----
    print(f"Detecting text in '{args.image_path}'...")
    original_image, detected_boxes, _ = detector.detect(args.image_path)

    if original_image is None or detected_boxes is None or len(detected_boxes[0]) == 0:
        print("No text detected.")
        return

    # ---- 4. 循环执行识别 ----
    print("Recognizing text...")
    results = []
    # detected_boxes[0] 包含所有检测框的坐标
    for box in detected_boxes[0]:
        box = box.astype(np.float32)
        # 裁剪出旋转后的文本区域图像
        cropped_image = get_rotate_crop_image(original_image, box)

        # 对裁剪出的图像进行识别
        if cropped_image is not None and cropped_image.shape[0] > 0 and cropped_image.shape[1] > 0:
            rec_result = rec_model(cropped_image)[0]
            print(rec_result)
            results.append({
                "box": box.tolist(),
                "text": rec_result[0],
                "confidence": float(rec_result[1])
            })

    # ---- 5. 打印结构化结果 ----
    print("\n--- OCR Results ---")
    for res in results:
        print(f"Box: {res['box']}, Text: {res['text']}, Confidence: {res['confidence']:.4f}")

    # ---- 6. 可选的可视化 ----
    if args.visualize:
        print("\nVisualizing results...")
        vis_image = original_image.copy()
        for res in results:
            box_coords = np.array(res["box"]).astype(np.int32)
            cv2.polylines(vis_image, [box_coords], isClosed=True, color=(0, 255, 0), thickness=2)
            # 为了防止文字超出图片范围，这里简单处理
            text_pos = (box_coords[0][0], box_coords[0][1] - 10)
            cv2.putText(vis_image, res["text"], text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 保存或显示图片
        output_dir = os.path.dirname(args.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        cv2.imwrite(args.output_path, vis_image)
        print(f"Visualization saved to: {args.output_path}")


if __name__ == '__main__':
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="Run PP-OCRv4 ONNX inference.")

    parser.add_argument('--image_path', type=str, default='sample_images/demo.jpg',
                        help='Path to the input image.')

    parser.add_argument('--det_model_path', type=str, default='models/ppocrv4_mobile_det.onnx',
                        help='Path to the detection model.')

    parser.add_argument('--rec_model_path', type=str, default='models/ppocrv4_mobile_rec.onnx',
                        help='Path to the recognition model.')

    parser.add_argument('--visualize', action='store_true',
                        help='Whether to visualize the detection and recognition results.')

    parser.add_argument('--output_path', type=str, default='output/result.jpg',
                        help='Path to save the visualized image.')

    # 解析参数并执行主函数
    args = parser.parse_args()
    main(args)