import cv2
import numpy as np
import onnxruntime

from src.db_postprocess import DBPostProcess


class TextDetector:
    def __init__(self, model_path, det_db_thresh=0.3, det_db_box_thresh=0.6, det_db_unclip_ratio=1.5):
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.postprocess = DBPostProcess(thresh=det_db_thresh,
                                         box_thresh=det_db_box_thresh,
                                         unclip_ratio=det_db_unclip_ratio, )
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        self.mean = np.array(mean).reshape((1, 1, 3)).astype("float32")
        self.std = np.array(std).reshape((1, 1, 3)).astype("float32")
        self.target_h, self.target_w = 352, 96

    def preprocess(self, image):
        """
        对输入图像进行预处理。
        将图像按比例缩放后，放到input_tensor的左上角。
        """
        src_h, src_w, _ = image.shape
        input_tensor = np.zeros((1, 3, self.target_h, self.target_w), np.float32)

        # 计算等比缩放比例
        scale = min(self.target_h / src_h, self.target_w / src_w)
        new_w, new_h = int(src_w * scale), int(src_h * scale)

        # resize
        resized_image = cv2.resize(image, (new_w, new_h))
        resized_image = resized_image.astype(np.float32) / 255.0

        # 标准化
        resized_image -= self.mean
        resized_image /= self.std
        # HWC to CHW
        resized_image = resized_image.transpose((2, 0, 1))

        # 填到 input_tensor 左上角
        input_tensor[0, :, 0:new_h, 0:new_w] = resized_image

        return input_tensor, (new_h, new_w), scale


    def detect(self, image_path):
        """
        执行完整的检测流程，并返回用于可视化的中间结果。
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Unable to read image at {image_path}")
            return None, None, None

        original_image = image.copy()
        h, w, c = image.shape
        # 预处理
        input_tensor, (new_h, new_w), scale = self.preprocess(image)

        # 模型推理
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        pred_map = outputs[0][:, :, :new_h, :new_w]
        print(pred_map.shape, "1")
        # 后处理
        boxes = self.postprocess(pred_map, [(h, w, scale, scale)])
        return original_image, boxes, pred_map

    @staticmethod
    def visualize_boxes(image, boxes, output_path="detection_result.jpg"):
        """
        可视化检测到的边界框。
        """
        if not boxes:
            print("No text detected.")
        else:
            for box in boxes:
                cv2.polylines(image, [box.reshape(-1, 2)], isClosed=True, color=(0, 255, 0), thickness=2)

        cv2.imwrite(output_path, image)
        print(f"Detection result with boxes saved to {output_path}")

    @staticmethod
    def visualize_heatmap(pred_map, original_image, output_path="heatmap_result.jpg"):
        """
        可视化模型的原始输出概率图 (pred_map)。
        """
        if pred_map.ndim == 3 and pred_map.shape[0] == 1:
            pred_map = pred_map[0]
        # 1. 将概率图（0-1范围）转换为 0-255 的 uint8 图像
        heatmap = (pred_map * 255).astype(np.uint8)

        # 2. 应用伪彩色映射，使其更易于观察
        colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # 3. 将热力图的大小调整回原始图像大小
        h, w, _ = original_image.shape
        resized_heatmap = cv2.resize(colored_heatmap, (w, h))

        # 4. 将热力图与原图叠加，增加可读性
        superimposed_img = cv2.addWeighted(original_image, 0.6, resized_heatmap, 0.4, 0)

        # 5. 保存结果
        cv2.imwrite(output_path, superimposed_img)
        print(f"Heatmap visualization saved to {output_path}")

