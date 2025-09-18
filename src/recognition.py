import cv2
import numpy as np
import onnxruntime

import math

from src.ctc_decode import CTCLabelDecode


def resize_norm_img(img, image_shape):
    imgC, imgH, imgW = image_shape
    # todo: change to 0 and modified image shape
    max_wh_ratio = imgW * 1.0 / imgH
    h, w = img.shape[0], img.shape[1]
    ratio = w * 1.0 / h
    max_wh_ratio = max(max_wh_ratio, ratio)
    imgW = int(imgH * max_wh_ratio)
    if math.ceil(imgH * ratio) > imgW:
        resized_w = imgW
    else:
        resized_w = int(math.ceil(imgH * ratio))
    resized_image = cv2.resize(img, (resized_w, imgH))
    resized_image = resized_image.astype("float32")
    if image_shape[0] == 1:
        resized_image = resized_image / 255
        resized_image = resized_image[np.newaxis, :]
    else:
        resized_image = resized_image.transpose((2, 0, 1)) / 255
    resized_image -= 0.5
    resized_image /= 0.5
    padding_im = np.zeros((imgC, imgH, imgW), dtype=np.float32)
    padding_im[:, :, 0:resized_w] = resized_image
    valid_ratio = min(1.0, float(resized_w / imgW))
    return padding_im


class RecModel:
    def __init__(self, model_path):
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.decode = CTCLabelDecode()
        self.target_h, self.target_w = 48, 128

    def __call__(self, img):
        input_im = resize_norm_img(img,(3,self.target_h,self.target_w))[np.newaxis]
        outputs = self.session.run([self.output_name], {self.input_name: input_im})[0]
        out = self.decode(outputs)
        return out

if __name__ == '__main__':
    model = RecModel('weights/ppocrv4_mobile_rec.onnx')
    inp = cv2.imread('1.jpg')
    model(inp)


