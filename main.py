import os
import warnings
from argparse import ArgumentParser

import cv2
import numpy as np
from onnxruntime import InferenceSession

warnings.filterwarnings("ignore")


class ONNXDetect:
    def __init__(self, input_size, onnx_path, session=None,confidence_threshold=0.25,iou_threshold=0.45):
        self.session = session
        if self.session is None:
            assert onnx_path is not None
            assert os.path.exists(onnx_path)
            self.session = InferenceSession(onnx_path,
                                            providers=['CUDAExecutionProvider'])

        self.input_name = self.session.get_inputs()[0].name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        shape = (1, 3, self.input_size, self.input_size)
        image = np.zeros(shape, dtype='float32')
        for _ in range(10):
            self.session.run(output_names=None,
                             input_feed={self.input_name: image})

    def __call__(self, image:"np.ndarray"):
        assert len(image.shape)==3
        x, pad, gain = self.resize(image)
        x = x.transpose((2, 0, 1))[::-1]
        x = x.astype('float32') / 255
        x = x[np.newaxis, ...]

        outputs = self.session.run(output_names=None,
                                   input_feed={self.input_name: x})[0]
        outputs = outputs[0].transpose(1, 0)

        outputs[:, 0] -= pad[1]
        outputs[:, 1] -= pad[0]

        # Extract class scores (all rows, columns 4 onwards)
        class_scores = outputs[:, 4:]  # Shape: (8400, num_classes)

        # Find maximum score and corresponding class ID for each detection
        max_scores = np.amax(class_scores, axis=1)  # Shape: (8400,)
        class_indices = np.argmax(class_scores, axis=1)  # Shape: (8400,)
        print(class_indices)

        # Filter detections based on confidence threshold
        mask = max_scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        # Apply mask to filter valid detections
        outputs = outputs[mask]  # Shape: (N, 4 + num_classes)
        scores = max_scores[mask]  # Shape: (N,)
        class_indices = class_indices[mask]  # Shape: (N,)
        # Extract bounding box coordinates (cx, cy, w, h)
        cx, cy, w, h = outputs[:, 0], outputs[:, 1], outputs[:, 2], outputs[:, 3]

        # Calculate scaled bounding box coordinates
        left = ((cx - w / 2) / gain).astype(int)
        top = ((cy - h / 2) / gain).astype(int)
        width = (w / gain).astype(int)
        height = (h / gain).astype(int)

        # Stack boxes into list of [left, top, width, height]
        boxes = np.stack(arrays=[left, top, width, height], axis=1).tolist()
        scores = scores.tolist()
        class_indices = class_indices.tolist()

        # Apply non-maximum suppression to filter out overlapping bounding boxes
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence_threshold, self.iou_threshold,0.5)

        # Iterate over the selected indices after non-maximum suppression
        nms_outputs = []
        for i in indices:
            # Get the box, score, and class ID corresponding to the index
            box = boxes[i]
            score = scores[i]
            class_id = class_indices[i]
            nms_outputs.append([*box, score, class_id])
        return nms_outputs

    # def resize(self, image):
    #     shape=image.shape
    #     r = min(self.input_size / shape[0], self.input_size / shape[1])

    #     # Compute padding
    #     pad = int(round(shape[1] * r)), int(round(shape[0] * r))
    #     w = (self.input_size - pad[0]) / 2  # w padding
    #     h = (self.input_size - pad[1]) / 2  # h padding

    #     if shape[::-1] != pad:
    #         image = cv2.resize(image, pad, interpolation=cv2.INTER_LINEAR)
    #     top, bottom = int(round(h - 0.1)), int(round(h + 0.1))
    #     left, right = int(round(w - 0.1)), int(round(w + 0.1))
    #     image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    #     return image, (top, left), min(self.input_size / shape[0], self.input_size / shape[1])
    # def resize(self, image):
    #     [height, width, _] = image.shape
    #     length = max((height, width))
    #     im = np.zeros((length, length, 3), np.uint8)
        
    #     im[0:height, 0:width] = image

    #     # Resize im to input_size x input_size
    #     image = cv2.resize(im, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
    #     return image, (0,0), self.input_size / length
    def resize(self, image):
        [height, width, _] = image.shape
        r = min(self.input_size / height, self.input_size / width)
        new_unpad = int(round(width * r)), int(round(height * r))
        dw, dh = (self.input_size - new_unpad[0]) / 2, (self.input_size - new_unpad[1]) / 2
        if width != new_unpad[0] or height != new_unpad[1]:
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return image, (top, left), r
def export(input_size):
    import onnx  # noqa
    import torch  # noqa
    import onnxsim  # noqa

    filename = './model.pt'

    model = torch.load(filename,weights_only=False)['model'].float()
    image = torch.zeros((1, 3, input_size, input_size))

    torch.onnx.export(model,
                      image,
                      filename.replace('pt', 'onnx'),
                      verbose=False,
                      opset_version=12,
                      do_constant_folding=True,
                      input_names=['inputs'],
                      output_names=['outputs'],
                      dynamic_axes=None)

    # Checks
    model_onnx = onnx.load(filename.replace('pt', 'onnx'))  # load onnx model

    # Simplify
    try:
        model_onnx, check = onnxsim.simplify(model_onnx)
        assert check, 'Simplified ONNX model could not be validated'
    except Exception as e:
        print(e)

    onnx.save(model_onnx, filename.replace('pt', 'onnx'))


def test(args):
    # Load model
    model = ONNXDetect(args.input_size, onnx_path='./weights/v8_n.onnx')

    frame = cv2.imread('zidane.jpg')
    image = frame.copy()
    outputs = model(image)
    for output in outputs:
        x, y, w, h, score, index = output
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)

        cv2.putText(frame,
                    text=f'{index}: {score * 100:.1f}%', org=(x, max(y - 10, 0)),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1.25,
                    color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)
    cv2.imwrite('output.jpg', frame)


def main():
    parser = ArgumentParser()
    parser.add_argument('--input-size', default=640, type=int)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--test', action='store_true')

    args = parser.parse_args()

    if args.export:
        export(args.input_size)
    if args.test:
        test(args)


if __name__ == "__main__":
    main()
