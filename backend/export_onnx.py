from pathlib import Path
import torch
from transformers import AutoModel
from ultralytics import YOLO


def main():
    # 1. Export YOLOv8 tiger detector to ONNX
    yolo_pt = Path("best_yolov8.pt")
    if yolo_pt.exists():
        print("Exporting best_yolov8.pt -> best_yolov8.onnx ...")
        yolo = YOLO(str(yolo_pt))
        yolo.export(format="onnx", imgsz=640, opset=14)

    # 2. Export DINOv2-small to ONNX
    print("Exporting facebook/dinov2-small -> dinov2_small.onnx ...")
    dino = AutoModel.from_pretrained("facebook/dinov2-small")
    dino.eval()
    dummy = torch.randn(1, 3, 224, 224)

    class DinoClsWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            out = self.m(pixel_values=pixel_values)
            return out.last_hidden_state[:, 0, :]

    wrapper = DinoClsWrapper(dino).eval()
    torch.onnx.export(
        wrapper,
        dummy,
        "dinov2_small.onnx",
        input_names=["pixel_values"],
        output_names=["cls_embedding"],
        opset_version=18,
        do_constant_folding=True,
        external_data=False,
    )
    print("ONNX export complete.")


if __name__ == "__main__":
    main()
