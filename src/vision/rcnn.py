# this python class in going contaiin our cnn to recognize empty parking

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50
from torchvision.ops.misc import FrozenBatchNorm2d

from torchvision.ops import roi_pool

# these are the two classes we want to predict
classes = ["empty", "occupied"]


class rcnn_cardetector(nn.Module):

    # defines all the layers of the rcnn
    def __init__(self, roi_size=(224, 224)):
        super().__init__()
        self.roi_size = roi_size

        # use the resnet50 as the backbone of our model
        self.backbone = resnet50(weights="IMAGENET1K_V1", norm_layer=FrozenBatchNorm2d)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, len(classes))

        for name, param in self.backbone.named_parameters():
            if "layer4" in name or "fc" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    # forward the image through every layer off the rcnn
    def forward(self, image, rois):
        
        roi_images = roi_pool(image, rois, output_size=self.roi_size)
    

        # forward the rois through the backbone
        outputs = self.backbone(roi_images)

        return outputs


# test the model locally
if __name__ == "__main__":
    model = rcnn_cardetector()
    output = model.forward(torch.randn(1, 3, 224, 224), torch.tensor([[0, 22, 22, 180, 180]], dtype=torch.float32))

    print(output)