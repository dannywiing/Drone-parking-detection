import torch
import torchvision.transforms as T

# convert the rois from the coordinate based [k, 4, 2] format to the roi_pool format [k, 5] with the order [batch_idx, x1, y1, x2, y2]
def polys_to_rois_k5(polys: torch.Tensor, image_w, image_h, device=None):
    batch_idx = 0

    polys = polys.to(device)

    if polys.ndim == 2: 
        polys = polys.unsqueeze(0)

    # convert normilized coordinates to real coordinates
    polys = polys.clone()
    polys[..., 0] *= float(image_w)
    polys[..., 1] *= float(image_h)

    # calculat bounding boxes from the polygons
    x1 = polys[..., 0].min(dim=1).values
    y1 = polys[..., 1].min(dim=1).values
    x2 = polys[..., 0].max(dim=1).values
    y2 = polys[..., 1].max(dim=1).values

    # create the rois in the format [batch_idx, x1, y1, x2, y2]
    boxes = torch.stack([x1, y1, x2, y2], dim=1).to(device)
    bidx = torch.full((boxes.shape[0], 1), float(batch_idx), dtype=boxes.dtype, device=boxes.device)
    rois_k5 = torch.cat([bidx, boxes], dim=1)
    return rois_k5

# function flip half of the images randomly to increase training variation
def augment_image(image: torch.Tensor, rois: torch.Tensor):
    rois = rois.clone()

    # flip either horizontally, vertically, both or not at all 25% of the time each
    random_value = torch.randint(0, 4, (1,)).item()
    if random_value == 0:
        # no augmentation
        pass
    elif random_value == 1:
        # horizontal flip
        image, rois = horizontal_flip(image, rois)
    elif random_value == 2:
        # vertical flip
        image, rois = vertical_flip(image, rois)
    elif random_value == 3:
        # horizontal and vertical flip
        image, rois = horizontal_flip(image, rois)
        image, rois = vertical_flip(image, rois)

    image = change_color(image)

    return image, rois

# flip the image horizontally and adjust the rois
def horizontal_flip(image: torch.Tensor, rois: torch.Tensor):
    # flip image
    flipped_image = torch.flip(image, dims=[-1])

    # flip rois
    flipped_rois = rois.clone()
    flipped_rois[..., 0] = 1.0 - flipped_rois[..., 0]

    return flipped_image, flipped_rois

# flip the image vertically and adjust the rois
def vertical_flip(image: torch.Tensor, rois: torch.Tensor):
    # flip image
    flipped_image = torch.flip(image, dims=[-2])

    # flip rois
    flipped_rois = rois.clone()
    flipped_rois[..., 1] = 1.0 - flipped_rois[..., 1]

    return flipped_image, flipped_rois

def change_color(image: torch.Tensor):
    image = image.clone()
    # apply color jitter with a probability of 50%
    if torch.rand(1).item() < 0.5:
        image = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)(image)

    return image

if __name__ == "__main__":
    # test the augment_image function
    image = torch.randn(3, 224, 224)
    rois = torch.tensor([[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]], [[0.3, 0.3], [0.4, 0.3], [0.4, 0.4], [0.3, 0.4]]])
    augmented_image, augmented_rois = augment_image(image, rois)
    print("Augmented ROIs:")
    print(augmented_rois)