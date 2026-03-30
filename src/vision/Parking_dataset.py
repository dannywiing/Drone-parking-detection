from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import json
import torch
import os

BASE_DIR = Path(__file__).resolve().parent
image_path = BASE_DIR.parent / "data" / "images"
annotations_path = BASE_DIR.parent / "data" / "annotations.json"

# transform = transforms.Compose([
#     transforms.Resize((224, 224)),   # match your model input
#     transforms.ToTensor(),
# ])



class ParkingDataset(Dataset):
    """Dataset for parking lot images with split-based annotations JSON.

    Annotation file structure:
    { "train": {
            "file_nams": "[image1.jpg, image2.jpg, ...]",
            "rois_list": [[x1, y1, x2, y2], ...],
            "occupancy_list": [0, 1, ...]
    }
      "validation": {
            "file_names": "[image1.jpg, image2.jpg, ...]",
            "rois_list": [[x1, y1, x2, y2], ...],
            "occupancy_list": [0, 1, ...]
      }
        "test": {
            "file_names": "[image1.jpg, image2.jpg, ...]",
            "rois_list": [[x1, y1, x2, y2], ...],
            "occupancy_list": [0, 1, ...]
        }
    """
    def __init__(self, image_dir=image_path, annotations_file=annotations_path, res=(224, 224)):
        self.image_dir = Path(image_dir).resolve()
        self.train_samples = []
        self.validation_samples = []
        self.test_samples = []
        self.combined_samples = []
        self.res = res

        # Load annotations
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)
            print(f"Loaded annotations for splits: {list(annotations.keys())}")
            for split, data in annotations.items():
                print(f"Processing split: {split} with {len(data['file_names'])} samples")
                for file_name, roi, occupancy in zip(data['file_names'], data['rois_list'], data['occupancy_list']):
                    sample = {
                        'file_name': file_name,
                        'roi': roi,
                        'occupancy': occupancy
                    }
                    normalized_split = split.strip().lower()
                    if normalized_split == "train":
                        self.train_samples.append(sample)
                    elif normalized_split == "valid":
                        self.validation_samples.append(sample)
                    elif normalized_split == "test":
                        self.test_samples.append(sample)

                    self.combined_samples.append(sample)

    def getTrainSamples(self):
        return self.train_samples

    def getValidationSamples(self):
        return self.validation_samples

    def getTestSamples(self):
        return self.test_samples
    
    def __len__(self):
        return len(self.combined_samples)
        
    def __getitem__(self, index):
        return self.combined_samples[index]

    # collate function used to specify how the batch is formed when dataloader is creating batches.
    def collate_fn(self, batch):
        # convert every images in the batch to a image, rezise it to 224,224 and convert it to a tensor
        images = []
        for item in batch:
            item = item["file_name"]
            image_path = os.path.join(self.image_dir, item)
            image = Image.open(image_path).convert("RGB")
            image = transforms.Resize(self.res)(image)
            image = transforms.ToTensor()(image)
            images.append(image)

        images = torch.stack(images)  # keep the format [B, C, H, W]
       
        rois = [item["roi"] for item in batch]
        occupancy = [item["occupancy"] for item in batch]
        return [images, rois, occupancy]

    # create dataloaders for each split, shuffle only the training data
    def create_dataset(self, batch_size=32):
        data_loader_train = torch.utils.data.DataLoader(self.train_samples, batch_size=batch_size, shuffle=True, collate_fn=self.collate_fn)
        data_loader_validation = torch.utils.data.DataLoader(self.validation_samples, batch_size=batch_size, shuffle=False, collate_fn=self.collate_fn)
        data_loader_test = torch.utils.data.DataLoader(self.test_samples, batch_size=batch_size, shuffle=False, collate_fn=self.collate_fn)
        return data_loader_train, data_loader_validation, data_loader_test

    
# if executes from this file, test the dataset loading and transformation
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    dataset = ParkingDataset()
    train_loader, validation_loader, test_loader = dataset.create_dataset()
    print(f"Number of training samples: {len(train_loader.dataset)}")
    print(f"Number of validation samples: {len(validation_loader.dataset)}")
    print(f"Number of test samples: {len(test_loader.dataset)}")