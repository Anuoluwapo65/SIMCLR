import torch      
import torch.nn as nn     
import torchvision    
from torchvision.datasets import STL10     
import torch.utils.data as data            
import torch.optim as optim    
import matplotlib.pyplot as plt              
from matplotlib.colors import to_rgba   
from torchvision import transforms
from src.checkpoint import data_path 
import pytorch_lightning as pl
class contrastive_learning(object):
    def __init__(self, base_transforms, n_views = 2):
        self.base_transforms = base_transforms
        self.n_views = n_views

    def __call__(self, x):
        return[self.base_transforms(x) for i  in range(self.n_views)]
    

constrastive_transforms = transforms.Compose([transforms.RandomHorizontalFlip(),
                                 transforms.RandomResizedCrop(size = 96),
                                 transforms.RandomApply([
                                     transforms.ColorJitter(brightness = 0.5,
                                                            contrast = 0.5,
                                                            saturation = 0.5,
                                                            hue = 0.1)], p = 0.5),
                                                            transforms.ToTensor(),
                                                            transforms.Normalize((0.5,), (0.5,))
                                ])

def get_datasets():
    unlabel_data = STL10(
        root=data_path,
        transform=contrastive_learning(constrastive_transforms, n_views=2),
        download=True,
        split="unlabeled",
    )

    train_data = STL10(
        root=data_path,
        split="train",
        download=True,
    )

    test_data = STL10(
        root=data_path,
        split="test",
        download=True,
    )

    return unlabel_data, train_data, test_data

if __name__ == "__main__":
     unlabel_data, trained_data, test_data = get_datasets()
     print("unlabel_data", unlabel_data)
     print("trained_data", trained_data)

     pl.seed_everything(42)
     Num_Images = 27
     img = torch.stack([img for idx in range(Num_Images) for img in  unlabel_data[idx][0]], dim = 0)
     img = torchvision.utils.make_grid(img, nrow = 4, padding = 2, normalize = True)
     img = img.permute(1, 2, 0)


     plt.imshow(img)
     plt.axis("off")
     plt.figure(figsize = (4, 6))
     plt.title("simple constrastive-learning Augmentation")
     plt.show()
     plt.close()


