import os 
import torch     
import torch.nn as nn    
import torchvision   
from torchvision.datasets import STL10 
import urllib.request  
from urllib.error import HTTPError


data_path = "./data_path/"
checkpoint_path = "./checkpoint_path"

num_workers = os.cpu_count()
device = torch.device("cuda:0") if torch.cuda.is_available()else torch.device("cpu")
torch.backends.cudnn.determinstic =  True
torch.backends.cudnn.benchmark = False              

base_url =  "https://raw.githubusercontent.com/phlippe/saved_models/main/tutorial17/"
pretrained_filenames =  ["SimCLR.ckpt", "ResNet.ckpt",
                    "tensorboards/SimCLR/events.out.tfevents.SimCLR",
                    "tensorboards/classification/ResNet/events.out.tfevents.ResNet"]
pretrained_filenames +=[f"LogisticRegression_{size}.ckpt" for size in [10, 20, 50, 100, 200, 500]]
os.makedirs(checkpoint_path, exist_ok = True)

def pretrained_filepath(base_url, pretrained_filenames, checkpoint_path):
    for file in pretrained_filenames:
        file_path = os.path.join(checkpoint_path, file)
        os.makedirs(os.path.dirname(file_path), exist_ok = True)
        if not os.path.isfile(file_path):
            file_url = base_url + file
            print(f"downloading this file_path {file_url}")
            try:
                urllib.request.urlretrieve(file_url, file_path)
            except HTTPError as e:
                print("downloading this filename from the google drive", e)




if __name__ == "__main__":
    print("using this device",device)
    print("using this num_workers", num_workers)

    pretrained_filepath(base_url, pretrained_filenames, checkpoint_path)

