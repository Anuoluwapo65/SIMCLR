import torch     
import torch.nn.functional as F      
import torchvision  
import os       
import torch.nn as nn     
import pytorch_lightning as pl          
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor    
from src.checkpoint import data_path
from torchvision import transforms
import torch.utils.data as data           
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import STL10
from copy import deepcopy
from tqdm.notebook import tqdm 
from src.checkpoint import num_workers,device
from src.train import simclr_trainer

class Logistic_regression(pl.LightningModule):
    def __init__(self, feature_dim, num_classes, lr, weight_decay, max_epochs = 200):
        super().__init__()
        self.save_hyperparameters()
        self.models = nn.Linear(feature_dim, num_classes)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr = self.hparams.lr, weight_decay = self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones = [int(self.hparams.max_epochs*0.6),
                                                                                  int(self.hparams.max_epochs*0.8)])
        return [optimizer], [scheduler]
    

    def _calculate_loss(self, batch, mode = "train"):
        label, target = batch
        pred = self.models(label)
        loss = F.cross_entropy(pred, target)
        acc = (pred.argmax(dim = -1)== target).float().mean()

        self.log(mode +"_loss", loss)
        self.log(mode +"_acc", acc)
        return loss


    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "train")
    
    def validation_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "val")
    
    def test_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "test")
    

img_transforms = transforms.Compose([transforms.ToTensor(),
                                     transforms.Normalize((0.5,), (0.5,))])

def get_datasets():
      
    train_data = STL10(
        root=data_path,
        split="train",
        download=True,
        transform = img_transforms
    )

    test_data = STL10(
        root=data_path,
        split="test",
        download=True,
        transform= img_transforms
    )

    return  train_data, test_data



    
train_data, test_data = get_datasets()
print(f"the len of the training data", len(train_data))
print(f" the len of the test_dataset", len(test_data))


@torch.no_grad()
def prepare_dataset(model, dataset):
    network = deepcopy(model.convnet)
    network.fc = nn.Identity()
    network.eval()
    network.to(device)


    data_loader = data.DataLoader(dataset, batch_size = 256, shuffle = False, drop_last = False,num_workers = 0)
    feats, labels = [], []
    for batch_labels, batch_target in tqdm(data_loader):
        batch_labels = batch_labels.to(device)
        batch_targets = network(batch_labels)
        feats.append(batch_targets.detach().cpu())
        labels.append(batch_target)
    feats = torch.cat(feats, dim = 0)
    labels = torch.cat(labels, dim = 0)

    labels, idx = labels.sort()
    feats = feats[idx]
    return data.TensorDataset(feats, labels)

if __name__ == "__main__":
     sim_model = simclr_trainer(
    batch_size=256,
    hidden_dim=128,
    lr=1e-3,
    temperature=0.07,
    weight_decay=1e-4,
    max_epochs=200,
    )

     train_data_simclr = prepare_dataset(sim_model, train_data)
     test_data_simclr = prepare_dataset(sim_model, test_data)
     torch.save(train_data_simclr, "train_features.pt")
     torch.save(test_data_simclr, "test_features.pt")
 

     print("train_data_simclr", train_data_simclr)
     print("test_data_simclr", test_data_simclr)






   
    



    

    
