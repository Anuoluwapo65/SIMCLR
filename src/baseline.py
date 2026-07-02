import torch     
import torch.nn as  nn     
import torchvision   
from torchvision import transforms
from torchvision.datasets import STL10 
import torch.utils.data as data            
from torch.utils.data import dataloader   
import pytorch_lightning as pl         
from pytorch_lightning.callbacks import ModelCheckpoint,LearningRateMonitor   
import torch.optim as optim
import torch.nn.functional as F 
from src.checkpoint import checkpoint_path
from src.checkpoint import data_path
import os
num_workers = os.cpu_count()
class baseline(pl.LightningModule):
    def __init__(self, num_classes, lr, weight_decay, max_epochs = 200):
        super().__init__()
        self.save_hyperparameters()
        self.model = torchvision.models.resnet18(num_classes = num_classes)



    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr = self.hparams.lr, weight_decay = self.hparams.weight_decay)
        schedulers = torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones = [int(self.hparams.max_epochs*0.9),
                                                          int(self.hparams.max_epochs*0.6)],
                                                          gamma = 0.1,
                                                          )
        return [optimizer], [schedulers]
    

    def _calculate_loss(self, batch, mode = "train"):
        label, target = batch 
        pred = self.model(label)
        loss = F.cross_entropy(pred, target)
        acc = (pred.argmax(dim = -1)==target).float().mean()


        self.log(mode +"_loss", loss)
        self.log(mode + "_acc", acc)

        return loss


    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "train")


    def validation_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "val")
    
    def test_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode = "test")
    



train_transforms = transforms.Compose([transforms.RandomHorizontalFlip(),
                                       transforms.RandomResizedCrop(size = 96, scale = (0.2, 0.8)),
                                       transforms.RandomGrayscale(p = 0.6),
                                       transforms.GaussianBlur(kernel_size = 9, sigma = (0.2,0.8)),
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.5,), (0.5,))])

test_transforms = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize((0.5,), (0.5))])

def get_data():
    train_set = STL10(root = data_path,
                      split = "train",
                      folds = 3,
                      transform = train_transforms,
                      download = True)
    
    test_set = STL10(root = data_path,
                     split = "test",
                     folds = 4,
                     transform = test_transforms,
                     download = False)
    
    return train_set, test_set
   
train_set, test_set = get_data()
    



def baseline_resnet(batch_size, max_epochs = 100, **kwargs):
    trainer = pl.Trainer(default_root_dir =os.path.join(checkpoint_path, "Baseline_resnet"),
                         accelerator = "auto",
                         devices = 1,
                         num_nodes = 1,
                         max_epochs = max_epochs,
                         callbacks=[ModelCheckpoint(save_weights_only = True, monitor = "val_acc", mode = "max"),
                                    LearningRateMonitor("epoch")])
    trainer.logger._default_hp_metrics = False
    trainer.logger._log_graph = True

    train_loader = data.DataLoader(train_set, batch_size = batch_size, shuffle = True, num_workers = num_workers, drop_last = True, pin_memory = False)
    test_loader = data.DataLoader(test_set, batch_size = batch_size, shuffle = False, drop_last = False, num_workers = num_workers, pin_memory = 0)

    pretrained_filename = os.path.join(checkpoint_path, "baseline_resnet.ckpt")
    if os.path.isfile(pretrained_filename):
        print(f"downloading this file_name from {pretrained_filename}")
        model = baseline.load_from_checkpoint
    else:
        pl.seed_everything(42)
        model = baseline(**kwargs)
        trainer.fit(model, train_loader, test_loader)
        model = baseline.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    train_results = trainer.test(model, train_loader, verbose = False)
    test_results = trainer.test(model, test_loader, verbose = False)

    results = {"train_results":train_results[0]["test_acc"], "test_results":test_results[0]["test_acc"]}
    return model, results


if __name__ == "__main__":
    result_models, result_resnet = baseline_resnet(batch_size = 64,
                                                   max_epochs = 100,
                                                   num_classes = 10,
                                                   weight_decay = 1e-3,
                                                   lr = 1e-3
                                                   )
    print(f"the trainig results of the value:{100*result_resnet["train_results"]:4.2}%f")
    print(f"the testing results of the values :{100*result_resnet["test_results "]:4.2}% f")







   
