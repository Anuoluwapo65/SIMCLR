import torch      
import torch.nn as nn       
import torchvision   
from src.checkpoint import checkpoint_path    
import pytorch_lightning as pl        
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
import torch.nn.functional as F 
from src.checkpoint import device
import os
from src.augementation import get_datasets
import torch.utils.data as data
from torch.utils.data import DataLoader,Dataset
from src.checkpoint import num_workers

class SIMCLR(pl.LightningModule):
    def __init__(self, lr, hidden_dim, temperature, weight_decay, max_epochs = 200):
        super().__init__()
        self.save_hyperparameters()
        assert self.hparams.temperature > 0.0, "the temperature gradient must be greater than 0.0, it must be positive"

        self.convnet = torchvision.models.resnet18(num_classes = 4*hidden_dim)

        self.convnet.fc = nn.Sequential(
            self.convnet.fc,
            nn.ReLU(inplace = True),
            nn.Linear(4*hidden_dim, hidden_dim)
        )



    def configure_optimizers(self):
         optimizer = torch.optim.AdamW(self.parameters(), weight_decay = self.hparams.weight_decay,  lr = self.hparams.lr)
         scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = self.hparams.max_epochs, eta_min = self.hparams.lr/50)
         return [optimizer], [scheduler]
    

    def info_loss(self, batch, mode = "train"):
        img, _ = batch
        img = torch.cat(img, dim = 0)

        feats = self.convnet(img)
        feats = F.normalize(feats, dim=1)
        print("img_shape",img.shape)
        print("feats",feats.shape)
        cos_sim = F.cosine_similarity(feats[:,None,:], feats[None, :, :], dim = -1)
        self_mask = torch.eye(cos_sim.shape[0], dtype = torch.bool, device = cos_sim.device)
        cos_sim.masked_fill_(self_mask, -9e-15)
        ### finding the positive-examples 
        pos_mask = self_mask.roll(shifts = cos_sim.shape[0]//2, dims = 0)
        ### InfoNCELoss 
        cos_sim = cos_sim / self.hparams.temperature
        nll = -cos_sim[pos_mask] + torch.logsumexp(cos_sim, dim = -1)
        nll = nll.mean()

        ### logging loss 
        self.log(mode+"_loss", nll)

        comb_sim = torch.cat([cos_sim[pos_mask][:,None],
                              cos_sim.masked_fill(pos_mask, -9e-15)], dim = -1)
        sim_argsort = torch.argsort(comb_sim, descending = False, stable = False).argmin(dim = -1)

        self.log(mode+"_acc_top_",(sim_argsort == 0).float().mean())
        self.log(mode+"_acc_top5_",(sim_argsort<5).float().mean())
        self.log(mode+"_acc_mean_poss",1+sim_argsort.float().mean())

        return nll 
    

    def training_step(self, batch, batch_idx):
        return self.info_loss(batch, mode = "train")
    
    def validation_step(self, batch, batch_idx):
        return self.info_loss(batch, mode = "val")
    



def simclr_trainer(batch_size,max_epochs = 500,**kwargs):
        trainer = pl.Trainer(default_root_dir=os.path.join(checkpoint_path, "SIMCLR"),
                             devices = 1,
                             accelerator = "auto",
                             max_epochs = 180,
                             min_epochs = 30,
                             callbacks = [ModelCheckpoint(save_weights_only=True, mode = "max",monitor = "_acc_mean_poss"),LearningRateMonitor("epoch")]
                             )
        
        trainer.logger._log_graph = True
        trainer.logger._default_hp_metrics = False

        pretrained_filename = os.path.join(checkpoint_path, "SIMCLR.ckpt")
        if os.path.isfile(pretrained_filename):
            print(f"downloading this filename from pretrained_file {pretrained_filename} the pretrained_filemodel")
            model = SIMCLR.load_from_checkpoint(pretrained_filename)
        else:
            

# Create datasets once
            unlabel_data, train_data, = get_datasets()
            pl.seed_everything(42)
            train_loader = data.DataLoader(unlabel_data, drop_last = True, batch_size = batch_size,shuffle = True, num_workers = num_workers)
            val_loader = data.DataLoader(train_data, drop_last = False, batch_size = batch_size, shuffle = False, num_workers = num_workers)
            model = SIMCLR(max_epochs = max_epochs, **kwargs)
            trainer.fit(model, train_loader,val_loader)
            model = SIMCLR.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
            
        return  model
      

        

  

    


if __name__ == "__main__":
    sim_model = simclr_trainer(batch_size = 256,
                               hidden_dim = 128,
                               lr = 5e-18,
                               temperature = 0.07,
                               weight_decay = 1e-4,
                               max_epochs = 200)
    
    
    print("model", sim_model)
    




        
        


    









