import os  
import torch  
import time            
import torch.nn as nn       
import torch.nn.functional as F        
import torchvision   
from src.checkpoint import checkpoint_path 
import pytorch_lightning as pl         
from pytorch_lightning.callbacks import ModelCheckpoint,LearningRateMonitor       
import torch.utils.data as data             
from torch.utils.data import DataLoader 
from src.train2 import Logistic_regression  
num_workers = os.cpu_count()

train_data_simclr = torch.load("train_features.pt",weights_only=False)
test_data_simclr = torch.load("test_features.pt",weights_only=False)

def eval_model(train_feat_size, test_feat_size, batch_size, model_suffix, max_epochs = 100, **kwargs):
    trainer = pl.Trainer(default_root_dir = os.path.join(checkpoint_path, "Logistic-Regression-Evaluation"),
                         accelerator = "auto",
                         devices = 1, 
                         max_epochs = max_epochs,
                         min_epochs = 20, 
                         max_steps = -1,
                         min_steps = 1,
                         callbacks=[ModelCheckpoint(save_weights_only = True, monitor = "train_acc", mode = "max"), 
                                    LearningRateMonitor("epoch")])
    trainer.logger._log_graph = True
    trainer.logger._default_hp_metrics = False


    train_loader = data.DataLoader(train_feat_size, batch_size = batch_size, shuffle = True,num_workers = 0, drop_last = True)
    test_loader = data.DataLoader(test_feat_size, batch_size = batch_size, drop_last = False, num_workers = 0, shuffle = False)

   

    pretrained_filename = os.path.join(checkpoint_path, f"logistic_regression{model_suffix}.ckpt")
    if os.path.isfile(pretrained_filename):
        model = Logistic_regression.load_from_checkpoint(pretrained_filename)
    else:
        pl.seed_everything(42)
        model = Logistic_regression(**kwargs)
        trainer.fit(model, train_loader, test_loader)


    train_results = trainer.test(model, train_loader, verbose = False)
    test_results = trainer.test(model, test_loader, verbose = False)


    results = {"train_result":train_results[0]["test_acc"], "test_result":test_results[0]["test_acc"]}
    return model,results 


def get_smaller_dataset(dataset, num_img_label):
    new_dataset = data.TensorDataset(*[t.unflatten(0,(10, -1))[:,:num_img_label].flatten(0,1)for t in dataset.tensors])
    return new_dataset



if __name__ == "__main__":
 results = {}
 for num_img_label in [10, 20, 50, 200, 500]:
    sub_train_net = get_smaller_dataset(train_data_simclr, num_img_label)
    _, small_results = eval_model(batch_size = 64,
                                  train_feat_size = sub_train_net,
                                  test_feat_size = test_data_simclr,
                                  lr = 1e-7,
                                  model_suffix = num_img_label,
                                  feature_dim=train_data_simclr.tensors[0].shape[1],
                                  num_classes = 10,
                                  weight_decay = 1e-7)
    results[num_img_label] = small_results


datasets = sorted([k for k in results])
test_scores = [results[k]["test_result"]for k in datasets]

for k, scores in zip (datasets,test_scores):
   print(f"Test_accuracy of the value{k:3d} images per scores of the values is: {100*scores:4.2f}%")











    




