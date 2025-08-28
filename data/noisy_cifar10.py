import numpy as np
import torchvision
from PIL import Image
from copy import deepcopy, copy
from utils.utils import noisify_dataset
from utils.logger import print_to_console
import torchvision.transforms as transforms
from torch.utils.data import  DataLoader
import os
from data.transformer.transform import TransformWSW
import json
import torch


# with all classes for ID
class NoisyCIFAR10(torchvision.datasets.CIFAR10):
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False,
                 noise_type='clean', total_noise=0.0, random_state=0, 
                 logger = None, ret_indices=False):
        super().__init__(root, train=train, transform=transform, target_transform=target_transform,
                         download=download)
        if not train:
            assert noise_type == 'clean', f'In test mode, noise_type should be clean, but got {noise_type}!'
        self.logger = logger
        self.noise_type = noise_type
        self.nb_classes = max(self.targets) + 1
        self.total_noise = total_noise
        self.noise_rate = total_noise
        self.ret_indices=ret_indices
        self.T = None
        self.mean, self.std = None, None
        # self.data_clean = deepcopy(self.data)
        num_samples = len(self.data)
        if self.train and (noise_type != 'clean'):
            self.targets = np.array(self.targets)
            self.noisy_targets = copy(self.targets)
            
            noisy_labels, self.T = noisify_dataset(self.nb_classes, self.data, self.targets.reshape(-1,1), noise_type,\
                self.noise_rate, random_state, ret_matrix=True)
            self.noisy_targets = np.array(noisy_labels).reshape(-1)
            store_path = f'data/synthetic_labels/cifar10_{noise_type}_{total_noise}_random{random_state}.json'
            if os.path.exists(store_path):
                with open(store_path, "rb") as f:
                    stored = json.load(f)
                    self.noisy_targets = stored['noisy_targets']
                    print_to_console(f'load from file ... ',style='bold', color='blue')
            else:
                with open(store_path, "w") as f:
                    data = {'noisy_targets':self.noisy_targets.tolist()}
                    json.dump(data, f)
                    print_to_console(f'synthetic to file ... ',style='bold', color='red')
                
            self.noise_or_not = (self.noisy_targets == self.targets)
        
        # recompute statistics for Open-Set secenario
        if train: 
            print('get_statistics : ', self.get_statistics())
        
            if type(self.transform) == TransformWSW:
                self.transform.reset_statistics(self.mean, self.std)
        
        # self.counter = 0
        
    def __getitem__(self, index):
        if self.noise_type != 'clean':
            img, target = self.data[index], self.noisy_targets[index]
        else:
            img, target = self.data[index], self.targets[index]

        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)
        
        if self.target_transform is not None:
            target = self.target_transform(target)
        if not self.ret_indices:
            return img,target
        else:
            return img, target, index

    def __len__(self):
        return len(self.data)

    def get_sets(self):
        if self.noise_type == 'clean':
            return None, None, None
        closed_set, open_set, clean_set = [], [], []
        # get clean,closed and open set in the original dataset
        for idx in range(self.data.shape[0]):
            if self.targets[idx] == self.nb_classes:
                open_set.append(idx)
            elif self.targets[idx] != self.noisy_targets[idx]:
                closed_set.append(idx)
            else:
                clean_set.append(idx)
        total_size = len(clean_set) + len(closed_set) + len(open_set)
        self.logger.debug(f'clean_set size = {len(clean_set)} <==> ratio = {len(clean_set)/total_size:6.3f}\n'
              f'closed_set size = {len(closed_set)} <==> ratio = {len(closed_set)/total_size:6.3f}\n'
              f'open_set size = {len(open_set)} <==> ratio = {len(open_set)/total_size:6.3f}\n'
              f'total size = {total_size}\n',block = True)
        return closed_set, open_set, clean_set

    # control the mode of Transformation
    def control(self,mode: str = '111'):
        self.mode = mode
        self.transform.control(mode)
    
    def get_statistics(self):
        mean = [self.data[:,:,:,i].mean() / 255 for i in range(3)]
        self.mean = mean
        std = [self.data[:,:,:,i].std() /255 for i in range(3)]
        self.std = std
        return mean, std
    
    def reset_noise_or_not(self):
        self.noise_or_not = self.noisy_targets == self.targets
        
    def __repr__(self):
        return f'train = {self.train} - datasets->{self.__class__.__name__} -- data->{self.data.shape}'
        
    __str__ = __repr__