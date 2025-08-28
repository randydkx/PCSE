import os
import torch.nn as nn
import torch.optim as optim
import torchvision
from data.noisy_cifar10 import NoisyCIFAR10
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from copy import deepcopy
import numpy as np
from data.transformer.transform import TransformWSW, TransformWSW_realworld
import math


def build_data(cfg, mode, logger=None, ret_indices=False, eval_loader_ret = False):
    """ build dataloader
    Args:
        cfg: configuration
        mode: for data transformation control, '100' means weak-augmentation only
        logger: logger
        ret_indices: whether return the indices of samples"""
    if cfg.dataset == 'cifar10':
        train_data = NoisyCIFAR10(cfg.root_for_dataset, 
                                  train=True, 
                                  transform=TransformWSW(None, None, size_image=cfg.size_image), 
                                  download=True, 
                                  noise_type=cfg.corruption_type, 
                                  total_noise=cfg.total_noise,
                                  logger = logger, 
                                  ret_indices=ret_indices,
                                  random_state=cfg.random_state,
                                  )
        # reset dataset mean and std cause they should be recomputed when ood data changes
        # in our PCSE paper, since no ood data is used in training, so the statistics is not changed, one can ignore this point
        cifar_test_transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=train_data.transform.mean, std=train_data.transform.std)
        ])
        test_data = NoisyCIFAR10(cfg.root_for_dataset,
                                 train=False,
                                 transform=cifar_test_transform,
                                 download=True,
                                 noise_type='clean',
                                 logger = logger, 
                                 ret_indices=ret_indices,
                                 random_state=cfg.random_state,
                                    )
        # control the augmentation  mode
        logger.debug(train_data.__repr__())
        logger.debug(test_data.__repr__())
        train_data.control(mode=mode)
        train_data.get_sets()
        train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
        if eval_loader_ret:
            eval_data = NoisyCIFAR10(cfg.root_for_dataset, 
                                  train=True, 
                                  transform=cifar_test_transform, 
                                  download=True, 
                                  noise_type=cfg.corruption_type, 
                                  total_noise=cfg.total_noise,
                                  logger = logger, 
                                  ret_indices=ret_indices,
                                  random_state=cfg.random_state,
                                  )
            eval_loader = DataLoader(eval_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
            return train_loader, eval_loader, test_loader
        else:
            return train_loader, test_loader
    else:
        raise AssertionError('not implemented for dataset \"{cfg.dataset}\"')


# optimizer, scheduler -------------------------------------------------------------------------------------------------------------------------------
def build_sgd_optimizer(params, lr, weight_decay):
    return optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9, nesterov=True)


def build_adam_optimizer(params, lr):
    return optim.Adam(params, lr=lr, betas=(0.9, 0.999))


def build_cosine_lr_scheduler(optimizer, total_epochs, last_epoch = -1):
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=0, last_epoch = last_epoch)

def get_cosine_schedule_with_warmup(optimizer,
                                    num_warmup_steps,
                                    num_training_steps,
                                    num_cycles=7./16.,
                                    last_epoch=-1):
    def _lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        no_progress = float(current_step - num_warmup_steps) / \
            float(max(1, num_training_steps - num_warmup_steps))
        return max(0., math.cos(math.pi * num_cycles * no_progress))

    return LambdaLR(optimizer, _lr_lambda, last_epoch)

def get_opt_sched(model,lr,warmup,total_steps,weight_decay,opt = 'sgd'):
    no_decay = ['bias', 'bn']
    grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(
            nd in n for nd in no_decay)], 'weight_decay': weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(
            nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    if opt == 'sgd':
        optimizer = optim.SGD(grouped_parameters, lr=lr,
                              momentum=0.9, nesterov=True)
    elif opt == 'adam':
        optimizer = optim.Adam(grouped_parameters, lr=2e-3)

    # args.epochs = math.ceil(args.total_steps / args.eval_step)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup, total_steps)

    return  optimizer, scheduler
