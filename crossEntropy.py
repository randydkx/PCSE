import os
import pathlib
import time
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.core import accuracy
from utils.builder import *
from utils.utils import *
from utils.meter import AverageMeter
from utils.logger import Logger, print_to_logfile, print_to_console, step_flagging
from utils.model import Model
from PIL import ImageFile
from utils.utils import variable_to_numpy
ImageFile.LOAD_TRUNCATED_IMAGES = True
import warnings
warnings.filterwarnings('ignore')

def adjust_learning_rate(cfg, optimizer, epoch, lr_plan, beta1_plan):
    for param_group in optimizer.param_groups:
        param_group['lr']=lr_plan[epoch]
        param_group['betas']=(beta1_plan[epoch], 0.999) # Only change beta1

def train(cfg, train_loader, epoch, model, optimizer, logger=None):
    logger.debug( 'Training ...' )
    
    train_total=0
    train_correct=0 

    for i, (images, labels, indexes) in enumerate(tqdm(train_loader)):
        ind=indexes.cpu().numpy().transpose()
        if i>cfg.num_iter_per_epoch:
            break
      
        images = images.cuda()
        labels = labels.cuda()
        # Forward + Backward + Optimize
        logits1=model(images)
        acc = accuracy(logits1, labels, topk=(1, ))[0]
        train_total+=1
        train_correct+=acc
        loss = F.cross_entropy(logits1, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (i+1) % cfg.log_freq == 0 or (i + 1)==len(train_loader):
            logger.debug ('Epoch [%d/%d], Iter [%d/%d] Training Accuracy: %.4F, Loss: %.4f' 
                  %(epoch+1, cfg.epochs, i+1, len(train_loader), acc, loss.item()))

    train_acc=float(train_correct)/float(train_total)
    return train_acc

def extract_features(cfg, eval_loader, model, logger):
    logger.debug('Computing features...')
    model.eval()
   
    features = None
    labels = torch.zeros(len(eval_loader.dataset), dtype=torch.long)
    probs_net_all = torch.zeros(len(eval_loader.dataset), cfg.n_classes) 
    logits = torch.zeros(len(eval_loader.dataset), cfg.n_classes) 
    for idx, (images, targets, indices) in enumerate(tqdm(eval_loader)):
        with torch.no_grad():
            images = images.cuda()
            feat, logits_net = model(images, ret_feature = True)
            if idx == 0:
                features = feat
            else:
                features = torch.cat([features, feat], dim = 0)
            labels[indices] = targets.data.cpu()
            probs_net_all[indices] = F.softmax(logits_net, dim=1).data.cpu()
            logits[indices] = logits_net.data.cpu()
    
    return features, labels, probs_net_all, logits

# Evaluate the Model using mean prediction of the two networks
def evaluate(cfg, test_loader, train_loader, eval_loader, epoch, model, logger=None):
    logger.debug ('Evaluating ...')
    model.eval()    # Change model to 'eval' mode.
    
    accmeter_top1 = AverageMeter()
    accmeter_top5 = AverageMeter()
    
    for images, labels, _ in tqdm(test_loader):
        images = Variable(images).cuda()
        labels = Variable(labels).cuda()
        logits = model(images)
        label_distribution = F.softmax(logits, dim=1)
        if cfg.dataset in ['webvision']:
            acc_1, acc_5 = accuracy(label_distribution, labels, topk=(1, 5))
            accmeter_top1.update(acc_1, labels.size(0))
            accmeter_top5.update(acc_5, labels.size(0))
        else:
            acc_1 = accuracy(label_distribution, labels, topk=(1, ))[0]
            accmeter_top1.update(acc_1, labels.size(0))
 
    acc_1 = accmeter_top1.avg
    if cfg.dataset in ['webvision']:
        acc_5 = accmeter_top5.avg
    
    if cfg.dataset in ['webvision']:
        return acc_1, acc_5
    else:
        return acc_1

def main(cfg, device):
    cfg.use_fp16 = False if device.type == 'cpu' else cfg.use_fp16

    # logging ----------------------------------------------------------------------------------------------------------------------------------------
    logger_root = f'Results/{cfg.dataset}'
    if not os.path.isdir(logger_root):
        os.makedirs(logger_root, exist_ok=True)
    logtime = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    if cfg.resume is None:
        if cfg.__dict__.__contains__('exp'):
            os.makedirs(f'{logger_root}/{cfg.exp}', exist_ok=True)
            result_dir = os.path.join(f'{logger_root}/{cfg.exp}', f'{cfg.log}-{logtime}_gpu[{cfg.gpu}]')
        else:
            os.makedirs(f'{logger_root}/{cfg.log_prefix}', exist_ok=True)
            result_dir = os.path.join(f'{logger_root}/{cfg.log_prefix}', f'{cfg.log}-{logtime}_gpu[{cfg.gpu}]')
        logger = Logger(logging_dir=result_dir, DEBUG=False)
        logger.set_logfile(logfile_name='log.txt')
    else:
        result_dir = cfg.result_dir
        logger = Logger(logging_dir=cfg.result_dir, DEBUG=False)
        logger.set_logfile('log.txt')
    save_config(cfg, f'{result_dir}/config.cfg')
    save_params(cfg, f'{result_dir}/params.json', json_format=True)
    logger.debug(f'Result Path: {result_dir}')
    cfg.result_dir = result_dir

    
    # model, optimizer, scheduler --------------------------------------------------------------------------------------------------------------------
    n_classes = cfg.n_classes
    
    print_to_console(f'> number of classes: {n_classes}', color='red')
    
    cnn = Model(cfg=cfg, num_classes=n_classes, MLP_classifier = cfg.MLP_classifier).to(device)
    if cfg.multigpu:
        logger.debug(f'using multigpu ... size = {len(cfg.devices_ids)}')
        # without device_ids, it will include all devices by default
        cnn = nn.DataParallel(cnn, device_ids = list(range(len(cfg.devices_ids))))

    # log network
    with open(f'{result_dir}/network.txt', 'w') as f:
        f.writelines(cnn.__repr__())

    # Adjust learning rate and betas for Adam Optimizer
    epoch_decay_start = 80
    mom1 = 0.9
    mom2 = 0.1
    lr_plan = [cfg.lr] * cfg.epochs
    beta1_plan = [mom1] * cfg.epochs
    for i in range(epoch_decay_start, cfg.epochs):
        lr_plan[i] = float(cfg.epochs - i) / (cfg.epochs - epoch_decay_start) * cfg.lr
        beta1_plan[i] = mom2

    #  dataloader ----------------------------------------------------------------------------------------------------------------------------
    train_loader, eval_loader, test_loader = build_data(cfg, mode='100', logger=logger, ret_indices=True, eval_loader_ret=True)
    
    optimizer = torch.optim.Adam(cnn.parameters(), lr=cfg.lr)
    
    # meters -----------------------------------------------------------------------------------------------------------------------------------------
    train_loss = AverageMeter()
    
    # resume -----------------------------------------------------------------------------------------------------------------------------------------
    if cfg.resume is not None:
        assert os.path.isfile(cfg.resume), 'no checkpoint.pth exists!'
        logger.debug(f'---> loading {cfg.resume} <---')
        checkpoint = torch.load(f'{cfg.resume}')
        start_epoch = checkpoint['epoch']
        # original net
        best_accuracy = checkpoint['best_accuracy']
        best_epoch = checkpoint['best_epoch']
        if cfg.multigpu:
            # multi/single gpu to multi gpu
            cnn.module.load_state_dict(checkpoint['state_dict'])
        else:
            # multigpu/single gpu to single gpu
            cnn.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint["state_dict"].items()})
        # optimizer
        optimizer.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint["optimizer"].items()})
    else:
        start_epoch = 0
        best_accuracy = 0.0
        best_epoch = None

    # training ---------------------------------------------------------------------------------------------------------------------------------------
    for epoch in range(start_epoch, cfg.epochs):
        start_time = time.time()

        # pre-step in this epoch
        train_loss.reset()
        curr_lr = [group['lr'] for group in optimizer.param_groups]
        logger.debug(f'Epoch:[{epoch + 1:>3d}/{cfg.epochs:>3d}]  Lr:[{curr_lr[0]:.5f}]')
        
        
        cnn.train()
        adjust_learning_rate(cfg, optimizer, epoch, lr_plan, beta1_plan)
        
        train(cfg, train_loader, epoch, cnn, optimizer, logger)
        
        # evaluate models
        if not cfg.dataset in ['webvision']:
            test_acc=evaluate(cfg, test_loader, train_loader, eval_loader, epoch, cnn, logger = logger)
        else:
            test_acc, test_acc_5=evaluate(cfg, test_loader, train_loader, eval_loader, epoch, cnn, logger = logger)

        if test_acc > best_accuracy:
            best_accuracy = test_acc
            best_epoch = epoch + 1
            torch.save(cnn.state_dict(), f'{result_dir}/best_epoch_cnn.pth')
        
        if cfg.multigpu:
            # save checkpoint
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': cnn.module.state_dict(),
                'best_epoch': best_epoch,
                'best_accuracy': best_accuracy,
                'optimizer': optimizer.state_dict(),
            }, filename=f'{result_dir}/checkpoint.pth')
        else:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': cnn.state_dict(),
                'best_epoch': best_epoch,
                'best_accuracy': best_accuracy,
                'optimizer': optimizer.state_dict(),
            }, filename=f'{result_dir}/checkpoint.pth')

        # logging this epoch
        runtime = time.time() - start_time
        
        if not cfg.dataset in ['webvision']:
            logger.info(f'epoch: {epoch + 1:>3d} | '
                        f'epoch runtime: {runtime:6.2f} sec | '
                        f'net test acc: {test_acc:>6.3f} | '
                        f'best accuracy: {best_accuracy:6.3f} @ epoch: {best_epoch:03d}'
                        )
        else:
            logger.info(f'epoch: {epoch + 1:>3d} | '
                        f'epoch runtime: {runtime:6.2f} sec | '
                        f'net test acc@1: {test_acc:>6.3f} | '
                        f'net test acc@5: {test_acc_5:>6.3f} | '
                        f'best accuracy: {best_accuracy:6.3f} @ epoch: {best_epoch:03d}'
                        )

    # rename results dir -----------------------------------------------------------------------------------------------------------------------------
    os.rename(result_dir, f'{result_dir}-bestAcc_{best_accuracy:.4f}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('--gpu', type=str)
    parser.add_argument('--log_prefix', type=str)
    parser.add_argument('--lr', type = float)
    parser.add_argument('--exp', type=str, default=None)
    parser.add_argument('--corruption_type', type = str)
    parser.add_argument('--dataset', type = str)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--random_state', type=int)
    parser.add_argument('--total_noise', type=float)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--net', type=str)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--result_dir', type=str)
    
    args = parser.parse_args()

    config = load_from_cfg(args.config)
    override_config_items = [k for k, v in args.__dict__.items() if k != 'config' and v is not None]
    for item in override_config_items:
        config.set_item(item, args.__dict__[item])
    if config.dataset in ['clothing1M', 'food101', 'animal10N', 'webvision']:
        config.realworld = True
        config.log = f'{config.log_prefix}_{config.dataset}-{config.net}'
    else:
        config.realworld = False
        config.log = f'{config.log_prefix}-{config.corruption_type}_{config.dataset}_totalnoise{config.total_noise}-{config.net}'
    
    
    return config

if __name__ == '__main__':
    params = parse_args()
    dev = set_device(params.gpu)
    if type(params.gpu) == str:
        split_ = params.gpu.split(',')
        if len(split_) != 1:
            params.multigpu = True
            params.devices_ids = list(range(int(split_[0]), int(split_[-1]) + 1))
    elif type(params.gpu) == int:
        params.multigpu = False
        params.devices_ids = [params.gpu]
    else:
        NotImplementedError(f'unsuppoted gpu type {params.gpu}')
    
    print(params)
    
    script_start_time = time.time()
    main(params, dev)
    script_runtime = time.time() - script_start_time
    print(f'Runtime of this script {str(pathlib.Path(__file__))} : {script_runtime:.1f} seconds ({script_runtime/3600:.3f} hours)')
