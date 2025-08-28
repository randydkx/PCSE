import os
import pathlib
import time
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.core import accuracy, evaluate
from utils.builder import *
from utils.utils import *
import sklearn
from utils.meter import AverageMeter
from utils.logger import Logger, print_to_logfile, print_to_console, step_flagging
from utils.model import Model
from utils.models.resnet import resnet18
from PIL import ImageFile
from utils.utils import variable_to_numpy
ImageFile.LOAD_TRUNCATED_IMAGES = True
from utils.others.PCSE import PCSE_utils as utils
from torchvision import transforms
import warnings
warnings.filterwarnings("ignore")

def get_raw_data(target_data_loader, num_classes, num_val):
    flag = 0
    total_data, total_label = 0, 0
    validation_index = []
    test_index = []
    
    label_count = np.empty(num_classes)
    label_count.fill(num_val)
    
    for data, target, _ in target_data_loader:
        data, target = data.cuda(), target.cuda()
        if flag == 0:
            total_label = target
            total_data = data
        else:
            total_label = torch.cat((total_label, target), 0)
            total_data = torch.cat((total_data, data), 0)
        flag = 1
    
    for index in range(0, total_data.size(0)):
        label = total_label[index]
        if label_count[label] > 0:
            validation_index.append(index)
            label_count[label] -= 1
        else:
            test_index.append(index)
            
    return total_data, total_label, validation_index, test_index

def get_validation(total_data, total_label, validation_index, test_index):
    output = []
    output.append(total_data.index_select(0, torch.LongTensor(validation_index).cuda()))
    output.append(total_label.index_select(0, torch.LongTensor(validation_index).cuda()))
    output.append(total_data.index_select(0, torch.LongTensor(test_index).cuda()))
    output.append(total_label.index_select(0, torch.LongTensor(test_index).cuda()))
    
    return output

def adjust_learning_rate(optimizer, epoch, decreasing_lr = [40, 80]):
    if epoch in decreasing_lr:
        for group in optimizer.param_groups:
            group['lr'] *= 0.1

def train(cfg, epoch, model, optimizer, train_loader, logger):
    """
    one epoch training
    return the training accuracy of this epoch
    """
    
    model.train()
    
    train_total = 0
    train_correct = 0
    
    for i, (images, labels, _) in enumerate(train_loader):
        
        if i>cfg.num_iter_per_epoch:
            break
        
        images = images.cuda()
        labels = labels.cuda()
        
        logits = model(images)
        # output = F.log_softmax(logits, dim=1)
        acc, _ = accuracy(logits, labels, topk=(1, 5))
        train_total+=1
        train_correct+=acc
        loss = F.cross_entropy(logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        
        if (i+1) % cfg.log_freq == 0 or (i + 1)==len(train_loader):
            logger.debug('Epoch [%d/%d], Iter [%d/%d], Acc %.4f Loss: %.4f'
                          %(epoch + 1, cfg.epochs, i + 1, len(train_loader), acc, loss.item()))
            
        
    train_acc = float(train_correct) / float(train_total)
    return train_acc

def evaluate(test_loader, model, logger=None):
    logger.debug ('Evaluating ...')
    model.eval()    # Change model to 'eval' mode.
    correct = 0
    total = 0
    for images, labels, _ in test_loader:
        images = Variable(images).cuda()
        logits = model(images)
        label_distribution = F.softmax(logits, dim=1)
        _, pred = torch.max(label_distribution.data, 1)
        total += labels.size(0)
        correct += (pred.cpu() == labels).sum()
 
    acc = 100*float(correct)/float(total)
    return acc

# calculate the transformation matrix based on the matrix M in our paper
def get_matrix(cfg, clean_prior, noisy_prior, transition_matrix):
    Lambda = np.diag(clean_prior)
    Lambda_tilde = np.diag(noisy_prior)
    M = np.zeros((len(clean_prior), len(clean_prior)))
    for i in range(len(clean_prior)):
        for j in range(len(clean_prior)):
            m = np.eye(len(clean_prior))
            m[[i,j], :] = m[[j,i], :]
            M += clean_prior[i] * transition_matrix[i,j] * m.T
    inv_M = np.linalg.pinv(M)
    
    matrix = Lambda_tilde @ inv_M @ np.linalg.inv(Lambda)
    
    return matrix

""" the empirical mean and covariance estimation using clean label and featuers of training data """
def empirical_prototypes_precision(cfg, features, train_loader, logger = None):
    clean_labels = torch.from_numpy(train_loader.dataset.targets).long().cuda()
    empirical_prototypes = torch.zeros(cfg.n_classes, features.shape[1], dtype = torch.float32).cuda()
    for c in range(cfg.n_classes):
        empirical_prototypes[c, :] = features[torch.where(clean_labels == c)].mean(dim=0)
    
    sample_mean = empirical_prototypes.clone()
    group_lasso = sklearn.covariance.EmpiricalCovariance(assume_centered = False)    
    empirical_covariance = None
    for i in range(cfg.n_classes):
        class_idx = torch.where(clean_labels == i)[0]
        X = features[class_idx] - sample_mean[i].view(1, -1)
        pdist = nn.PairwiseDistance(p = 2)
        ratio = 1
        sel_idx = pdist(features[class_idx], sample_mean[i].view(1, -1).expand(len(class_idx), -1)).view(-1)
        sel_idx = sel_idx.sort()[1][ :int(len(class_idx) * ratio)]
        # print(sel_idx.shape)
        X = X[sel_idx]
        group_lasso.fit(X.cpu().numpy())
        inv_sample_conv = group_lasso.covariance_
        inv_sample_conv = torch.from_numpy(inv_sample_conv).float().cuda()
        if i == 0:
            empirical_covariance = inv_sample_conv.view(X.size(1), X.size(1), 1)
        else:
            empirical_covariance = torch.cat([empirical_covariance, inv_sample_conv.view(X.size(1), X.size(1), 1)], dim = -1)
    
    empirical_covariance = empirical_covariance.mean(-1)
    
    sample_precision = scipy.linalg.pinvh(empirical_covariance.cpu().numpy())
    sample_precision = torch.from_numpy(sample_precision).float().cuda()
    
    return sample_mean, sample_precision, empirical_covariance

# Estimation of clean mean, covariance, and precision using PCSE
def PCSE_estimation(cfg, features, labels, train_loader, logger):
    """
    features: N * D
    labels: N
    train_loader: to get the transition matrix (or one can estimate this matrix using VolMinNet etc.)
    """
    noisy_prototypes = torch.zeros(cfg.n_classes, features.shape[1], dtype = torch.float32)
    for c in range(cfg.n_classes):
        noisy_prototypes[c, :] = features[torch.where(labels == c)].mean(dim=0)

    noisy_prototypes = noisy_prototypes.T
    
    clean_prior = np.ones(cfg.n_classes) * (1 / cfg.n_classes)
    noisy_prior = np.ones(cfg.n_classes) * (1 / cfg.n_classes)

    # The transformation matrix based on M in our paper
    matrix = get_matrix(cfg, clean_prior = clean_prior, noisy_prior = noisy_prior, transition_matrix=train_loader.dataset.T)
    
    # First-order statistics(a.k.a. prototypes or sample mean)
    clean_prototypes = noisy_prototypes @ matrix
    clean_prototypes = (clean_prototypes.T).float().cuda()
    noisy_prototypes = (noisy_prototypes.T).float().cuda()
    
    sample_mean = clean_prototypes.clone()
    class_wise_covariance = torch.zeros((features.shape[1], features.shape[1], cfg.n_classes), dtype = torch.float32).cuda()
    noisy_estimation_square = torch.zeros((features.shape[1], features.shape[1], cfg.n_classes), dtype = torch.float32).cuda()
    # print(sample_mean[0, :])
    
    # Second-order statistics
    for c in range(cfg.n_classes):
        class_idx = torch.where(labels == c)[0]
        X = features[class_idx]
        noisy_estimation_c = (X.T @ X) / len(class_idx)
        noisy_estimation_square[:, :, c] = noisy_estimation_c
    
    clean_estimation_square = noisy_estimation_square.cpu() @ matrix
    
    # The estimated covariance for each class
    for c in range(cfg.n_classes):
        class_wise_covariance[:, :, c] = clean_estimation_square[:, :, c].cpu() - clean_prototypes[c].view(-1, 1).cpu() @ clean_prototypes[c].view(1, -1).cpu()

    class_wise_covariance = variable_to_numpy(class_wise_covariance)
    
    sample_covariance = class_wise_covariance.mean(-1)
    
    # The estimated precision matrix(i.e., the inverse of covariance matrix)
    sample_precision = scipy.linalg.pinvh(sample_covariance)
    sample_precision = torch.from_numpy(sample_precision).float().cuda()
    
    return sample_mean, sample_precision, sample_covariance


def main(cfg, device):
    init_seeds(seed = cfg.random_state)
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
    
    # model = resnet18(pretrained=cfg.pretrained, in_channels = cfg.input_channel, num_classes=cfg.n_classes).to(device)
    model = Model(cfg=cfg, num_classes=n_classes, MLP_classifier = cfg.MLP_classifier).to(device)
    if cfg.model_name in ['coteaching', 'dividemix', 'jocor']:
        model_2 = Model(cfg=cfg, num_classes=n_classes, MLP_classifier = cfg.MLP_classifier).to(device)

    # log network
    with open(f'{result_dir}/network.txt', 'w') as f:
        f.writelines(model.__repr__())

    #  dataloader ----------------------------------------------------------------------------------------------------------------------------
    train_loader, eval_loader, test_loader = build_data(cfg, mode='100', logger=logger, ret_indices=True, eval_loader_ret=True)
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
  
    # resume -----------------------------------------------------------------------------------------------------------------------------------------
    if cfg.resume is not None:
        assert os.path.isfile(cfg.resume), 'no checkpoint.pth exists!'
        logger.debug(f'---> loading {cfg.resume} <---')
        checkpoint = torch.load(f'{cfg.resume}')
        start_epoch = checkpoint['epoch']
        best_accuracy = checkpoint['best_accuracy']
        best_epoch = checkpoint['best_epoch']
        model.load_state_dict(checkpoint['state_dict_1'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    else:
        start_epoch = 0
        best_accuracy = 0.0
        best_epoch = None
    
    if start_epoch < cfg.epochs:
        step_flagging('train network phase ......')
    
    
    """    training the discriminate model if no pre-trained model is provided    """
    if cfg.model_name is None:
        for epoch in range(start_epoch, cfg.epochs):

            curr_lr = [group['lr'] for group in optimizer.param_groups]
            logger.debug(f'Epoch:[{epoch + 1:>3d}/{cfg.epochs:>3d}]  Lr:[{curr_lr[0]:.5f}]')

            start_time = time.time()

            adjust_learning_rate(optimizer, epoch)

            train_acc = train(cfg, epoch, model, optimizer, train_loader, logger)

            test_acc = evaluate(test_loader, model, logger)

            # save checkpoint
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict_1': model.state_dict(),
                'best_epoch': best_epoch,
                'best_accuracy': best_accuracy,
                'optimizer': optimizer.state_dict(),
            }, filename=f'{result_dir}/checkpoint.pth')

            # logging this epoch
            runtime = time.time() - start_time

            if test_acc > best_accuracy:
                best_accuracy = test_acc
                best_epoch = epoch + 1
                torch.save(model.state_dict(), f'{result_dir}/best_epoch_cnn.pth')

            logger.info(f'epoch: {epoch + 1:>3d} | '
                        f'epoch runtime: {runtime:6.2f} sec | '
                        f'net train acc: {train_acc:>6.3f} | '
                        f'net test acc: {test_acc:>6.3f} | '
                        f'best accuracy: {best_accuracy:6.3f} @ epoch: {best_epoch:03d}'
                        )
    else:
        """" load the pre-trained discriminate model and specify layers for feature extraction (L in our paper) """
        _dir = cfg.model_dir
        cfg.model_dir = f'{_dir}/checkpoint.pth'
        # select the layers (namely, L in our paper)
        if cfg.model_name == 'crossEntropy':
            cfg.layers = ['6', '7']
            model.load_state_dict(torch.load(f'{_dir}/best_epoch_cnn.pth'))
            model_dic = {'model': model}
        elif cfg.model_name in ['coteaching', 'dividemix', 'jocor']:
            cfg.layers = ['7']
            model.load_state_dict(torch.load(f'{_dir}/best_epoch_cnn1.pth'))
            model_2.load_state_dict(torch.load(f'{_dir}/best_epoch_cnn2.pth'))
            model_dic = {'model_1': model, 'model_2': model_2}
        elif cfg.model_name in ['volMinNet']:
            cfg.layers = ['6', '7']
            cfg.model_dir = f'{_dir}/best_epoch_cnn.pth'
            model.load_state_dict(torch.load(cfg.model_dir))
            model_dic = {'model': model}
    
    step_flagging('train generative model phase ......')
    
    for _, net in model_dic.items():
        net.eval()
    # validation data number (for calculating alpha in our paper)
    if cfg.dataset == 'cifar10':
        num_val = 50
    if cfg.dataset == 'cifar100':
        num_val = 5
    
    logger.debug('preparing train_data + validation_data + test_data...')
    # get all training data
    total_train_data = torch.zeros(train_loader.dataset.data.transpose(0, 3, 1, 2).shape).cuda()
    total_train_label = torch.zeros(train_loader.dataset.targets.shape).cuda().long()
    for _, (sample, labels, indices) in enumerate(train_loader):
        total_train_data[indices] = sample.cuda()
        total_train_label[indices] = labels.cuda()
    
    _, _, val_index, test_index = get_raw_data(eval_loader, cfg.n_classes, num_val)
    
    total_test_data = torch.zeros(test_loader.dataset.data.transpose(0, 3, 1, 2).shape).cuda()
    total_test_label = torch.zeros(len(test_loader.dataset.targets)).cuda().long()
    for _, (sample, labels, indices) in enumerate(test_loader):
        total_test_data[indices] = sample.cuda()
        total_test_label[indices] = labels.cuda()

    total_val_data, total_val_label, _, _ = get_validation(total_train_data, total_train_label, val_index, test_index)

    logger.debug('extacting features ......')
    
    """ 
    get features and labels of training, validation, and test data 
    the following data are saved in result_dir:
    test_test_feature.npy: features of test data, used to test the performance of the learned ensemble classifier
    test_val_feature.npy: features of validation data, used to learn the ensemble weight of different layers
    train_data_feature.npy: features of training data, used to estimate the clean prototypes and covariance
    """
    utils.extract_features(cfg, model_dic, total_train_data, total_train_label, result_dir, "train_val")
    utils.extract_features(cfg, model_dic, total_val_data, total_val_label, result_dir, "test_val")
    utils.extract_features(cfg, model_dic, total_test_data, total_test_label, result_dir, "test_test")

    # test data list
    test_data_list, test_label_list = [], []
    # validation data list
    test_val_data_list, test_val_label_list = [], []
    train_data_list, train_label_list = [], []
    
    # for resnet18, len(feature_list) = 2
    if cfg.net == 'resnet34':
        num_output = 3
    else:
        num_output = 2
    layer_list = list(range(num_output))

    """ get features and labels of different layers """
    for layer in layer_list:    
        file_name_data = '%s/test_test_feature_%s.npy' % (result_dir, str(layer))
        file_name_label = '%s/test_test_label.npy' % (result_dir)
        # test feature_data & label from file
        test_data = torch.from_numpy(np.load(file_name_data)).float()
        test_label = torch.from_numpy(np.load(file_name_label)).long()
        test_data_list.append(test_data)

        file_name_data = '%s/test_val_feature_%s.npy' % (result_dir, str(layer))
        file_name_label = '%s/test_val_label.npy' % (result_dir)
        # validation feature_data & label
        test_data_val = torch.from_numpy(np.load(file_name_data)).float()
        test_label_val = torch.from_numpy(np.load(file_name_label)).long()
        test_val_data_list.append(test_data_val)

        file_name_data = '%s/train_val_feature_%s.npy' % (result_dir, str(layer))
        file_name_label = '%s/train_val_label.npy' % (result_dir)

        train_data = torch.from_numpy(np.load(file_name_data)).float()
        train_label = torch.from_numpy(np.load(file_name_label)).long()
        # train feature_data & labels for every layer and 
        train_data_list.append(train_data)
        train_label_list.append(train_label)

    test_label_list.append(test_label)
    test_val_label_list.append(test_label_val)

    sample_mean_list, sample_precision_list = [], []
    
    logger.debug(f'get clean prototypes and covariance ... ')
    error_mean, error_precision, error_covariance = [], [], []
    empirical_sample_mean_list = []
    empirical_sample_precisiion_list = []
    for index in range(len(layer_list)):
        # estimate the clean mean, covariance, and precision matrix using PCSE
        sample_mean, sample_precision, sample_covariance = PCSE_estimation(cfg, train_data_list[index].cuda(), train_label_list[index].cuda(), train_loader, logger)
        # the empirical value of mean, covariance, and precision matrix using clean label and features of training data
        empirical_sample_mean, empirical_sample_precision, empirical_sample_covariance = empirical_prototypes_precision(cfg, train_data_list[index].cuda(), train_loader, logger)
        empirical_sample_mean_list.append(empirical_sample_mean)
        empirical_sample_precisiion_list.append(empirical_sample_precision)
        sample_mean_list.append(sample_mean)
        sample_precision_list.append(sample_precision)
        sample_mean_norm = torch.nn.functional.normalize(sample_mean, p=2, dim=1)
        empirical_sample_mean_norm = torch.nn.functional.normalize(empirical_sample_mean, p=2, dim=1)
        print(sample_mean[0, :])
        error_mean.append(np.abs(variable_to_numpy(sample_mean_norm) - variable_to_numpy(empirical_sample_mean_norm)).sum(1).mean())
        error_precision.append(np.abs(variable_to_numpy(sample_precision) - variable_to_numpy(empirical_sample_precision)).mean())
        error_covariance.append(np.abs(variable_to_numpy(sample_covariance) - variable_to_numpy(empirical_sample_covariance)).mean())
    
    
    logger.debug(f'error of mean = {error_mean}, error.sum() = {np.array(error_mean).sum()}, error.mean() = {np.array(error_mean).mean()}')
    logger.debug(f'error of precision = {error_precision}, error.sum() = {np.array(error_precision).sum()}, error.mean() = {np.array(error_precision).mean()}')
    logger.debug(f'error of covariance = {error_covariance}, error.sum() = {np.array(error_covariance).sum()}, error.mean() = {np.array(error_covariance).mean()}')
    
    '''
    constructing the generative classifier
    note that the generative classifier constructed from each layer can also be characterized by a linear layer, so we just use nn.Linear to implement it
    the calculation of weight and bias of each linear layer can be found in our paper(Eq. (11) in Sec. 3.2)
    '''
    # G_soft_list: the list of generative classifier from different layers and the original softmax classifier
    G_soft_list = []
    target_mean = sample_mean_list
    target_precision = sample_precision_list
    for i in range(len(sample_mean_list)):
        dim_feature = sample_mean_list[i].size(1)
        sample_w = torch.mm(target_mean[i], target_precision[i])
        sample_b = -0.5 * torch.mm(torch.mm(target_mean[i], target_precision[i]), \
                                 target_mean[i].t()).diag() + torch.Tensor(cfg.n_classes).fill_(np.log(1./cfg.n_classes)).cuda()
        G_soft_layer = nn.Linear(int(dim_feature), cfg.n_classes).cuda()
        G_soft_layer.weight.data.copy_(sample_w)
        G_soft_layer.bias.data.copy_(sample_b)
        G_soft_list.append(G_soft_layer)

    # append the original classifier
    for _, net in model_dic.items():
        G_soft_layer = nn.Linear(int(dim_feature), cfg.n_classes).cuda()
        G_soft_layer.weight.data.copy_(net.classifier.weight.data)
        G_soft_layer.bias.data.copy_(net.classifier.bias.data)
        G_soft_list.append(G_soft_layer)
    
    logger.debug('Construct validation set')
    sel_index = -1

    # the validation set is calculated with noisy data, and it is used to learn the ensemble weight of different layers
    selected_list = utils.make_validation(test_val_data_list[sel_index], test_val_label_list[-1], \
                                    target_mean[sel_index], target_precision[sel_index], cfg.n_classes)
    new_val_data_list = []
    selected_list = torch.arange(len(test_val_data_list[sel_index]))
    for i in range(len(sample_mean_list)):
        new_val_data = torch.index_select(test_val_data_list[i], 0, selected_list.cpu())
        new_val_label = torch.index_select(test_val_label_list[-1], 0, selected_list.cpu())
        new_val_data_list.append(new_val_data)

    for _, net in model_dic.items():
        new_val_data_list.append(new_val_data)    
        test_data_list.append(test_data)

    # using validation set to get the ensemble weight of different hidden feature_layer
    soft_weight = utils.train_weights(G_soft_list, new_val_data_list, new_val_label)
    # using softmax(discriminate model) to get probabilities
    soft_acc = utils.test_softmax(cfg, model_dic, total_test_data, total_test_label)
    # using calibrated generative classifier to get probabilities
    PCSE_acc = utils.test_ensemble(G_soft_list, soft_weight, test_data_list, test_label_list[-1])

    logger.debug(f'softmax accuracy: {variable_to_numpy(soft_acc) :.4f}')
    logger.debug(f'PCSE accuracy: {variable_to_numpy(PCSE_acc) :.4f}')
    
    # rename results dir -----------------------------------------------------------------------------------------------------------------------------
    os.rename(result_dir, f'{result_dir}-bestAcc_{PCSE_acc:.4f}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('--gpu', type=str)
    parser.add_argument('--exp', type=str, default=None)
    parser.add_argument('--log_prefix', type=str)
    parser.add_argument('--net', type=str)
    parser.add_argument('--lr', type = float)
    parser.add_argument('--corruption_type', type = str)
    parser.add_argument('--dataset', type = str)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--random_state', type=int)
    parser.add_argument('--total_noise', type=float)
    parser.add_argument('--model_dir', type=str)
    parser.add_argument('--model_name', type=str)

    args = parser.parse_args()

    config = load_from_cfg(args.config)
    override_config_items = [k for k, v in args.__dict__.items() if k != 'config' and v is not None]
    for item in override_config_items:
        config.set_item(item, args.__dict__[item])
    cifar_realworld_list = ['cifar10_worse_label', 'cifar10_aggre_label', 'cifar10_random_label1', \
        'cifar10_random_label2', 'cifar10_random_label3', 'cifar100_noisy_label']
    if config.dataset in ['clothing1M', 'food101', 'animal10N', 'webvision']:
        config.realworld = True
        config.log = f'{config.log_prefix}_{config.dataset}-{config.net}'
    else:
        config.realworld = False
        config.log = f'{config.log_prefix}-{config.corruption_type}_{config.dataset}_totalnoise{config.total_noise}-{config.net}'
        
        # for cifar10 & cifar100-realworld, config.realworld = False so we can use specified ResNet
        if config.dataset in cifar_realworld_list:
            config.log = f'{config.log_prefix}_{config.dataset}-{config.net}'
    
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
