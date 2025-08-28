from data.transformer.randaugment import RandAugmentMC
import data.transformer.augmix as augmix
from torchvision import transforms
import numpy as np
import torchvision

# transform for (weak_plus, strong, weak) augmentation
class TransformWSW(object):
    def __init__(self, mean, std, size_image=32, strong_type = 'augmix'):
        self.type = strong_type
        self.size_image = size_image
        self.mean, self.std = None, None
        self.weak = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size=size_image,
                                  padding=int(size_image*0.125),
                                  padding_mode='reflect')])
        self.weak2 = transforms.Compose([
            transforms.RandomHorizontalFlip(),])
        self.rand_augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size=size_image,
                                  padding=int(size_image*0.125),
                                  padding_mode='reflect'),
            RandAugmentMC(n=2, m=10)])
        self.normalize = None

    def control(self, mode):
        assert (mode in ['100','010','001','110','011','101','111']),f'error mode - {mode} !!!'
        self.mode = mode
    
    def reset_statistics(self, mean, std):
        self.mean = mean 
        self.std = std
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)])
        print('reset statistics')
        print('mean  : ', mean)
        print('std  :', std)
    
    def __call__(self, x):
        mode = int(self.mode, base = 2)
        augmentations = []
        if mode & 0x04 != 0:
            weak_plus = self.normalize(self.weak(x))
            augmentations.append(weak_plus)
        if mode & 0x02 != 0:
            if self.type == 'randaugment':
                strong = self.normalize(self.rand_augment(x))
            elif self.type == 'augmix':
                augmix.IMAGE_SIZE = self.size_image
                strong = augmix.augmix(x, self.normalize)
            else:
                raise AssertionError(f'unknown strong augmentation type {self.type}')
            augmentations.append(strong)
        if mode & 0x01 != 0:
            weak = self.normalize(self.weak2(x))
            augmentations.append(weak)
        if len(augmentations) == 1:
            return augmentations[0]
        else:
            return augmentations

class TransformWSW_realworld(object):
    def __init__(self, cfg, strong_type = 'augmix'):
        self.type = strong_type
        self.cfg = cfg
        if cfg.dataset == 'clothing1M':
            self.size_image = cfg.size_image
            self.mean_clothing1m = (0.6959, 0.6537, 0.6371)
            self.std_clothing1m = (0.3113, 0.3192, 0.3214)
            self.normalize = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean_clothing1m, std=self.std_clothing1m)
            ])
            self.weak = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
            ])
            self.crop = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224)
            ])
            self.weak2 = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(),
            ])
            self.rand_augment = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                RandAugmentMC(n=2, m=10)])
        elif cfg.dataset == 'food101':
            self.size_image = cfg.size_image
            self.mean_food101 = (0.485, 0.456, 0.406)
            self.std_food101 = (0.229, 0.224, 0.225)
            self.normalize = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean_food101, std=self.std_food101)
            ])
            self.weak = transforms.Compose([
                transforms.Resize(512),
                transforms.RandomCrop(448),
                transforms.RandomHorizontalFlip(),
            ])
            self.weak2 = transforms.Compose([
                transforms.Resize(512),
                transforms.CenterCrop(448),
                transforms.RandomHorizontalFlip(),
            ])
            self.rand_augment = transforms.Compose([
                transforms.Resize(512),
                transforms.RandomCrop(448),
                transforms.RandomHorizontalFlip(),
                RandAugmentMC(n=2, m=10)])
        elif cfg.dataset == 'animal10N':
            self.size_image = cfg.size_image
            animal10n_mean = (0.4914, 0.4822, 0.4465)
            animal10n_std = (0.2470, 0.2435, 0.2616)
            self.normalize = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean = animal10n_mean, std = animal10n_std)
            ])
            self.weak = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size=self.size_image,
                                  padding=int(self.size_image * 0.125),
                                  padding_mode='reflect')])
            self.weak2 = transforms.Compose([
                transforms.RandomHorizontalFlip(),])
            self.rand_augment = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(size=self.size_image,
                                      padding=int(self.size_image * 0.125),
                                      padding_mode='reflect'),
                RandAugmentMC(n=2, m=10)])

    def control(self, mode):
        assert (mode in ['100','010','001','110','011','101','111']),f'error mode - {mode} !!!'
        self.mode = mode
    
    def __call__(self, x):
        mode = int(self.mode, base = 2)
        augmentations = []
        if mode & 0x04 != 0:
            weak_plus = self.normalize(self.weak(x))
            augmentations.append(weak_plus)
        if mode & 0x02 != 0:
            if self.type == 'randaugment':
                strong = self.normalize(self.rand_augment(x))
            elif self.type == 'augmix':
                augmix.IMAGE_SIZE = self.size_image
                if self.cfg.dataset == 'clothing1M':
                    strong = augmix.augmix(self.crop(x), self.normalize)
                else:    
                    strong = augmix.augmix(x, self.normalize)
            else:
                raise AssertionError(f'unknown strong augmentation type {self.type}')
            augmentations.append(strong)
        if mode & 0x01 != 0:
            weak = self.normalize(self.weak2(x))
            augmentations.append(weak)
        if len(augmentations) == 1:
            return augmentations[0]
        else:
            return augmentations

def transform_josrc(rescale_size=512, crop_size=448, s=1, mean=None, std=None):
    cifar_train_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(size=32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std) ])
    cifar_test_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std)
    ])

    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(size=rescale_size),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomCrop(size=crop_size),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std)
    ])
    test_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(size=rescale_size),
        torchvision.transforms.CenterCrop(size=crop_size),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std)
    ])
    return {'train': train_transform, 'test': test_transform,
            'cifar_train': cifar_train_transform, 'cifar_test': cifar_test_transform}
    
class Transform_colearning(object):
    def __init__(self,train: bool):
        self.train = train
        self.mean, self.std = None, None
        
    def update(self, mean, std):
        self.mean = mean
        self.std = std
        self.strong = transforms.Compose([
                transforms.RandomResizedCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),                
                transforms.Normalize(self.mean, self.std),
            ])
        self.weak = transforms.Compose([
                    transforms.RandomResizedCrop(32),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),                
                    transforms.Normalize(self.mean, self.std),
                ]) 
        self.test = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(self.mean, self.std),
                ]) 
    def __call__(self, x):
        if self.train:
            return self.weak(x), self.strong(x), self.strong(x)
        else:
            self.test(x)