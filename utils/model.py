import torch.nn as nn
from utils.models import resnet
from utils.models.head import NoneLinearProjectionHead, MLPHead
import torchvision.models.resnet as resnetModels
import torchvision.models.vgg as vggModels
from utils.utils import init_weights
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import count_parameters_in_MB


class Encoder(nn.Module):
    """ the encoder network
    Args:
        cfg: configuration
        num_classes: number of classes
    Return:
        feature: feature before classifier
    """
    def __init__(self, cfg, num_classes=200):
        super().__init__()
        arch = cfg.net
        self.arch = arch
        pretrained = cfg.pretrained
        if arch.lower().startswith('resnet'):
            if pretrained:
                assert cfg.input_channel == 3
            if (not cfg.realworld and arch in resnet.__all__) or (cfg.realworld and cfg.dataset == 'animal10N'):
                Resnet = resnet.__dict__[arch](pretrained=pretrained, in_channels=cfg.input_channel)
            elif cfg.realworld and cfg.dataset != 'animal10N' and arch in resnetModels.__all__:
                print(f'pretrained ... {cfg.pretrained}')
                Resnet = resnetModels.__dict__[arch](pretrained=pretrained)
            self.encoder = nn.Sequential(*list(Resnet.children())[:-1])
            self.feature_dim = Resnet.fc.in_features
        else:
            raise AssertionError(f'{arch} is not supported!')

    def forward(self, x):
        h = self.encoder(x)
        return h.view(h.shape[0], -1)

    def feature_list(self, x, _list = ['7']):
        if 'original' in _list:
            return x
        feature_list = []
        for name, module in self.encoder._modules.items():
            if self.arch == 'resnet34' and name == '6':
                for subname, submodule in module._modules.items():
                    if subname in ['0', '1', '2']:
                        x = submodule(x)
                        feature_list.append(x)
            else:
                if self.arch == 'vgg19_bn' and name in ['classifier']:
                    pass
                else:
                    x = module(x)
            if not self.arch == 'resnet34':
                if name in _list:
                    feature_list.append(x)
        
        return feature_list


class Model(nn.Module):
    """ the model with projection head and MLP classifier 
    Args:
        cfg: configuration
        num_classes: number of classes
        mlp_hidden: number of hidden layers in MLP classifier
        has_projection: whether to use projection head
        projection_size: output dimension of projection head
        MLP_classifier: whether to use MLP classifier
        contrastive_head: whether to use contrastive head
        non_linear_projection_head: whether to use non-linear projection head for contrastive learning
        recon: whether to use reconstruction head
        classifier_feat_dim: the feature dimension for classifier (None means using the original feature dimension)
    Return:
        logits: output logits
        feature: feature before classifier
        proj: output of projection head
        low_dim_feature: output of contrastive head
        error: reconstruction error
    """
    def __init__(self, cfg, num_classes=200, mlp_hidden=2, has_projection=False, \
        projection_size=128, MLP_classifier=True, contrastive_head=False, non_linear_projection_head = False, recon = False, classifier_feat_dim = None):
        super().__init__()
        self.encoder = Encoder(cfg, num_classes)
        self.has_projection=has_projection
        self.contrastive_head = contrastive_head

        if MLP_classifier:
            self.classifier = MLPHead(self.encoder.feature_dim, mlp_hidden, num_classes, projection_dim = classifier_feat_dim)
        else:
            self.classifier = nn.Linear(self.encoder.feature_dim, num_classes)
        
        if self.has_projection:
            self.projection = nn.Sequential(
                    nn.Linear(self.encoder.feature_dim, 512, bias=False), 
                    nn.ReLU(inplace=True), 
                    nn.Linear(512, projection_size, bias=True)
                )
        if self.contrastive_head:
            if not non_linear_projection_head:
                self.contrast_head = nn.Linear(self.encoder.feature_dim, cfg.low_dim)
            else:
                self.contrast_head = NoneLinearProjectionHead(dim_in = self.encoder.feature_dim, dim_out = \
                    cfg.low_dim, dim_hidden = self.encoder.feature_dim)
        if recon:
            self.recon = nn.Linear(cfg.low_dim, self.encoder.feature_dim)
    
    def feature_list_PCSE(self, x, _list = ['7']):
        return self.encoder.feature_list(x, _list)
        
    def forward(self, x, ret_feature = False, ret_low_dim_feature=False, ret_high_dim_feature = False, recon_out = False, ret_classifier_feat = False):
        feature = self.encoder(x)
        if type(self.classifier) == MLPHead:
            # used for specified feature dimensionality
            logits = self.classifier(feature, projection_ret = ret_classifier_feat)
        else:
            logits = self.classifier(feature)
        if not ret_low_dim_feature:
            if self.has_projection:
                proj = self.projection(feature)
            if not ret_feature:
                if not self.has_projection:
                    return logits
                else:
                    return logits, proj
            else:
                if not self.has_projection:
                    return feature, logits
                else:
                    return feature, logits, proj
        else:
            if not ret_high_dim_feature:
                low_dim_feature = self.contrast_head(feature)
                if not recon_out:
                    low_dim_feature = F.normalize(low_dim_feature, dim = 1, p = 2)
                    return low_dim_feature, logits
                else:
                    recon = F.relu(self.recon(low_dim_feature))
                    error = torch.mean((recon - feature)**2,dim=1) 
                    low_dim_feature = F.normalize(low_dim_feature, dim = 1, p = 2)
                    
                    return low_dim_feature, error, logits
            else:
                low_dim_feature = F.normalize(self.contrast_head(feature), dim = 1, p = 2)
                return low_dim_feature, feature, logits
            