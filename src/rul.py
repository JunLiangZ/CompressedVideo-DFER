# -*- coding: utf-8 -*-

import torch.nn as nn
from torch.autograd import Variable
import pickle
from resnet import *
from torch.autograd import Variable
import copy
from md import models
from resnet18 import *
from utils import *
import copy
from md import models
from T_Former import temporal_transformer
from T_Former2 import temporal_transformer2
from S_Former import spatial_transformer
import os
from torchsummary import summary
import argparse

'''
resnet18 net
'''

# parser = argparse.ArgumentParser()
# parser.add_argument('--pretrained_backbone_path', type=str, default='../model/resnet18_msceleb.pth', help='pretrained_backbone_path')
# args = parser.parse_args()


class Flatten(nn.Module):
    def forward(self, input):
        return input.view(input.size(0), -1)

class res18feature(nn.Module):
    def __init__(self, args, pretrained=True, num_classes=7, drop_rate=0.4):
        super(res18feature, self).__init__()

        resnet50 = ResNet2(Bottleneck, [3, 4, 6, 3])
        # resnet50 = ResNet(Bottleneck, [2, 2, 2, 2])

        with open(args.resnet50_path, 'rb') as f:
            obj = f.read()
        weights = {key: torch.from_numpy(arr) for key, arr in pickle.loads(obj, encoding='latin1').items()}
        resnet50.load_state_dict(weights)
        self.args = args
        self.I_features = nn.Sequential(*list(resnet50.children())[:-2])
        self.I_features2 = nn.Sequential(*list(resnet50.children())[-2:-1])
        self.t_former = temporal_transformer2()

        #'affectnet_baseline/resnet18_msceleb.pth'
        res18 = ResNet(block=BasicBlock, n_blocks=[2, 2, 2, 2], channels=[64, 128, 256, 512], output_dim=1000)
        device = torch.device('cuda:{}'.format(args.gpu))
        # msceleb_model = torch.load(args.pretrained_backbone_path,map_location=device)
        msceleb_model = torch.load(args.pretrained_backbone_path)
        state_dict = msceleb_model['state_dict']
        res18_state_dic = res18.state_dict()


        # for k in state_dict.keys():
        #     k2 = k[7:]
        #     if k2 == 'fc.weight' or k2 == 'fc.bias':
        #         pass
        #     else:
        #         res18_state_dic[k2] = state_dict[k]
        for k in state_dict.keys():
            if k == 'fc.weight' or k == 'fc.bias':
                pass
            else:
                if k in state_dict.keys():
                    res18_state_dic[k] = state_dict[k]



        res18.load_state_dict(res18_state_dic, strict=False)
        # res18_state_dic2 = res18.state_dict()
        self.args = args
        self.drop_rate = drop_rate
        self.num_classes = args.num_class
        # self.I_features3 = nn.Sequential(*list(res18.children())[:-2])
        # self.I_features = nn.Sequential(*list(res18.children())[:-3])
        # self.resnet_last_features = nn.Sequential(*list(res18.children())[-3:-2])
        self.mv_features = nn.Sequential(*list(res18.children())[:-2])
        self.R_features = copy.deepcopy(self.mv_features)

        setattr(self.mv_features, '0',
                nn.Conv2d(2, 64,
                          kernel_size=(7, 7),
                          stride=(2, 2),
                          padding=(3, 3),
                          bias=False))


        self.mv_data_bn = nn.BatchNorm2d(2)

        self.R_data_bn = nn.BatchNorm2d(3)


        # self.I_features4 = nn.Sequential(*list(res18.children())[-2:-1])
        self.mv_features2 = nn.Sequential(*list(res18.children())[-2:-1])
        self.R_features2 = copy.deepcopy(self.mv_features2)

        self.MULT_network = getattr(models, 'MULT' + 'Model')(args.feature_dim, args.num_class)
        # self.lstm = nn.LSTM(input_size=args.feature_dim, hidden_size=args.feature_dim, num_layers=1,
        #                     batch_first=True)
        self.t_former2 = temporal_transformer()
        self.mv_T_former = copy.deepcopy(self.t_former2)
        self.R_T_former = copy.deepcopy(self.t_former2)
        self.cos = nn.CosineSimilarity(dim=1)
        self.maxpool2 = nn.AdaptiveMaxPool1d(1)
        # self.lstm1 = nn.LSTM(input_size=512, hidden_size=512, num_layers=1,
        #                     batch_first=True)
        # self.lstm2 = nn.LSTM(input_size=512, hidden_size=512, num_layers=1,
        #                     batch_first=True)
        # self.lstm3 = nn.LSTM(input_size=512, hidden_size=512, num_layers=1,
        #                     batch_first=True)
        # self.s_former = spatial_transformer()

        # self.fc = nn.Linear(512, 7)
        self.base_fc = nn.Linear(args.feature_dim * args.num_segments*3, args.num_class)
        # self.base_fc = nn.Linear(args.feature_dim*3, args.num_class)

    def forward(self, I_images, mv_images, R_images):
        # x = x.view((-1,) + x.size()[-3:])
        # x =I_images

        I_images = I_images.view((-1,) + I_images.size()[-3:])
        mv_images = mv_images.view((-1,) + mv_images.size()[-3:])
        R_images = R_images.view((-1,) + R_images.size()[-3:])

        #正则化
        mv_images = self.mv_data_bn(mv_images)
        R_images = self.R_data_bn(R_images)

        # resent18提取特征
        I_images = self.I_features(I_images)
        mv_images = self.mv_features(mv_images)
        R_images = self.R_features(R_images)

        # I_images = self.s_former(I_images)
        #
        # I_images = self.resnet_last_features(I_images)

        # 池化
        I_images_feature = self.I_features2(I_images)
        mv_images_feature = self.mv_features2(mv_images)
        R_images_feature = self.R_features2(R_images)

        # 尺度变化
        I_images_feature = I_images_feature.view(I_images_feature.size(0), -1)
        I_images_feature = I_images_feature.view(-1, self.args.num_segments, I_images_feature.size(1))
        #
        mv_images_feature= mv_images_feature.view(mv_images_feature.size(0), -1)
        mv_images_feature = mv_images_feature.view(-1, self.args.num_segments, mv_images_feature.size(1))
        # #
        R_images_feature= R_images_feature.view(R_images_feature.size(0), -1)
        R_images_feature = R_images_feature.view(-1, self.args.num_segments, R_images_feature.size(1))

        # I_images_feature, _ = self.lstm1(I_images_feature)
        # mv_images_feature , _ = self.lstm2(mv_images_feature)
        # R_images_feature , _ = self.lstm3(R_images_feature)

        # I_images_feature = I_images_feature.reshape(I_images_feature.size(0), -1)
        # #
        # base_out = self.base_fc(I_images_feature)
        # I_images_feature, _ = self.lstm(I_images_feature)

        # 帧注意力transformer
        I_images, I_class = self.t_former(I_images_feature)
        mv_images, mv_class = self.mv_T_former(mv_images_feature)
        R_images, R_class = self.R_T_former(R_images_feature)
        # #
        # I_images_feature = I_images_feature.view(-1, self.args.num_segments, I_images_feature.size(1))

        ###消融去掉T_transformer
        # _, I_class = self.t_former(I_images_feature)
        # _, mv_class = self.mv_T_former(mv_images_feature)
        # _, R_class = self.R_T_former(R_images_feature)
        # I_images = I_images_feature
        # mv_images = mv_images_feature
        # R_images = R_images_feature




        ##########weight
        # I_mv_R_feature_list = []
        # I_mv_R_feature_list.append(I_class)
        # I_mv_R_feature_list.append(mv_class)
        # I_mv_R_feature_list.append(R_class)
        # I_mv_R_feature = torch.stack(I_mv_R_feature_list, dim=1)
        # I_mv_R_feature = I_mv_R_feature.permute(0, 2, 1)
        # # global_feature = self.maxpool2(I_mv_R_feature).squeeze(dim=2)
        # global_feature = I_class
        # local_feature = I_mv_R_feature.permute(2, 0, 1)
        # dis_list = []
        # for j in range(3):
        #     dis = self.cos(local_feature[j], global_feature)
        #     dis_list.append(dis)
        # dis_alpha = torch.stack(dis_list, dim=1).unsqueeze(dim=1)
        # dis_alpha = torch.clamp(dis_alpha, min=1e-8)
        # # dis_alpha_2 = dis_alpha.div(dis_alpha.sum(2))
        # b, f, c = I_images.shape
        #
        # I_mv_R_video_feature_list = [ ]
        # I_images = I_images.reshape(I_images.size()[0],-1)
        # mv_images = mv_images.reshape(mv_images.size()[0], -1)
        # R_images = R_images.reshape(R_images.size()[0], -1)
        # I_mv_R_video_feature_list.append(I_images)
        # I_mv_R_video_feature_list.append(mv_images)
        # I_mv_R_video_feature_list.append(R_images)
        # I_mv_R_video_feature = torch.stack(I_mv_R_video_feature_list, dim=1).permute(0, 2, 1)
        # # dis_alpha = dis_alpha.div(dis_alpha.sum(2).unsqueeze(dim=2))
        # I_mv_R_video_feature = I_mv_R_video_feature.mul(dis_alpha)
        #
        # I_images = I_mv_R_video_feature[:, :, 0]
        # mv_images = I_mv_R_video_feature[:, :, 1]
        # R_images = I_mv_R_video_feature[:, :, 2]
        #
        # I_images =  I_images.reshape(b, f, c)
        # mv_images = mv_images.reshape(b, f, c)
        # R_images = R_images.reshape(b, f, c)
        ##########weight

        #
        #

        #I+R
        base_out, hiddens = self.MULT_network(I_images, R_images, mv_images)

        # I+mv
        # base_out, hiddens = self.MULT_network(I_images, mv_images, R_images)
        # R+mv
        # base_out, hiddens = self.MULT_network(R_images , mv_images, I_images )

        ###这是去掉多模态融合的时候
        # I_images_feature = I_images.reshape(I_images.size(0), -1)
        # mv_images_feature = mv_images.reshape(mv_images.size(0), -1)
        # R_images_feature = R_images.reshape(R_images.size(0), -1)

        # I_images_feature = I_images
        # mv_images_feature = mv_images
        # R_images_feature = R_images
        #
        # I_images_feature = I_images_feature.reshape(I_images_feature.size(0), -1)
        # mv_images_feature = mv_images_feature.reshape(mv_images_feature.size(0), -1)
        # R_images_feature = R_images_feature.reshape(R_images_feature.size(0), -1)
        # base_out = torch.cat((I_images_feature, mv_images_feature, R_images_feature), 1)
        # base_out = self.base_fc(base_out)




        ###mean baseline
        # I_images_feature = torch.mean(I_images_feature, dim=1)
        # mv_images_feature = torch.mean(mv_images_feature, dim=1)
        # R_images_feature = torch.mean(R_images_feature, dim=1)
        #
        # I_images_feature = torch.mean(I_images, dim=1)
        # mv_images_feature = torch.mean(mv_images, dim=1)
        # R_images_feature = torch.mean(R_images, dim=1)
        #
        # I_images_feature = torch.mean(I_images_feature, dim=1)
        # mv_images_feature = torch.mean(mv_images_feature, dim=1)
        # R_images_feature = torch.mean(R_images_feature, dim=1)
        # #
        # # #
        # base_out = torch.cat((I_images_feature, mv_images_feature, R_images_feature), 1)
        # base_out = self.base_fc(base_out)




        # base_out, hiddens = self.MULT_network(I_images_feature, R_images_feature, mv_images_feature)

        #
        # base_out = self.base_fc(I_class)
        # base_out = self.base_fc(mv_class)
        # base_out = self.base_fc(R_class)
        #

        #单模态的baseline
        # I_images_feature = I_images_feature.reshape(I_images_feature.size(0), -1)
        # base_out = self.base_fc(I_images_feature)
        # mv_images_feature = mv_images_feature.reshape(mv_images_feature.size(0), -1)
        # base_out = self.base_fc(mv_images_feature)
        # R_images_feature = R_images_feature.reshape(R_images_feature.size(0), -1)
        # base_out = self.base_fc(R_images_feature)


        #
        # I_images_feature = I_images.reshape(I_images.size(0), -1)
        # base_out = self.base_fc(I_images_feature)
        #
        # mv_images_feature = mv_images.reshape(mv_images.size(0), -1)
        # base_out = self.base_fc(mv_images_feature)
        #
        # R_images_feature = R_images.reshape(R_images.size(0), -1)
        # base_out = self.base_fc(R_images_feature)

        #
        # mv_images_feature = mv_images_feature.view(mv_images_feature.size(0), -1)
        # base_out = self.base_fc(mv_images_feature)
        #
        # R_images_feature = R_images_feature.view(R_images_feature.size(0), -1)
        # base_out = self.base_fc(R_images_feature)

        # base_out = self.base_fc(I_class)
        # base_out = self.base_fc(mv_class)
        # base_out = self.base_fc(R_class)



        # x = self.features(x)
        # #### 1, 512, 7, 7
        # feature = self.features2(x)
        # #### 1, 512, 1, 1
        #
        # feature = feature.view(feature.size(0), -1)
        # feature = feature.view(-1, self.args.num_segments, feature.size(1))
        # feature = feature.view(feature.size(0), -1)




        # # 分类loss
        # output = self.fc(feature)2
        #
        # params = list(self.parameters())
        # fc_weights = params[-2].data
        # # 一个batch，权重不变
        # # fc_weights = fc_weights.view(1, 7, 512, 1, 1)
        # fc_weights = fc_weights.view(1, self.args.num_class, 512 * self.args.num_segments, 1, 1)
        # # 经过CAM图的loss的反向传播，fc_weights不更新，即不在求梯度
        # fc_weights = Variable(fc_weights, requires_grad=False)
        #
        # ## 理解：fc_weights 7 * 512 表示所有类对应的所有通道的权重，1 * 512表示一个类对应的所有通道的权重。注意GAP操作
        #
        # # CAM图上可以进行操作
        # # attention
        # # 升维
        #
        #
        # x = x.view(-1, self.args.num_segments, 512, 7, 7)
        # x = x.view(-1, self.args.num_segments * 512, 7, 7)
        #
        # feat = x.unsqueeze(1)  # N * 1 * C * H * W
        # # print(feat.size())
        # hm = feat * fc_weights
        # hm = hm.sum(2)  # N * self.num_labels * H * W
        # # print(hm.size())
        # # hm class, 7, 7

        return base_out, base_out




# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = res18feature(args).to(device)
# summary(model,input_size=(3,224,224))


# # 权重查看
# for name, parameters in model.named_parameters():
#     print(name, '_____', parameters.size())
# data = torch.randn((2,3,224,224),device='cuda')
#
# model(data)
# # inputsize查看
# summary(model, input_size=(3, 224, 224))
