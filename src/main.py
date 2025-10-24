# -*- coding: utf-8 -*-

import os
import cv2
import csv
import math
import random
import numpy as np
import pandas as pd
import argparse
import pickle

import torch
import torch.nn as nn
from torchvision import transforms

import torchvision.models as models
import torch.utils.data as data
import torch.nn.functional as F
from rul import res18feature
from dataset import RafDataset
from model import Model
from utils import *
from resnet import *
from loss import ACLoss
from tensorboardX import SummaryWriter
from dataloader.transforms import GroupMultiScaleCrop2
from dataloader.transforms import GroupRandomHorizontalFlip2
# from sklearn.metrics import confusion_matrix
from t import confusion_matrix_1, print_confusion_matrix
parser = argparse.ArgumentParser()
parser.add_argument('--raf_path', type=str, default="/data/zjl/192-torch/Erasing-Attention-Consistency-main/raf-basic/", help='raf_dataset_path')
parser.add_argument('--resnet50_path', type=str, default="/data/zjl/192-torch/Erasing-Attention-Consistency-main/model/resnet50_ft_weight.pkl", help='pretrained_backbone_path')
parser.add_argument('--label_path', type=str, default="list_patition_label.txt", help='label_path')
parser.add_argument('--train_txt_path', type=str, default="./train.txt", help='label_path')
parser.add_argument('--test_txt_path', type=str, default="./test.txt", help='label_path')
parser.add_argument('--workers', type=int, default=4, help='number of workers')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size')
parser.add_argument('--w', type=int, default=7, help='width of the attention map')
parser.add_argument('--h', type=int, default=7, help='height of the attention map')
parser.add_argument('--gpu', type=int, default=1, help='the number of the device')
parser.add_argument('--lam', type=float, default=00, help='kl_lambda')
parser.add_argument('--epochs', type=int, default=120, help='number of epochs')
parser.add_argument('--feature_dim', type=int, default=512, help='dim of output')
parser.add_argument('--num_segments', type=int, default=None, help='number of TSN segments')
parser.add_argument('--num_class', type=int, default=7, help='number of TSN segments')
parser.add_argument('--save_dir_name', type=str, default=None, help='number of TSN segments')
parser.add_argument('--data_num', type=int, default=None, help='number of TSN segments')
parser.add_argument('--lr', type=int, default=None, help='number of TSN segments')
parser.add_argument('--pretrained_backbone_path', type=str, default="/home/zjl/72-torch/Erasing-Attention-Consistency-main/model/resnet18_msceleb.pth", help='pre-weight of resnet18')
args = parser.parse_args()


def get_UAR(trues_te, pres_te):
    cm = confusion_matrix(trues_te, pres_te)
    # print("cm.size=",cm.size())
    acc_per_cls = [ cm[i,i]/sum(cm[i]) for i in range(len(cm))]
    UAR = sum(acc_per_cls)/len(acc_per_cls)
    return UAR,cm

def train(args, model, train_loader, optimizer, scheduler, device):
    running_loss = 0.0
    iter_cnt = 0
    correct_sum = 0
    model.cuda()
    # model.to(device)
    model.train()

    total_loss = []
    for batch_i, (I_images, mv_images, R_images, labels, indexes) in enumerate(train_loader):

        # I_images = I_images.to(device)
        # mv_images = mv_images.to(device)
        # R_images = R_images.to(device)
        I_images = I_images.cuda()
        mv_images = mv_images.cuda()
        R_images = R_images.cuda()


        # imgs1 = imgs1.to(device)
        # imgs2 = imgs2.to(device)
        # labels = labels.to(device)
        labels = labels.cuda()

        criterion = nn.CrossEntropyLoss(reduction='none')

        output = model(I_images, mv_images, R_images)

        # output, hm1 = model(I_images, mv_images, R_images)
        # output_flip, hm2 = model(imgs2)
        #
        # grid_l = generate_flip_grid(args.w, args.h, device)

        # pre_output = output.view((-1, args.num_segments) + output.size()[1:])
        # pre_output = torch.mean(pre_output, dim=1)
        pre_output = output

        # loss1 = nn.CrossEntropyLoss()(pre_output, labels)
        # flip_loss_l = ACLoss(hm1, hm2, grid_l, output)


        # loss = loss1 + args.lam * flip_loss_l

        loss = nn.CrossEntropyLoss()(pre_output, labels)


        optimizer.zero_grad()
        # loss.backward()
        optimizer.step()


        iter_cnt += 1
        _, predicts = torch.max(pre_output, 1)
        correct_num = torch.eq(predicts, labels).sum()
        correct_sum += correct_num
        running_loss += loss

    scheduler.step()
    running_loss = running_loss / iter_cnt
    acc = correct_sum.float() / float(train_loader.dataset.__len__())
    return acc, running_loss


    
def test(args,model, test_loader, device):
    with torch.no_grad():
        model.eval()

        running_loss = 0.0
        iter_cnt = 0
        correct_sum = 0
        data_num = 0

        pres_te, trues_te = [], []

        # for batch_i, (imgs1, labels, indexes, imgs2) in enumerate(test_loader):
        for batch_i, (I_images, mv_images, R_images, labels, indexes) in enumerate(test_loader):

            I_images = I_images.cuda()
            mv_images = mv_images.cuda()
            R_images = R_images.cuda()

            # imgs1 = imgs1.to(device)
            # imgs2 = imgs2.to(device)
            # labels = labels.to(device)
            labels = labels.cuda()

            #
            # I_images = I_images.to(device)
            # mv_images = mv_images.to(device)
            # R_images = R_images.to(device)
            #
            # # imgs1 = imgs1.to(device)
            # labels = labels.to(device)

            outputs = model(I_images, mv_images, R_images)
            # outputs, _ = model(imgs1)
            #
            # outputs = outputs.view((-1, args.num_segments) + outputs.size()[1:])
            # outputs = torch.mean(outputs, dim=1)


            loss = nn.CrossEntropyLoss()(outputs, labels)

            iter_cnt += 1
            _, predicts = torch.max(outputs, 1)
            pres_te += predicts.cpu().numpy().tolist()
            trues_te += labels.cpu().numpy().tolist()


            correct_num = torch.eq(predicts, labels).sum()
            correct_sum += correct_num

            running_loss += loss
            data_num += outputs.size(0)
        # UAR_te, cm = get_UAR(trues_te, pres_te)
        UAR_te, cm = 0,1
        running_loss = running_loss / iter_cnt
        test_acc = correct_sum.float() / float(data_num)
    return test_acc, running_loss, UAR_te, cm
        
def save_checkpoint(state, save_path, filename):
    # filename = '_'.join((args.model_prefix, args.representation.lower(), filename))

    filename = os.path.join(save_path, filename)
    torch.save(state, filename)
        
def main():    
    setup_seed(0)
    
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(scale=(0.02, 0.25)) ])
    
    eval_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])
    image_size = 224
    mv_train_transforms = transforms.Compose([GroupMultiScaleCrop2(image_size, scales=None),
                                                    GroupRandomHorizontalFlip2(is_mv=True)])

    mv_test_transforms = transforms.Compose([GroupMultiScaleCrop2(image_size, scales=None)])
    
    

    train_dataset = RafDataset(args, phase='train', transform=train_transforms, mv_transform=mv_train_transforms)
    test_dataset = RafDataset(args, phase='test', transform=eval_transforms, mv_transform=mv_test_transforms)
    


    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch_size,
                                               shuffle=True,
                                               num_workers=args.workers,
                                               pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size,
                                              shuffle=False,
                                              num_workers=args.workers,
                                              pin_memory=True)
    
    
    
    
    # model = Model(args)
    model = res18feature(args)
    
    device = torch.device('cuda:{}'.format(args.gpu))
    # model.to(device)
    model.cuda()

    # trained_dict = model.state_dict()
    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num}-batch-32-numseg-8-lr-3e-05-I-baseline/best.pth.tar",map_location='cuda:0')
    # print('I_best_acc {} '.format(I_pre_dict['best_prec1']))
    # I_pre = I_pre_dict['state_dict']
    # for k, v in I_pre.items():
    #     if k in trained_dict.keys():
    #         trained_dict[k] = I_pre[k]
    # model.load_state_dict(I_pre)
    # for name, parameter in model.named_parameters():
    #     # if ('_former' in name) or ('_features' in name):
    #         parameter.requires_grad = False


    # trained_dict = model.state_dict()
    # trained_dict = model.state_dict()
    # DFEW_train = torch.load("/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/DFEW-Mult-5-5-batch-32-numseg-8-lr-1e-05-Mult-68.02/best.pth.tar",map_location='cuda:0')
    # DFEW_train_dict = DFEW_train['state_dict']
    #
    # for k,v in DFEW_train_dict.items():
    #     # k_I = k.resplace('I','R')
    #     k_I = 'R_' + k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = DFEW_train_dict[k]
    #
    #     if 'fc' in k :
    #         k_base = 'base_' + k
    #         if k_base in trained_dict.keys():
    #             print("k_baes ==",k_base)
    #             trained_dict[k_base] = DFEW_train_dict[k]
    #
    #     if 'R_data' in k:
    #         print("k_data ==", k)
    #         trained_dict[k] = DFEW_train_dict[k]

    # for k,v in DFEW_train_dict.items():
    #     k_I = 'mv_'+ k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = DFEW_train_dict[k]
    #
    #     if 'fc' in k :
    #         k_base = 'base_' + k
    #         if k_base in trained_dict.keys():
    #             print("k_baes ==",k_base)
    #             trained_dict[k_base] = DFEW_train_dict[k]
    #
    #     if 'mv_data' in k:
    #         print("k_data ==", k)
    #         trained_dict[k] = DFEW_train_dict[k]

    # model.load_state_dict(trained_dict)

    # for k,v in DFEW_train_dict.items():
    #     k_I = 'I_'+ k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = DFEW_train_dict[k]
    #
    #     if 'fc' in k :
    #         k_base = 'base_' + k
    #         if k_base in trained_dict.keys():
    #             print("k_baes ==",k_base)
    #             trained_dict[k_base] = DFEW_train_dict[k]


        # if '_former' in k:
        #     pass
        # else:
        #     if k in trained_dict.keys():
        #         trained_dict[k] = DFEW_train_dict[k]


    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint/10-{args.data_num}-I/best.pth.tar", map_location=device)
    # mv_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint/10-{args.data_num}-mv/best.pth.tar",map_location=device)
    # R_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint/10-{args.data_num}-R/best.pth.tar",map_location=device)
    # trained_dict = model.state_dict()
    # DFEW_train_dict = torch.load(
    #     "/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/DFEW-Mult-5-5-batch-32-numseg-8-lr-1e-05-Mult-68.02/best.pth.tar",
    #     map_location='cuda:0')['state_dict']
    # for k,v in DFEW_train_dict.items():
    #     if 'former' in k:
    #         pass
    #     else:
    #         print("DFEW===",k)
    #         trained_dict[k]=DFEW_train_dict[k]
    #
    # # model.load_state_dict(DFEW_train_dict)
    # model.load_state_dict(trained_dict)

    ####使用了当个模态训练得到的
    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/DFEW-5-5-batch-32-numseg-8-lr-1e-05/best.pth.tar", map_location='cuda:0')
    # mv_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-sig-modal/DFEW-5-5-batch-32-numseg-8-lr-1e-05-mv-only-41.99/best.pth.tar",map_location='cuda:0')
    # R_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-sig-modal/DFEW-5-5-batch-32-numseg-8-lr-1e-05-R-only-56.64/best.pth.tar",map_location='cuda:0')

    # I_pre_dict = torch.load("/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/AFEW-Mult-5-5-batch-32-numseg-8-lr-1e-05-I-55.35/best.pth.tar",map_location=device)
    # mv_pre_dict= torch.load("/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/AFEW-Mult-5-5-batch-32-numseg-8-lr-1e-05-mv-28.72/best.pth.tar", map_location=device)
    # R_pre_dict = torch.load("/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/AFEW-Mult-5-5-batch-32-numseg-8-lr-1e-05-R-41.25/best.pth.tar", map_location=device)
    #

    # ###AFEW
    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW/DFEW-5-5-batch-32-numseg-8-lr-1e-05/best.pth.tar", map_location='cuda:0')
    # print('I_best_acc {}'.format(I_pre_dict['best_prec1']))
    # I_pre = I_pre_dict['state_dict']
    # for k,v in I_pre.items():
    #     kI = 'I_'+k
    #     k_fc = 'base_'+k
    #     if 'features' in k:
    #         if kI in trained_dict.keys():
    #             print("k==",k)
    #             trained_dict[kI] = I_pre[k]
    #     if 'fc' in k :
    #         if k_fc in trained_dict.keys():
    #             print("k==", k)
    #             trained_dict[k_fc] = I_pre[k]
    #
    # model.load_state_dict(trained_dict)




    # for k,v in I_pre.items():
    #     if '_former' in k :
    #         pass
    #     else:
    #         if k in trained_dict.keys():
    #             print("k==",k)
    #             trained_dict[k] = I_pre[k]

    # model.load_state_dict(trained_dict)

    # for name, parameter in model.named_parameters():
    #     # if ('_former' in name) or ('_features' in name):
    #     if ('I_features' in name):
    #         print("name==", name)
    #         parameter.requires_grad = False
        # if (k_I_former in k) and (k_mv not in k) and (k_R not in k):
        #     print("kI==",k)
        #     trained_dict[k] = I_pre[k]



    ####全局的
    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num}-batch-32-numseg-8-lr-3e-05-I-baseline/best.pth.tar", map_location='cuda:0')
    # mv_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num }-batch-32-numseg-8-lr-3e-05-mv-baseline/best.pth.tar",map_location='cuda:0')
    # R_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num }-batch-32-numseg-8-lr-3e-05-R-baseline/best.pth.tar",map_location='cuda:0')

    # DFEW_train_dict = torch.load(
    #     "/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/5-5/DFEW-Mult-5-5-batch-32-numseg-8-lr-3e-05-Mult-froze-baseline-I-weight/best.pth.tar",
    #     map_location='cuda:0')['state_dict']
    # model.load_state_dict(DFEW_train_dict)
    #

    # I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/AFEW-Mult-5-0-batch-32-numseg-8-lr-3e-05-I-baseline-2/best.pth.tar", map_location='cuda:0')
    # mv_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/AFEW-Mult-5-0-batch-32-numseg-8-lr-3e-05-mv-baseline/best.pth.tar",map_location='cuda:0')
    # R_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/AFEW-Mult-5-0-batch-32-numseg-8-lr-3e-05-R-baseline/best.pth.tar",map_location='cuda:0')

    ###加载预训练浩的DFEW模型
    trained_dict = model.state_dict()
    I_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num}-batch-32-numseg-8-lr-3e-05-I-baseline/best.pth.tar", map_location='cuda:0')
    mv_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num}-batch-32-numseg-8-lr-3e-05-mv-baseline/best.pth.tar",map_location='cuda:0')
    R_pre_dict = torch.load(f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/checkpoint-DFEW-2/DFEW-Mult-5-{args.data_num}-batch-32-numseg-8-lr-3e-05-R-baseline/best.pth.tar",map_location='cuda:0')
    # #
    print('I_best_acc {} mv_bes_acc:{} R_best_acc:{}'.format(I_pre_dict['best_prec1'], mv_pre_dict['best_prec1'],
                                                             R_pre_dict['best_prec1']))
    I_pre = I_pre_dict['state_dict']
    mv_pre = mv_pre_dict['state_dict']
    R_pre = R_pre_dict['state_dict']
    # #
    # #
    # ###仅仅只是加载backbone的模型，其他的不加载
    for k,v in I_pre.items():
        k_I = 'I_features'
        k_mv = 'mv'
        k_R = 'R'
        k_I_former = 't_former'
        if (k_I in k) and (k_mv not in k) and (k_R not in k):
            print("kI==",k)
            trained_dict[k] = I_pre[k]
        # if (k_I_former in k) and (k_mv not in k) and (k_R not in k):
        #     print("kI==",k)
        #     trained_dict[k] = I_pre[k]
    #
    for k,v in mv_pre.items():
        k_I = 's_former.'
        # k_mv = 'mv'
        k_mv = 'mv_features'
        k_R = 'R'
        if (k_mv in k):
            print("kmv==", k)
            trained_dict[k] = mv_pre[k]
        if 'mv_data' in k:
            print("k_data ==", k)
            trained_dict[k] = mv_pre[k]
    #
    for k, v in R_pre.items():
        k_I = 's_former.'
        k_mv = 'mv'
        # k_R = 'R'
        k_R = 'R_features'
        if (k_R in k) :
            print("kR==", k)
            trained_dict[k] = R_pre[k]
        if 'R_data' in k:
            print("k_data ==", k)
            trained_dict[k] = R_pre[k]
    #
    model.load_state_dict(trained_dict)
    ###仅仅固定住backbone的模型
    for name, parameter in model.named_parameters():
        # if ('_former' in name) or ('_features' in name):
        if ('_features' in name):
            parameter.requires_grad = False
            print("name==",name)

            # parameter.requires_grad = False


    ###仅仅只是加载backbone的模型，其他的不加载


    # I_pre = torch.load("/data/zjl/192-torch/Mult-Formeer/Former-DFER-main/checkpoint/AFEW-I-mv-R/[03-28]-[23_47]-setAFEW-I-model_best.pth",map_location=device)['state_dict']
    # mv_pre = torch.load("/data/zjl/192-torch/Mult-Formeer/Former-DFER-main/checkpoint/AFEW-I-mv-R/[03-28]-[23_49]-setAFEW-mv-model_best.pth", map_location=device)['state_dict']
    # R_pre = torch.load("/data/zjl/192-torch/Mult-Formeer/Former-DFER-main/checkpoint/AFEW-I-mv-R/[03-28]-[23_50]-setAFEW-R-model_best.pth", map_location=device)['state_dict']




    # for k,v in I_pre .items():
    #     k_I = 'I_'+ k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = I_pre [k]

        # if 'fc' in k :
        #     k_base = 'base_' + k
        #     if k_base in trained_dict.keys():
        #         print("k_baes ==",k_base)
        #         trained_dict[k_base] = I_pre [k]
        #
        # if '_former' in k:
        #     pass
        # else:
        #     if k in trained_dict.keys():
        #         trained_dict[k] = I_pre [k]


    # for k,v in R_pre.items():
    #     # k_I = k.resplace('I','R')
    #     k_I = 'R_' + k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = R_pre[k]

        # if 'fc' in k :
        #     k_base = 'base_' + k
        #     if k_base in trained_dict.keys():
        #         print("k_baes ==",k_base)
        #         trained_dict[k_base] = R_pre[k]

        # if 'R_data' in k:
        #     print("k_data ==", k)
        #     trained_dict[k] = R_pre[k]
    #
    # for k,v in mv_pre.items():
    #     k_I = 'mv_'+ k
    #     if k_I in trained_dict.keys():
    #         print("KI==",k_I)
    #         trained_dict[k_I] = mv_pre[k]

        # if 'fc' in k :
        #     k_base = 'base_' + k
        #     if k_base in trained_dict.keys():
        #         print("k_baes ==",k_base)
        #         trained_dict[k_base] = mv_pre[k]
        #
        # if 'mv_data' in k:
        #     print("k_data ==", k)
        #     trained_dict[k] = mv_pre[k]
















    # ####这是Mult
    # #
    # for k, v in I_pre.items():
    #     k_I = 'I_features'
    #     k_mv = 'mv'
    #     k_R = 'R'
    #     k_I_former = 't_former'
    #     if (k_I in k) and (k_mv not in k) and (k_R not in k):
    #         print("kI==",k)
    #         trained_dict[k] = I_pre[k]
    #     # if (k_I_former in k) and (k_mv not in k) and (k_R not in k):
    #     #     # print("kI==",k)
    #     #     trained_dict[k] = I_pre[k]
    #
    # for k, v in mv_pre.items():
    #     k_I = 's_former.'
    #     k_mv = 'mv'
    #     k_R = 'R'
    #     if (k_mv in k):
    #         print("kmv==", k)
    #         trained_dict[k] = mv_pre[k]
    #     if 'mv_data' in k:
    #         print("k_data ==", k)
    #         trained_dict[k] = mv_pre[k]
    #
    # for k, v in R_pre.items():
    #     k_I = 's_former.'
    #     k_mv = 'mv'
    #     k_R = 'R'
    #     if (k_R in k):
    #         print("kR==", k)
    #         trained_dict[k] = R_pre[k]
    #
    # #     if
    #
    # # k3 = 's_former.' + k[7:]
    # # if k3 in trained_dict.keys():
    # #     trained_dict[k3] = I_pre[k]
    #
    # model.load_state_dict(trained_dict)

    # for name, parameter in model.named_parameters():
    #     # if ('_former' in name) or ('_features' in name):
    #     if ('_features' in name):
    #         # print("name==",name)
    #         parameter.requires_grad = False

    # pre_trained_dict = torch.load(args.pretrained_backbone_path,map_location=device)['state_dict']
    #
    # trained_dict = model.state_dict()
    # for k,v in pre_trained_dict.items():
    #     if k == 'fc.weight' or k == 'fc.bias':
    #         pass
    #     else:
    #         trained_dict[k] = pre_trained_dict[k]
    #
    #




    print('Total params is : %.2f M' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
  ##lr = 0.0001
    optimizer = torch.optim.Adam(model.parameters() , lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

    # log_txt_name = os.path.basename(args.test_txt_path)
    # log_path = os.path.join("/data/zjl/192-torch/Erasing-Attention-Consistency-main/logs/",log_txt_name)
    fold_id = args.test_txt_path.split('.')[0].split('-')[-1]
    exp_name = f'EAC-DFEW-10-{fold_id}-resnet50--b-4-lr-0.0001-I8-120epoch-lam-00-lr-{args.lr}'
     # =
    print("exp_name=", exp_name)
    print("GPU::",args.gpu)
    exp_path = f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/DFEW-UAR/{args.save_dir_name}"
    exp_path = os.path.join(exp_path, exp_name)

    save_check_path = f"/home/zjl/72-torch/Mult-EAC/Erasing-Attention-Consistency-main/DFEW-UAR/{args.save_dir_name}"
    if not os.path.exists(save_check_path):
        os.makedirs(save_check_path)
    # exp_path = os.path.join(exp_path, exp_name)

    if not os.path.exists(exp_path):
        os.makedirs(exp_path)
    writer = SummaryWriter(save_check_path)
    is_best = 0.0
    best_best_UAR = 0.0
    best_UAR = 0.0
    for i in range(1, args.epochs + 1):
        train_acc, train_loss = train(args, model, train_loader, optimizer, scheduler, device)
        # train_acc, train_loss = test(args,model, test_loader, device)
        test_acc, test_loss, UAR, cm = test(args,model, test_loader, device)
        if test_acc > is_best :
            is_best = test_acc
            best_best_UAR = UAR
            name = f'{str(args.data_num)}_best_best_UAR'
            print_confusion_matrix(cm,name)
            save_checkpoint(
                {
                    'epoch': i + 1,
                    'state_dict': model.state_dict(),
                    'best_prec1': round(is_best.item(), 4),
                    'best_best_UAR': round(best_best_UAR.item(), 4),
                },
                save_check_path,
                filename='best.pth.tar')
        if UAR > best_UAR:
            best_UAR = UAR
            name = f'{str(args.data_num)}_best_UAR'
            print_confusion_matrix(cm,name)


        # writer.add_scalar('train_loss', round(train_loss.item(),2), i)
        # writer.add_scalar('val_accuracy', round(test_acc.item(),4), i)
        # print(
        #     '  test_acc : {:.4} test_loss : {:.2} best_acc : {:.4}'.format(
        #         test_acc, test_loss, is_best))
        print(
            'Epoch : {} train_acc : {:.4} train_loss : {:.2} test_acc : {:.4} test_loss : {:.2} best_acc : {:.4}，best_best_UAR : {:.4}，best_UAR : {:.4} '.format(
                i, train_acc, train_loss, test_acc, test_loss, is_best, best_best_UAR, best_UAR))

        # with open('rebuttal_50_noise_'+str(args.label_path)+'.txt', 'a') as f:
        # with open(log_path, 'a') as f:
        #     f.write(str(i)+'_'+str(test_acc)+'\n')

if __name__ == '__main__':
    args.gpu = 0
    data_num = 3
    args.lr = 0.00003

    args.batch_size = 32
    args.num_segments = 8

    args.png = data_num
    args.data_num = data_num
    args.save_dir_name = f'DFEW-Mult-{data_num}-batch-{args.batch_size}-numseg-{args.num_segments}-lr-{args.lr}-UAR'
    print(f"fold:{args.save_dir_name}")

    # args.train_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/AFEW_txt/AFEW-train.txt"
    # args.test_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/AFEW_txt/AFEW-val.txt"


    args.train_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/DFEW_set_{data_num}_train.txt"
    args.test_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/DFEW_set_{data_num}_test.txt"

    # args.train_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/Oulu-random/oulu-10-{str(data_num)}/oulu-train-10-{str(data_num)}.txt"
    # args.test_txt_path = f"/home/zjl/72-torch/Former-DFER-main/annotation/Oulu-random/oulu-10-{str(data_num)}/oulu-test-10-{str(data_num)}.txt"

    main()
    #
    # args.train_txt_path = f"/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/CK+/CK_origin_10fold_txt/ck-10-{str(data_num)}/ck-train-{str(data_num)}.txt"
    # args.test_txt_path = f"/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/CK+/CK_origin_10fold_txt/ck-10-{str(data_num)}/ck-test-{str(data_num)}.txt"


    # args.train_txt_path = "/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/AFEW_new/AFEW-train.txt"

    # args.test_txt_path = "/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/AFEW_new/AFEW-val.txt"



    # args.train_txt_path = f"/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/MMI-train-test/new_10_fold_16/10-{str(data_num)}/10-train-{str(data_num)}.txt"
    # args.test_txt_path = f"/data/jlzhang/Py_protect/2022-08-05/pytorch-coviar-master/data/datalists/MMI-train-test/new_10_fold_16/10-{str(data_num)}/10-test-{str(data_num)}.txt"




