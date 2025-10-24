# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import torch.utils.data as data
import pandas as pd
import random
from torchvision import transforms
from coviar import get_num_frames
from coviar import load
from utils import *


def get_seg_range(n, num_segments, seg):

    seg_size = float(n - 1) / num_segments
    seg_begin = int(np.round(seg_size * seg))
    seg_end = int(np.round(seg_size * (seg + 1)))



    if seg_end == seg_begin:
        seg_end = seg_begin + 1
        if seg_end > (n - 1):
            seg_end = seg_end - 1

    return seg_begin, seg_end


def clip_and_scale(img, size):
    return (img * (127.5 / size)).astype(np.int32)

def swap_label(x):
    if x == 0:
        label_name = 3

    elif x == 1:
        label_name = 5

    elif x == 2:
        label_name = 6

    elif x == 3:
        label_name = 0

    elif x == 4:
        label_name = 1

    elif x == 5:
        label_name = 4

    elif x == 6:
        label_name = 2
    return int(label_name)

def mv_image_process(mv_load_image):
    mv_load_image = clip_and_scale(mv_load_image, 20)
    mv_load_image += 128
    mv_load_image = (np.minimum(np.maximum(mv_load_image, 0), 255)).astype(np.uint8)

    return mv_load_image

def R_image_process(R_load_image):
    R_load_image += 128
    R_load_image = (np.minimum(np.maximum(R_load_image, 0), 255)).astype(np.uint8)

    return R_load_image

class RafDataset(data.Dataset):
    def __init__(self, args, phase, basic_aug=True, transform=None , mv_transform=None):
        self.raf_path = args.raf_path
        self.phase = phase
        self.basic_aug = basic_aug
        self.transform = transform
        self._num_segments = args.num_segments
        ##原始
        # df = pd.read_csv(os.path.join(self.raf_path, 'EmoLabel', args.label_path), sep=' ', header=None)
        
        name_c = 0
        numframes_c = 1
        label_c = 2

        ##原始
        # if phase == 'train':
        #     dataset = df[df[name_c].str.startswith('train')]
        # else:
        #     df = pd.read_csv(os.path.join(self.raf_path, 'EmoLabel/list_patition_label.txt'), sep=' ', header=None)
        #     dataset = df[df[name_c].str.startswith('test')]
        #

        if phase == 'train':
            df = pd.read_csv(args.train_txt_path, sep=' ', header=None)
            dataset = df
        else:
            df = pd.read_csv(args.test_txt_path, sep=' ', header=None)
            dataset = df
        ##原始
        # self.label = dataset.iloc[:, label_c].values - 1
        self.label = dataset.iloc[:, label_c].values
        self.numframes = dataset.iloc[:, numframes_c].values

        images_names = dataset.iloc[:, name_c].values
        self.aug_func = [flip_image, add_g]
        self.file_paths = []
        self.clean = (args.label_path == 'list_patition_label.txt')
        self.mv_transform = mv_transform
        ##原始
        # for f in images_names:
        #     f = f.split(".")[0]
        #     f += '_aligned.jpg'
        #     file_name = os.path.join(self.raf_path, 'Image/aligned', f)
        #     self.file_paths.append(file_name)



        for f in images_names:
            f = f.split('.')[0]
            file_name = os.path.join(self.raf_path, f)
            self.file_paths.append(file_name)
            # self.file_paths.append(f)  ##DFEW

    def _get_test_frame_index(self, num_frames, seg):

        seg_size = float(num_frames - 1) / self._num_segments
        v_frame_idx = int(np.round(seg_size * (seg + 0.5)))

        return v_frame_idx


    def _get_frame_index(self, num_frames, seg):


        seg_begin, seg_end = get_seg_range(num_frames, self._num_segments, seg)
        v_frame_idx = random.randint(seg_begin, seg_end)

        return v_frame_idx

    def _get_test_frame_index(self, num_frames, seg):


        seg_begin, seg_end = get_seg_range(num_frames, self._num_segments, seg)
        v_frame_idx = random.randint(seg_begin, seg_end)

        return v_frame_idx




    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        label = self.label[idx]
        # label = swap_label(int(label))
        numframes = self.numframes[idx]

        video_path = self.file_paths[idx]
        video_name = video_path.split('/')[-1]
        # ori_video_path = f"/home/zjl/72-torch/pytorch-coviar-master/data/Oulu_image_base/{str(label)}/{video_name}"


        # ori_video_path = f"/data/zjl/192-torch/pytorch-coviar-master/data/Oulu_image_base/{str(label)}/{video_name}"
        # DFEW_compress = "/data/zjl/192-torch/pytorch-coviar-master/data/DFEW-compress/DFEW_image_align/"

        # DFEW_video_compress = os.path.join(DFEW_compress, video_name)
        #
        # compress_path = DFEW_video_compress + '.mp4'

        #
        ###AFEW的数据加载
        # train_name, label_name, video_name = video_path.split('/')[-3:]
        # DFEW_compress = f"/home/zjl/72-torch/pytorch-coviar-master/data/AFEW_compress_1GOP_add/{str(train_name)}/{str(label_name)}/{video_name}"
        # compress_path = DFEW_compress + '.mp4'

        ##DFEW数据加载
        DFEW_compress = "/home/zjl/72-torch/pytorch-coviar-master/data/DFEW_compress_1GOP/DFEW_image_align/"
        DFEW_video_compress = os.path.join(DFEW_compress, video_name)
        compress_path = DFEW_video_compress + '.mp4'

        im_list = os.listdir(video_path)
        # im_list.sort(key=lambda x: int(x.replace("_frame_", "").split('.')[0]))####AFEW

        # im_list.sort(key=lambda x: int(x.replace("frame", "").split('.')[0]))####MMI

        # im_list.sort(key=lambda x: int(x.replace("FirstF_", "").split('.')[0]))  ###oulua
        im_list = sorted(im_list)

        I_image = []
        mv_image = []
        R_image = []

        for seg in range(self._num_segments) :
            image_name_index = self._get_frame_index(num_frames=numframes, seg=seg)

            # I_load_image = load(compress_path, 0, image_name_index, 0, True)

            image_name = im_list[image_name_index]
            sig_image_path = os.path.join(video_path , image_name)
            I_load_image  = cv2.imread(sig_image_path)

            # mv_load_image = np.random.randn(256, 256, 3)
            # R_load_image = np.random.randn(256, 256, 3)

            mv_load_image = load(compress_path, 0, image_name_index, 1, True)
            R_load_image = load(compress_path, 0, image_name_index, 2, True)

            # if self.phase == 'train':
            #     image_name_index = self._get_frame_index(num_frames=numframes, seg=seg)
            # else:
            #     image_name_index = self._get_test_frame_index(num_frames=numframes, seg=seg)
            # print(video_path)
            # print("image_name_index",image_name_index)
            # print("seg==",seg)
            # print("im_list==",im_list)
            # print(im_list[image_name_index])

            # image_name = im_list[image_name_index]
            # sig_image_path = os.path.join(video_path, image_name)
            # img = cv2.imread(sig_image_path)

            I_load_image = I_load_image[:, :, ::-1]


            mv_load_image = mv_image_process(mv_load_image)
            R_load_image = R_image_process(R_load_image)

            I_image.append(I_load_image)
            mv_image.append(mv_load_image)
            R_image.append(R_load_image)
        
        # if not self.clean:
        #     image1 = image
        #     image_1 = []
        #     for img in image:
        #         image1 = self.aug_func[0](img)
        #         image_1.append(self.transform(image1))
        #     image1 = image_1




        if self.phase == 'train':
            image_0 =[]
            image_0_R = []
            flg = 0
            if self.basic_aug and random.uniform(0, 1) > 0.5:
                # image = self.aug_func[1](image)
                flg = 1
                for img_I in I_image:
                    image_0.append(self.aug_func[1](img_I))

                for img_R in R_image:
                    image_0_R.append(self.aug_func[1](img_R))


            if flg == 1 :
                I_image = image_0
                R_image = image_0_R

        if self.transform is not None:
            image_0 = []
            image_0_R = []

            for img_I in I_image:
                image_0.append(self.transform(img_I))

            for img_R in R_image:
                image_0_R.append(self.transform(img_R))



            I_image = image_0
            R_image = image_0_R


        I_image = torch.stack(I_image)

        R_image = torch.stack(R_image)

        mv_images = self.mv_transform(mv_image)

        mv_images = np.array(mv_images)
        mv_images = np.transpose(mv_images, (0, 3, 1, 2))
        mv_images = torch.from_numpy(mv_images).float() / 255.0
        mv_images = (mv_images - 0.5)
        
        # if self.clean:
        #     image_1 = []
        #     for img_I in I_image:
        #
        #         image_1.append(transforms.RandomHorizontalFlip(p=1)(img))
        #     image1 = image_1





        return I_image, mv_images, R_image, label, idx