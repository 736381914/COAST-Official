import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from collections import OrderedDict
from typing import List

import os
import random
import numpy as np
from tqdm import tqdm
from PIL import Image
import json
import pickle
import re


class ImageNetOneCategory(Dataset):
    def __init__(self, dataset_dir, category_id, transform, train=True) -> None:
        super().__init__()
        self.dataset_dir = os.path.join(dataset_dir, 'train') if train else os.path.join(dataset_dir, 'val')
        self.category_id = category_id
        self.transform = transform

        self.categorys = []
        with open('ind_name.txt', 'r') as f:
            lines = f.readlines()
            for line in lines:
                self.categorys.append(line.strip().split(" ")[1])

        self.image_files = []
        self.category_dir = os.path.join(self.dataset_dir, self.categorys[self.category_id])
        for root, dirs, files in os.walk(self.category_dir):
            for file in files:
                if file.endswith('.JPEG'):
                    self.image_files.append(os.path.join(root, file))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx]).convert('RGB')
        image = self.transform(image)
        return image

    def get_image_path(self, idx):
        return self.image_files[idx]

    def get_category_name(self):
        return self.categorys[self.category_id]


class CleanedImageNet(Dataset):
    def __init__(self, dataset_dir, cleaned_dir, context_dir, similar_words_dir, height, width, transform):
        super().__init__()
        self.dataset_dir = dataset_dir  # /home/zrf/datasets/ImageNet_100
        self.cleaned_dir = cleaned_dir  # cleaned/
        self.context_dir = context_dir  # texts/matched_info_in100.jsonl
        self.similar_words_dir = similar_words_dir  # similar_words_in100/simiar_words_in100.pkl
        self.transform = transform  # None
        self.height = height  # 512
        self.width = width  # 512

        self.categorys = []
        with open('texts/ind_name_in100.txt', 'r') as f:
            lines = f.readlines()
            for line in lines:  # '0 n01498041 鱼, stingray\n'
                self.categorys.append(line.strip().split(" ")[1])  # ['n01498041', ... , 'n07745940'], len = 100

        with open(context_dir, 'r') as f:  # texts/matched_info_in100.jsonl
            # line: '{"train/n01498041/n01498041_8832.JPEG": "water, rocks, coral"}\n'
            contexts = [json.loads(line) for line in f]  # [{'xx.JPEG': 'water'}, {'xx.JPEG': 'leaves'}], len = 5000

        # d: {'train/n01498041/n01498041_8832.JPEG': 'water, rocks, coral'}
        self.contexts = {k: v for d in contexts for k, v in
                         d.items()}  # {'n07745940_1657.JPEG': 'water', 'n07745940_12232.JPEG': 'leaves'}
        self.cleaned_files = list(self.contexts.keys())  # ['n07745940_1657.JPEG', 'n07745940_12232.JPEG']

        # 读取 simiar_words_dict
        with open(similar_words_dir, 'rb') as f:
            self.simiar_words_dict = pickle.load(f)

    def __len__(self):
        return len(self.cleaned_files)  # 5000

    def __getitem__(self, idx):  # 0
        # ('/home/zrf/datasets/ImageNet_100', 'train/n01498041/n01498041_8832.JPEG'), size = (512, 512)
        image = Image.open(os.path.join(self.dataset_dir,
                                        self.cleaned_files[idx])).convert('RGB').resize((self.height, self.width))
        # 创建和 image 形状相同的全白 mask 图像, size = (512, 512)
        mask = Image.fromarray(np.ones((image.size[1], image.size[0])) * 255)  # (512, 512)

        # 获取上下文元素
        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        # self.contexts[self.cleaned_files[idx]]: 'water, rocks, coral'
        contexts_ele = self.contexts[self.cleaned_files[idx]][:73]  # 'water, rocks, coral'

        # 获取主体内容
        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        cls_id = self.cleaned_files[idx].split('/')[1]  # n01498041
        # 给定一个 cls_id, 取出相应的 words_list 和 probs_list
        words_list = self.simiar_words_dict[cls_id]['words_list']  # len == 229
        probs_list = self.simiar_words_dict[cls_id]['probs_list']  # len == 229
        # len(probs_list): 73
        probabilities = np.zeros(len(probs_list) + 1)  # (230)
        # 归一化概率分布
        # (229) = (229) / 0.074
        probabilities[1:] = np.array(probs_list) / sum(probs_list)
        # 把概率分布变成累积分布函数(CDF), 并调整形状, 方便后续和随机数做比较
        # probabilities: (0, 0.138, 0.059, ... , 0.0008), shape = (230)
        # np.cumsum(probabilities, axis=-1): (0, 0.138, 0.198, ... , 1.0), shape = (230)
        cum_prob = np.cumsum(probabilities, axis=-1)[:, None]  # (230, 1)
        # 从 [0,1) 区间中，均匀随机采样 1 个随机数
        r = np.random.uniform(size=(1))  # (0.91), shape = (1)
        # (cum_prob > r).T: (1, 230), 每一行对应一个随机数, 每一列对应一个CDF, 只要某个 CDF 大于 r, 那么从这一列往后全部大于 r
        # 在 axis=-1 上, 找最大值第一次出现的索引
        samples = np.argmax((cum_prob > r).T, axis=-1)  # array([148]), shape = (1)
        subject = words_list[samples.item() - 1]  # 'bobcat'

        prompt = f"A photo of a {subject} with {contexts_ele}."  # 'A photo of a bobcat with sand, shells, water.'
        if self.transform:  # None
            image = self.transform(image)

        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        # self.cleaned_files[idx].split('/'): ['train', 'n01498041', 'n01498041_8832.JPEG']
        cates, files = self.cleaned_files[idx].split('/')[1:]  # 'n01498041', 'n01498041_8832.JPEG'
        # (512, 512), (512, 512), 'A photo of a bobcat with sand, shells, water.', 'n01498041', 'n01498041_8832.JPEG'
        return image, mask, prompt, cates, files

    def collate_fn(self, batch):  # [(image, mask, prompt, cates, files), (image, mask, prompt, cates, files)]
        # (image, image), (mask, mask), (prompt, prompt), (cates, cates), (files, files)
        images, masks, prompts, cates, files = zip(*batch)
        # images: ((512, 512), (512, 512))
        # masks: ((512, 512), (512, 512))
        # prompts: ('A photo of a bobcat with sand, water.', 'A photo of a crocodile with coral, seaweed.')
        # cates: ('n01498041', 'n01498041')
        # files: ('n01498041_8832.JPEG', 'n01498041_7184.JPEG')
        return images, masks, prompts, cates, files


class ImageNet(Dataset):
    def __init__(self, dataset_dir, transform, train=True, clean_dir=None) -> None:
        super().__init__()
        self.dataset_dir = os.path.join(dataset_dir, 'train') if train else os.path.join(dataset_dir, 'val')
        self.transform = transform
        self.classes_dict = {}
        with open('texts/ind_name.txt', 'r') as f:
            lines = f.readlines()
            for line in lines:
                self.classes_dict[line.strip().split(" ")[1]] = f'a nice {line.strip().split(",")[1].strip()}'
        self.classes = list(self.classes_dict.values())

        if clean_dir:
            with open(clean_dir, 'r') as f:
                contexts = [json.loads(line) for line in f]

            self.contexts = {k: v for d in contexts for k, v in d.items()}
            self.cleaned_files = list(self.contexts.keys())
            self.labels = [self.classes.index(self.classes_dict[f.split('/')[0].strip()]) for f in self.cleaned_files]
            self.images = [os.path.join(dataset_dir, file) for file in self.cleaned_files]
        else:
            self.images = []
            self.labels = []
            for cate in self.classes_dict.keys():
                cate_dir = os.path.join(self.dataset_dir, cate)
                for f in os.listdir(cate_dir):
                    if f.endswith('.JPEG'):
                        self.images.append(os.path.join(cate_dir, f))
                        self.labels.append(self.classes.index(self.classes_dict[cate]))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        image = self.transform(image)
        label = self.labels[idx]
        return image, label


class CleanedCifar100(Dataset):
    def __init__(self, dataset_dir, cleaned_dir, context_dir, similar_words_dir, height, width, transform):
        super().__init__()
        self.dataset_dir = dataset_dir  # /home/zrf/datasets/CIFAR100
        self.cleaned_dir = cleaned_dir  # cleaned_c100/
        self.context_dir = context_dir  # texts/matched_info_c100.jsonl
        self.similar_words_dir = similar_words_dir  # similar_words_c100/simiar_words_c100.pkl
        self.transform = transform  # None
        self.height = height  # 512
        self.width = width  # 512

        with open(context_dir, 'r') as f:  # texts/matched_info_c100.jsonl
            # line: '{"train/apple/apple_477.jpeg": "background"}\n'
            contexts = [json.loads(line) for line in f]  # [{'xx.JPEG': 'leaves'}, {'xx.JPEG': 'grass'}], len = 5000

        # d: {'train/apple/apple_477.jpeg': 'background'}
        self.contexts = {k: v for d in contexts for k, v in
                         d.items()}  # {'apple_477.jpeg': 'background', 'worm_137.jpeg': 'background'}
        self.cleaned_files = list(self.contexts.keys())  # ['train/apple/apple_477.jpeg', 'train/worm/worm_137.jpeg']

        # 读取 simiar_words_dict
        with open(similar_words_dir, 'rb') as f:
            self.simiar_words_dict = pickle.load(f)

    def __len__(self):
        return len(self.cleaned_files)  # 5000

    def __getitem__(self, idx):  # 0
        # ('/home/zrf/datasets/CIFAR100', 'train/apple/apple_477.jpeg'), size = (512, 512)
        image = Image.open(os.path.join(self.dataset_dir,
                                        self.cleaned_files[idx])).convert('RGB').resize((self.height, self.width))
        # 创建和 image 形状相同的全白 mask 图像, size = (512, 512)
        mask = Image.fromarray(np.ones((image.size[1], image.size[0])) * 255)  # (512, 512)

        # 获取上下文元素
        # self.cleaned_files[idx]: 'train/apple/apple_477.jpeg'
        # self.contexts[self.cleaned_files[idx]]: 'background'
        contexts_ele = self.contexts[self.cleaned_files[idx]][:73]  # 'background'

        # 获取主体内容
        # self.cleaned_files[idx]: 'train/apple/apple_477.jpeg'
        cls_name = self.cleaned_files[idx].split('/')[1]  # apple
        # 特判处理
        if cls_name == 'aquarium_fish':
            cls_name = 'fish'
        elif cls_name == 'sweet_pepper':
            cls_name = 'pepper'
        # 给定一个 cls_name, 取出相应的 words_list 和 probs_list
        words_list = self.simiar_words_dict[cls_name]['words_list']  # len == 52
        probs_list = self.simiar_words_dict[cls_name]['probs_list']  # len == 52
        # len(probs_list): 52
        probabilities = np.zeros(len(probs_list) + 1)  # (53)
        # 归一化概率分布
        # (52) = (52) / 0.0254
        probabilities[1:] = np.array(probs_list) / sum(probs_list)
        # 把概率分布变成累积分布函数(CDF), 并调整形状, 方便后续和随机数做比较
        # probabilities: (0, 0.096,0.062, ... , 0.009), shape = (53)
        # np.cumsum(probabilities, axis=-1): (0, 0.096, 0.159, ... , 1.0), shape = (53)
        cum_prob = np.cumsum(probabilities, axis=-1)[:, None]  # (53, 1)
        # 从 [0,1) 区间中，均匀随机采样 1 个随机数
        r = np.random.uniform(size=(1))  # (0.46), shape = (1)
        # (cum_prob > r).T: (1, 53), 每一行对应一个随机数, 每一列对应一个CDF, 只要某个 CDF 大于 r, 那么从这一列往后全部大于 r
        # 在 axis=-1 上, 找最大值第一次出现的索引
        samples = np.argmax((cum_prob > r).T, axis=-1)  # array([13]), shape = (1)
        subject = words_list[samples.item() - 1]  # 'delicata'

        prompt = f"A photo of a {subject} with {contexts_ele}."  # 'A photo of a delicata with background, lighting.'
        if self.transform:  # None
            image = self.transform(image)

        # self.cleaned_files[idx]: 'train/apple/apple_477.jpeg'
        # self.cleaned_files[idx].split('/'): ['train', 'apple', 'apple_477.jpeg']
        cates, files = self.cleaned_files[idx].split('/')[1:]  # 'apple', 'apple_477.jpeg'
        # (512, 512), (512, 512), 'A photo of a delicata with background, lighting.', 'apple', 'apple_477.jpeg'
        return image, mask, prompt, cates, files

    def collate_fn(self, batch):  # [(image, mask, prompt, cates, files), (image, mask, prompt, cates, files)]
        # (image, image), (mask, mask), (prompt, prompt), (cates, cates), (files, files)
        images, masks, prompts, cates, files = zip(*batch)
        # images: ((512, 512), (512, 512))
        # masks: ((512, 512), (512, 512))
        # prompts: ('A photo of a delicata with background, lighting.', 'A photo of a sapodilla with branch, leaves.')
        # cates: ('apple', 'apple')
        # files: ('apple_477.jpeg', 'apple_67.jpeg')
        return images, masks, prompts, cates, files


class CleanedCifar10(Dataset):
    def __init__(self, dataset_dir, cleaned_dir, context_dir, similar_words_dir, height, width, transform):
        super().__init__()
        self.dataset_dir = dataset_dir  # /home/zrf/datasets/CIFAR10
        self.cleaned_dir = cleaned_dir  # cleaned_c10/
        self.context_dir = context_dir  # texts/matched_info_c10.jsonl
        self.similar_words_dir = similar_words_dir  # similar_words_c10/simiar_words_c10.pkl
        self.transform = transform  # None
        self.height = height  # 512
        self.width = width  # 512

        with open(context_dir, 'r') as f:  # texts/matched_info_c10.jsonl
            # line: '{"train/airplane/airplane_500.jpeg": "background"}\n'
            contexts = [json.loads(line) for line in f]  # [{'xx.jpeg': 'trees'}, {'xx.jpeg': 'ground'}], len = 5000

        # d: {'train/airplane/airplane_500.jpeg': 'background'}
        self.contexts = {k: v for d in contexts for k, v in
                         d.items()}  # {'airplane_500.jpeg': 'background', 'truck_4055.jpeg': 'ground'}
        self.cleaned_files = list(
            self.contexts.keys())  # ['train/airplane/airplane_500.jpeg', 'train/truck/truck_4055.jpeg']

        # 读取 simiar_words_dict
        with open(similar_words_dir, 'rb') as f:
            self.simiar_words_dict = pickle.load(f)  # len = 10

    def __len__(self):
        return len(self.cleaned_files)  # 500

    def __getitem__(self, idx):  # 0
        # ('/home/zrf/datasets/CIFAR10', 'train/airplane/airplane_500.jpeg'), size = (512, 512)
        image = Image.open(os.path.join(self.dataset_dir,
                                        self.cleaned_files[idx])).convert('RGB').resize((self.height, self.width))
        # 创建和 image 形状相同的全白 mask 图像, size = (512, 512)
        mask = Image.fromarray(np.ones((image.size[1], image.size[0])) * 255)  # (512, 512)

        # 获取上下文元素
        # self.cleaned_files[idx]: 'train/airplane/airplane_500.jpeg'
        # self.contexts[self.cleaned_files[idx]]: 'background'
        contexts_ele = self.contexts[self.cleaned_files[idx]][:73]  # 'background'

        # 获取主体内容
        # self.cleaned_files[idx]: 'train/airplane/airplane_500.jpeg'
        cls_name = self.cleaned_files[idx].split('/')[1]  # airplane
        # 给定一个 cls_name, 取出相应的 words_list 和 probs_list
        words_list = self.simiar_words_dict[cls_name]['words_list']  # len == 22
        probs_list = self.simiar_words_dict[cls_name]['probs_list']  # len == 22
        # len(probs_list): 22
        probabilities = np.zeros(len(probs_list) + 1)  # (23)
        # 归一化概率分布
        # (22) = (22) / 0.0218
        probabilities[1:] = np.array(probs_list) / sum(probs_list)
        # 把概率分布变成累积分布函数(CDF), 并调整形状, 方便后续和随机数做比较
        # probabilities: (0, 0.219, 0.173, ... , 0.0109), shape = (23)
        # np.cumsum(probabilities, axis=-1): (0, 0.219, 0.392, ... , 1.0), shape = (23)
        cum_prob = np.cumsum(probabilities, axis=-1)[:, None]  # (23, 1)
        # 从 [0,1) 区间中，均匀随机采样 1 个随机数
        r = np.random.uniform(size=(1))  # (0.79), shape = (1)
        # (cum_prob > r).T: (1, 23), 每一行对应一个随机数, 每一列对应一个CDF, 只要某个 CDF 大于 r, 那么从这一列往后全部大于 r
        # 在 axis=-1 上, 找最大值第一次出现的索引
        samples = np.argmax((cum_prob > r).T, axis=-1)  # array([10]), shape = (1)
        subject = words_list[samples.item() - 1]  # 'lancair'

        prompt = f"A photo of a {subject} with {contexts_ele}."  # 'A photo of a lancair with background.'
        if self.transform:  # None
            image = self.transform(image)

        # self.cleaned_files[idx]: 'train/airplane/airplane_500.jpeg'
        # self.cleaned_files[idx].split('/'): ['train', 'airplane', 'airplane_500.jpeg']
        cates, files = self.cleaned_files[idx].split('/')[1:]  # 'airplane', 'airplane_500.jpeg'
        # (512, 512), (512, 512), 'A photo of a lancair with background.', 'airplane', 'airplane_500.jpeg'
        return image, mask, prompt, cates, files

    def collate_fn(self, batch):  # [(image, mask, prompt, cates, files), (image, mask, prompt, cates, files)]
        # (image, image), (mask, mask), (prompt, prompt), (cates, cates), (files, files)
        images, masks, prompts, cates, files = zip(*batch)
        # images: ((512, 512), (512, 512))
        # masks: ((512, 512), (512, 512))
        # prompts: ('A photo of a lancair with background.', 'A photo of a taylorcraft with runway, terminal building.')
        # cates: ('airplane', 'airplane')
        # files: ('airplane_500.jpeg', 'airplane_3647.jpeg')
        return images, masks, prompts, cates, files


class CleanedImageNetID(Dataset):
    def __init__(self, dataset_dir, cleaned_dir, context_dir, height, width, transform):
        super().__init__()
        self.dataset_dir = dataset_dir  # /home/zrf/datasets/ImageNet_100
        self.cleaned_dir = cleaned_dir  # cleaned/
        self.context_dir = context_dir  # texts/matched_info_in100.jsonl
        self.transform = transform  # None
        self.height = height  # 512
        self.width = width  # 512

        self.categorys = {}
        pattern = re.compile(r"\b(?!n\d+)[a-zA-Z]+(?: [a-zA-Z]+)*\b")
        with open('texts/ind_name_in100.txt', 'r') as f:
            lines = f.readlines()
            for line in lines:  # '0 n01498041 鱼, stingray\n'
                matches = pattern.findall(line)  # ['stingray']
                if len(matches) > 0:  # True
                    # line.strip().split(" ")[1]: 'n01498041'
                    # matches[0]: 'stingray'
                    self.categorys[line.strip().split(" ")[1]] = matches[0].lower()  # {'n01498041': 'stingray'}, len = 100

        with open(context_dir, 'r') as f:  # texts/matched_info_in100.jsonl
            # line: '{"train/n01498041/n01498041_8832.JPEG": "water, rocks, coral"}\n'
            contexts = [json.loads(line) for line in f]  # [{'xx.JPEG': 'water'}, {'xx.JPEG': 'leaves'}], len = 12986

        # d: {'train/n01498041/n01498041_8832.JPEG': 'water, rocks, coral'}
        self.contexts = {k: v for d in contexts for k, v in
                         d.items()}  # {'n07745940_1657.JPEG': 'water', 'n07745940_12232.JPEG': 'leaves'}
        self.cleaned_files = list(self.contexts.keys())  # ['n07745940_1657.JPEG', 'n07745940_12232.JPEG']

    def __len__(self):
        return len(self.cleaned_files)  # 12986

    def __getitem__(self, idx):  # 0
        # ('/home/zrf/datasets/ImageNet_100', 'train/n01498041/n01498041_8832.JPEG'), size = (512, 512)
        image = Image.open(os.path.join(self.dataset_dir,
                                        self.cleaned_files[idx])).convert('RGB').resize((self.height, self.width))
        # 创建和 image 形状相同的全白 mask 图像, size = (512, 512)
        mask = Image.fromarray(np.ones((image.size[1], image.size[0])) * 255)  # (512, 512)

        # 获取上下文元素
        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        # self.contexts[self.cleaned_files[idx]]: 'water, rocks, coral'
        contexts_ele = self.contexts[self.cleaned_files[idx]][:73]  # 'water, rocks, coral'

        # 获取主体内容
        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        cls_id = self.cleaned_files[idx].split('/')[1]  # n01498041
        subject = self.categorys[cls_id]  # 'stingray'

        # special cases, we need more prompts for help, otherwise the generated images will not look like ImageNet classes.
        if subject == 'kite' or subject == 'quail':
            subject += ' bird'
        if subject == 'chest':
            subject += ' box'
        if subject == 'tick':
            subject += ' bite'
        if subject == 'ox' or subject == 'impala':
            subject += ' animal'
        if subject == 'nail':
            subject = 'wire nail'

        prompt = f"A photo of a {subject} with {contexts_ele}."  # 'A photo of a stingray with sand, shells, water.'
        if self.transform:  # None
            image = self.transform(image)

        # self.cleaned_files[idx]: 'train/n01498041/n01498041_8832.JPEG'
        # self.cleaned_files[idx].split('/'): ['train', 'n01498041', 'n01498041_8832.JPEG']
        cates, files = self.cleaned_files[idx].split('/')[1:]  # 'n01498041', 'n01498041_8832.JPEG'
        # (512, 512), (512, 512), 'A photo of a bobcat with sand, shells, water.', 'n01498041', 'n01498041_8832.JPEG'
        return image, mask, prompt, cates, files

    def collate_fn(self, batch):  # [(image, mask, prompt, cates, files), (image, mask, prompt, cates, files)]
        # (image, image), (mask, mask), (prompt, prompt), (cates, cates), (files, files)
        images, masks, prompts, cates, files = zip(*batch)
        # images: ((512, 512), (512, 512))
        # masks: ((512, 512), (512, 512))
        # prompts: ('A photo of a bobcat with sand, water.', 'A photo of a crocodile with coral, seaweed.')
        # cates: ('n01498041', 'n01498041')
        # files: ('n01498041_8832.JPEG', 'n01498041_7184.JPEG')
        return images, masks, prompts, cates, files