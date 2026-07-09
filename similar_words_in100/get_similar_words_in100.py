# -*- coding: utf-8 -*-
import re
import torch
import clip
import gensim
import gensim.downloader
from nltk.stem import WordNetLemmatizer
import numpy as np
import pickle
import nltk


def get_all_cls_names():
    """
    获取 ImageNet-1000 的类名
    """
    txt_file = "../texts/ind_name.txt"
    cls_names = []

    pattern = re.compile(r"\b(?!n\d+)[a-zA-Z]+(?: [a-zA-Z]+)*\b")

    with open(txt_file, "r", encoding="utf-8") as f:  # texts/ind_name_in100.txt
        for line in f:  # '0 n01498041 鱼, stingray\n'
            matches = pattern.findall(line)  # ['stingray']
            if len(matches) > 0:  # True
                cls_names.append(matches[0].lower())  # ['stingray', 'hen', ... , 'strawberry'], len = 100

    print(cls_names)
    return cls_names


def get_in100_cls_mapping():
    """
    获取 ImageNet-100 的id和类名的映射
    """
    cls_dict = {}

    with open("../texts/ind_name_in100.txt", "r", encoding="utf-8") as f:
        for line in f:  # '0 n01498041 鱼, stingray\n'
            line = line.strip()  # '0 n01498041 鱼, stingray'
            parts = line.split(maxsplit=2)  # ['0', 'n01498041', '鱼, stingray']

            cls_id = parts[1]  # 'n01498041'
            rest = parts[2]  # '鱼, stingray'

            # 以逗号分割，取第一个英文短语
            segments = [s.strip() for s in rest.split(',')]  # ['鱼', 'stingray']

            cls_name = segments[1]  # 'stingray'
            # # {'n01498041': 'stingray', 'n01514859': 'hen', ... , 'n07745940': 'strawberry'}
            cls_name = cls_name.replace(' ', '_')  # killer whale → killer_whale
            cls_dict[cls_id] = cls_name.lower()  # len = 100

    print(cls_dict)
    return cls_dict


def generate_prompt(name: str) -> str:  # 'stingray'
    """
    为 CLIP 自动生成 prompt，并根据首字母选择 a 或 an
    """
    name = name.strip().lower()  # 'stingray'
    # 判断首字母是否是元音
    first_char = name[0]  # 's'
    if first_char in "aeiou":
        article = "an"
    else:
        article = "a"
    return f"a photo of {article} {name}"


def compute_pairwise_similarity_threshold(cls_names):
    """
    计算成对的 ImageNet-100 类名的相似度，得到阈值thr_text
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cuda
    # 加载 OpenAI 官方的 CLIP 模型 (model) 和 对应的预处理函数 (preprocess)
    model, preprocess = clip.load("ViT-L/14", device=device)
    # 切换为评估模式, 禁用训练阶段的特殊机制: 如 Dropout 和 BatchNorm
    model.eval()

    # 不需要计算梯度
    with torch.no_grad():
        # 编码类名, 构造统一 prompt
        # ['a photo of a stingray', 'a photo of a hen', ... , 'a photo of a strawberry']
        prompts = [generate_prompt(name) for name in cls_names]  # len = 100

        # 将 prompt 转换成 模型能理解的 token ID
        # clip.tokenize 会做以下事情:
        # 1、分词 (tokenize)
        # 2、添加特殊 token (开始 token [SOS]、结束 token [EOS] 等)
        # 3、填充到固定长度 (padding), 返回一个 整数矩阵
        # tensor([[49406,   320,  1125,  ...,     0,     0,     0],
        #         [49406,   320,  1125,  ...,     0,     0,     0],
        #         [49406,   320,  1125,  ...,     0,     0,     0]], device='cuda:0')
        text_tokens = clip.tokenize(prompts).to(device)  # torch.Size([100, 77])
        # 文本编码器 (encode_text) → 输入文本 token, 输出向量
        text_embeddings = model.encode_text(text_tokens)   # torch.Size([100, 768])
        # L2 归一化转为单位向量: torch.Size([100, 768]) / torch.Size([100, 1])
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)  # torch.Size([100, 768])

    # 计算余弦相似度矩阵, torch.Size([100, 768]), torch.Size([768, 100])
    sim_matrix = text_embeddings @ text_embeddings.T  # torch.Size([100, 100])

    # 去掉对角线 (i != j)
    M = sim_matrix.size(0)  # 100
    # 生成一个 100*100 的单位矩阵, 对角线全是 1, 然后按位取反, 对角线全是 0
    mask = ~torch.eye(M, dtype=torch.bool, device=device)  # torch.Size([100, 100])
    # torch.Size([100, 100]), torch.Size([100, 100])
    pairwise_sims = sim_matrix[mask]  # 共 M*(M-1) = 100*99 个, torch.Size([9900])

    thr_text = pairwise_sims.mean() + 0.8 * pairwise_sims.std() # tensor(0.6699)

    print(f"thr_text = {thr_text.item():.4f}")
    return thr_text


# 'stingray', ['stingray', ... ], ['shark', ... , 'anemone'], [0.0184, ... , 0.0006], clip, cuda, tensor(0.5449)
def filter_by_similarity(cls_name, in100_name_list, word_list, prob_list, model, device, thr=0.7):
    """
    Args:
        cls_name (str): 当前类别名，如 'stingray'
        word_list (List[str]): 候选单词列表，如 ['shark', 'crocodile', ...]
        model: CLIP 模型
        device: 'cuda' or 'cpu'
        thr (float): 阈值，大于这个余弦相似度的词会被剔除

    Returns:
        filtered_words (List[str]): 剔除高相似度词后的列表
    """
    # 切换为评估模式, 禁用训练阶段的特殊机制: 如 Dropout 和 BatchNorm
    model.eval()

    # 将 cls_name 和候选词组成列表
    # ['stingray', 'shark', ... , 'anemone']
    texts = [cls_name] + word_list  # len = 1 + 239
    # ['a photo of a stingray', 'a photo of a shark', ... , 'a photo of an anemone']
    prompts = [generate_prompt(text) for text in texts]  # len = 240
    tokens = clip.tokenize(prompts).to(device)  # torch.Size([240, 77])

    with torch.no_grad():
        embeddings = model.encode_text(tokens)  # torch.Size([240, 768])
        # torch.Size([240, 768]) / torch.Size([240, 1])
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)  # torch.Size([240, 768])

    # cls_name embedding 在第 0 行
    cls_emb = embeddings[0:1]  # torch.Size([1, 768])
    words_emb = embeddings[1:]  # torch.Size([239, 768])

    # 计算余弦相似度: torch.Size([239, 768]), torch.Size([768, 1]) -> torch.Size([239, 1])
    cos_sim = (words_emb @ cls_emb.T).squeeze(1)  # torch.Size([239])

    # 筛选：只保留小于阈值的词和概率
    # w, sim: shark tensor(0.6812)
    # ['crocodile', 'croc', ... , 'anemone']
    filtered_words = [w for w, sim in zip(word_list, cos_sim)
                      if sim.item() <= thr and w not in in100_name_list]  # len = 229
    # [0.0103, 0.0044, ... , 0.0006]
    filtered_probs = [p for w, p, sim in zip(word_list, prob_list, cos_sim)
                      if sim.item() <= thr and w not in in100_name_list]  # len = 229

    # ['crocodile', 'croc', ... , 'anemone'], [0.0103, 0.0044, ... , 0.0006]
    return filtered_words, filtered_probs


def get_in100_simiar_words(cls_dict, thr_text):  # len = 100, tensor(0.5449)
    """
    计算 ImageNet-100 中每个类名的 similar words
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cuda
    # 加载 OpenAI 官方的 CLIP 模型 (model) 和 对应的预处理函数 (preprocess)
    clip_model, preprocess = clip.load("ViT-L/14", device=device)

    # 下载 WordNet 词典数据
    nltk.download('wordnet')
    # 下载并加载预训练好的 Word2Vec 模型
    model = gensim.downloader.load('word2vec-google-news-300')
    # 创建一个 WordNetLemmatizer 实例, 用于词形还原
    wl = WordNetLemmatizer()

    # 定义一个 正则表达式
    pattern = '[a-z]+'  # 匹配 小写英文字母 a 到 z 一次或多次
    topn = 1000
    simiar_words_dict = {}
    # 获取 ImageNet-100 的所有类名, 并进行词形还原
    # ['stingray', 'hen', ... , 'strawberry']
    in100_name_list = [wl.lemmatize(w.lower()) for w in list(cls_dict.values())]

    for cls_id, cls_name in cls_dict.items():  # 'n01498041', 'stingray'
        # [('stingray_barb', 0.700), ('sting_ray', 0.682), ('anemone', 0.381)]
        all_similars = model.most_similar(positive=[cls_name], topn=topn)  # len = 1000
        normalized_similars_words = []
        normalized_similars_probs = []
        for similar in all_similars:  # ('shark', 0.6708775162696838)
            # 对候选词进行 小写化 + 词形还原
            normalized = wl.lemmatize(similar[0].lower())  # 'shark'
            # 用正则表达式 pattern 检查 normalized 是否符合特定模式
            # 如果匹配成功 → 返回 match 对象
            # 如果匹配失败 → 返回 None
            result = re.match(pattern, normalized)
            # 没匹配到任何内容 or 匹配到的字符串和整个单词不一样
            if result is None or result.group() != normalized:  # False
                continue
            # 只有当前单词不是原 ID 类别，并且之前没有加入过，才继续处理或加入列表
            # 'shark' != 'stingray'
            if normalized != cls_name and normalized not in normalized_similars_words:  # True
                normalized_similars_words.append(normalized)  # ['shark', 'crocodile', ... , 'anemone'], len=239
                # similar[1] ** 10: 用于锐化分布
                # 原始相似性: 0.90, 0.85, 0.70, 0.60, 差别其实 不大
                # 相似性** 10: 0.348, 0.197, 0.028, 0.006, 相似度稍低的词几乎被压没了
                normalized_similars_probs.append(similar[1] ** 10)  # [0.0184, 0.0103, ... , 0.0006], len=239

        # 'stingray', ['stingray', ... ], ['shark', ... , 'anemone'], [0.0184, ... , 0.0006], clip, cuda, tensor(0.5449)
        # ['crocodile', 'croc', ... , 'anemone'], [0.0103, 0.0044, ... , 0.0006]
        filtered_words, filtered_probs = filter_by_similarity(cls_name, in100_name_list, normalized_similars_words,
                                                              normalized_similars_probs, clip_model, device, thr_text)

        # 构建 cls_id 和 filtered_words, filtered_probs 的映射关系
        simiar_words_dict[cls_id] = {'words_list': filtered_words, 'probs_list': filtered_probs}  # len = 100

    # 保存
    with open('similar_words_in100.pkl', 'wb') as f:
        pickle.dump(simiar_words_dict, f)
    print('done.')


if __name__ == '__main__':
    # 获取 imagenet-1000 所有类名
    cls_names = get_all_cls_names()
    # 计算 两两不同类名之间相似度 的均值以获得 阈值
    thr_text = compute_pairwise_similarity_threshold(cls_names)
    # 获取 imagenet-100 的 类id 和 类名 映射
    cls_dict = get_in100_cls_mapping()
    # 获取 imagenet-100 中每个类名的 similar words
    get_in100_simiar_words(cls_dict, thr_text)
