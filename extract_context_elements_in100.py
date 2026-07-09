import torch
from transformers import pipeline
import os, json
from PIL import Image

def get_class_mapping(txt_file):
    result = {}
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()  # 按空格切分
            if len(parts) < 4:
                continue
            key = parts[1]  # n01882714
            value = " ".join(parts[2:])  # 考拉, koala, koala bear, kangaroo bear, native bear, Phascolarctos cinereus
            result[key] = value
    result = dict(sorted(result.items(), key=lambda x: x[0]))

    print(result)

    return result


def extract_context_ele(root_dir, cls_map):
    cleaned_dir = "cleaned_in100_coreset"
    output_path = "./texts/matched_info_in100.jsonl"
    pipe = pipeline("image-text-to-text", model="Qwen/Qwen2.5-VL-7B-Instruct", device_map="auto", batch_size=1)

    with open(output_path, "w", encoding="utf-8") as fout:
        for file in sorted(os.listdir(cleaned_dir)):  # n01498041.txt
            if file.endswith(".txt"):
                class_id = file[:-4]  # n01498041
                txt_path = os.path.join(cleaned_dir, file)  # cleaned_in100/n01498041.txt
                with open(txt_path, 'r') as f:  # cleaned/n01498041.txt
                    lines = f.readlines()
                    for line in lines:  # n01498041_7872.JPEG\n
                        img_name = line.strip()  # n01498041_7872.JPEG
                        # 拼接完整路径：root_dir / class_id / img_name
                        # /home/zrf/datasets/ImageNet_100/train/n01498041/n01498041_7872.JPEG
                        img_path = os.path.join(root_dir, class_id, img_name)
                        class_name = cls_map[class_id]  # 鱼, stingray
                        MAX_SIZE = 512
                        factor = 28
                        img = Image.open(img_path).convert("RGB")
                        img.thumbnail((MAX_SIZE, MAX_SIZE), Image.LANCZOS)
                        w, h = img.size
                        m = min(w, h)
                        if m < factor:
                            s = factor / m
                            img = img.resize((int(round(w * s)), int(round(h * s))), Image.LANCZOS)

                        messages = [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "url": img},
                                    {"type": "text",
                                     "text": "What else is present in the image besides the " + class_name +
                                             "? Answer with only several context elements. "
                                             "For example, if I give you an image of a bird flying in the sky, "
                                             "and the subject is 'bird', you should respond with only: 'sky', 'clouds'. "
                                             "Do not include the subject itself in the answer."}
                                ]
                            },
                        ]

                        res = pipe(text=messages)
                        answer = res[0]['generated_text'][1]['content']  # sand, shells, rocks, water
                        # train/n01498041/n01498041_7872.JPEG
                        image_path = os.path.join("train", class_id, img_name)
                        print(image_path, answer)

                        # 直接写文件，避免积累到data_list
                        fout.write(json.dumps({image_path: answer}, ensure_ascii=False) + "\n")


if __name__ == '__main__':
    txt_file = './texts/ind_name_in100.txt'
    cls_map = get_class_mapping(txt_file)

    root_dir = '/home/zrf/datasets/ImageNet_100/train'
    extract_context_ele(root_dir, cls_map)