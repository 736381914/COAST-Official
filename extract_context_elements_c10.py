import torch
from transformers import pipeline
import os, json
from PIL import Image


def extract_context_ele(root_dir):
    cleaned_dir = "cleaned_c10_coreset"
    output_path = "./texts/matched_info_c10.jsonl"
    pipe = pipeline("image-text-to-text", model="Qwen/Qwen2.5-VL-7B-Instruct", device_map="auto", batch_size=1)

    with open(output_path, "w", encoding="utf-8") as fout:
        for file in sorted(os.listdir(cleaned_dir)):  # airplane.txt
            if file.endswith(".txt"):
                class_name = file[:-4]  # airplane
                txt_path = os.path.join(cleaned_dir, file)  # cleaned_c10/airplane.txt
                with open(txt_path, 'r') as f:  # cleaned_c100/apple.txt
                    lines = f.readlines()
                    for line in lines:  # airplane_500.jpeg\n
                        img_name = line.strip()  # airplane_500.jpeg
                        # 拼接完整路径：root_dir / class_name / img_name
                        # /home/zrf/datasets/CIFAR10/train/airplane/airplane_500.jpeg
                        img_path = os.path.join(root_dir, class_name, img_name)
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
                                             "? Answer with only several context elements, and do NOT include the subject itself anywhere. "
                                             "For example, if I give you an image of a bird flying in the sky, "
                                             "and the subject is 'bird', you should respond with only: 'sky', 'clouds'."}
                                ]
                            },
                        ]

                        res = pipe(text=messages)
                        answer = res[0]['generated_text'][1]['content']  # background
                        # train/airplane/airplane_500.jpeg
                        image_path = os.path.join("train", class_name, img_name)
                        print(image_path, answer)

                        # 直接写文件，避免积累到data_list
                        fout.write(json.dumps({image_path: answer}, ensure_ascii=False) + "\n")


if __name__ == '__main__':
    root_dir = '/home/zrf/datasets/CIFAR10/train'
    extract_context_ele(root_dir)