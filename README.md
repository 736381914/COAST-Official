<div align="center">
    <h1>Keep the Context, Shift the Subject: Context-Grounded Counterfactual Outlier Synthesis for Out-of-Distribution Detection</h1>
    <div>
        <a href='https://scholar.google.com/citations?user=U-oCnywAAAAJ&hl=zh-CN&oi=ao' target='_blank'>Ruifan Zhang</a><sup>1,2,3</sup>
        &emsp;
        <a href='https://scholar.google.com/citations?user=Ch18_eIAAAAJ&hl=zh-CN&oi=ao' target='_blank'>Yibo Zhou</a><sup>1,2,3</sup>
        &emsp;
        <a href='' target='_blank'>Xiaokang Zhang</a><sup>1,2,3</sup>
        &emsp;
        <a href='https://scholar.google.com/citations?user=ZCoORgoAAAAJ&hl=zh-CN&oi=ao' target='_blank'>Hai-Miao Hu</a><sup>1,2,3*</sup>
    </div>
    <div>
        <sup>1</sup>Hangzhou Innovation Institute, Beihang University<br>
		<sup>2</sup>State Key Laboratory of Virtual Reality Technology and Systems, Beihang University<br>
		<sup>3</sup>School of Computer Science and Engineering, Beihang University
    </div>
    <div>
        <br>
        <p>
            <img src="https://img.shields.io/badge/AAAI-2027-blue" alt="AAAI 2027">&nbsp; <img src="https://img.shields.io/badge/ORAL-E11D3F?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGZpbGwtcnVsZT0iZXZlbm9kZCIgZD0iTTEyIDFhOCA4IDAgMSAwIDAgMTYgOCA4IDAgMSAwIDAtMTZaTTEyIDMuNmwxLjY1IDMuMzUgMy43LjU0LTIuNjggMi42MS42NCAzLjY5TDEyIDEyLjA1bC0zLjMxIDEuNzQuNjQtMy42OS0yLjY4LTIuNjEgMy43LS41NFpNNS44IDE2YTkuNSA5LjUgMCAwIDAgNS42IDIuNEw5LjUgMjNsLTIuMS0zLTMuNi42Wk0xOC4yIDE2YTkuNSA5LjUgMCAwIDEtNS42IDIuNGwxLjkgNC42IDIuMS0zIDMuNi42WiIvPjwvc3ZnPg%3D%3D" alt="ORAL">
        </p>
    </div>
    <h2>Framework Illustration</h2>
    <div style="text-align:center">
        <img src="demo_figs/Figure_Framework_Simplify.png"  width="100%" height="100%">
    </div>
    <h2>Experimental Results</h2>
    <div style="text-align:center">
        <img src="demo_figs/Figure_CIFAR_Results.png"  width="100%" height="100%">
        <img src="demo_figs/Figure_ImageNet_Results.png"  width="100%" height="100%">
    </div>
     <h2>Visualization Results</h2>
    <div style="text-align:center">
        <img src="demo_figs/Figure_OOD_Detailed_Display_Main.png"  width="100%" height="100%">
        <img src="demo_figs/Figure_OOD_Detailed_Display_Supplement.png"  width="100%" height="100%">
    </div>





---

</div>

# **COAST** 

This is the source code accompanying the paper [***Keep the Context, Shift the Subject: Context-Grounded Counterfactual Outlier Synthesis for Out-of-Distribution Detection***](https://arxiv.org/pdf/2309.13415) by Ruifan Zhang, Hai-miao Hu, Yibo Zhou, and Xiaokang Zhang


The codebase is heavily based on [Stable Diffusion](https://github.com/CompVis/stable-diffusion).


## Ads 

Check out our 
* latent-based outlier synthesis paper in IEEE TIP'26 [DOSL](https://github.com/736381914/DOSL_Official)
* Imagination-driven outlier synthesis paper in ACM MM'26 [Fantasy-OOD](https://github.com/736381914/Fantasy-OOD-Official)

## Requirements
A suitable [conda](https://conda.io/) environment named `CoastOOD` can be created and activated with:

```python
conda env create -f environment.yml
conda activate CoastOOD
```
We recommend using `environment.yml` for environment setup. Alternatively, the required Python packages can be installed from `requirements.txt`:

```
conda create -n CoastOOD python=3.10 git
conda activate CoastOOD
pip install -r requirements.txt
```

## Preliminaries

It is tested under Ubuntu Linux 22.04.4 and Python 3.10.19 environment, and requires some packages to be installed: 
* [PyTorch](https://pytorch.org/)
* [scipy](https://github.com/scipy/scipy)
* [numpy](http://www.numpy.org/)
* [sklearn](https://scikit-learn.org/stable/)

## Dataset Preparation

### 1. Dataset Preparation for Large-scale Experiment

#### In-distribution dataset

**ImageNet-100**

* Download the full ImageNet-1k dataset from the official website [here](http://www.image-net.org/challenges/LSVRC/2012/index) and place the training data and validation data in
`./datasets/imagenet/train` and  `./datasets/imagenet/val`, respectively.

* Preprocess the ImageNet-1K training data to get ImageNet-100 by running:

```
python utils_ood/generate_in100.py --source_folder xxx --target_folder xxx
```
where "--source_folder" is the address of the full ImageNet-1k dataset and "--target_folder" specifies the address of the ImageNet-100 dataset you want to store.

* Preprocess the ImageNet-1K validation data based on the image-to-class mapping provided in `utils_ood/val_category.txt`, and organize it into the ImageNet-100 format by running:

```python
python utils_ood/deal_txt.py
```

* Please refer to the dataset preparation instructions in the codebase [here](https://github.com/736381914/Fantasy-OOD-Official).

#### Out-of-distribution dataset

We have curated 4 OOD datasets from [iNaturalist](https://arxiv.org/pdf/1707.06642.pdf), [SUN](https://vision.princeton.edu/projects/2010/SUN/paper.pdf), [Places](http://places2.csail.mit.edu/PAMI_places.pdf), and [Textures](https://arxiv.org/pdf/1311.3618.pdf), and de-duplicated concepts overlapped with ImageNet-100.

For iNaturalist, SUN, and Places, we have sampled 10,000 images from the selected concepts for each dataset, which can be download via the following links:

```bash
wget http://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/iNaturalist.tar.gz
wget http://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/SUN.tar.gz
wget http://pages.cs.wisc.edu/~huangrui/imagenet_ood_dataset/Places.tar.gz
```

For Textures, we use the entire dataset, which can be downloaded from their [original website](https://www.robots.ox.ac.uk/~vgg/data/dtd/).

Please put all downloaded OOD datasets into `./datasets/large_OOD_dataset`.

### 2. Dataset Preparation for CIFAR Experiment 

#### In-distribution dataset

**CIFAR-10 and CIFAR-100**

* CIFAR-10 and CIFAR-100 are both provided by PyTorch. The data loader will automatically download them when the program is run for the first time. By default, they are expected to be stored under `datasets/CIFAR10` and `datasets/CIFAR100`, respectively.

* Preprocess CIFAR-10 to explicitly obtain the training and test splits by setting `base_path = 'datasets/CIFAR10'` in `process_cifar10.py` and running:

  ```
  python process_cifar10.py
  ```

* Preprocess CIFAR-100 to explicitly obtain the training and test splits by setting `root = 'datasets/CIFAR100'` in `process_cifar100.py` and running:

  ```
  python process_cifar100.py
  ```

#### Out-of-distribution dataset

We provide links and instructions to download each OOD dataset:

* [SVHN](http://ufldl.stanford.edu/housenumbers/test_32x32.mat): download it and place it in the folder of `datasets/small_OOD_dataset/SVHN`. Then run `python utils_ood/select_svhn_data.py` to generate test subset.
* [Textures](https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz): download it and place it in the folder of `datasets/small_OOD_dataset/dtd`.
* [Places365](http://data.csail.mit.edu/places/places365/test_256.tar): download it and place it in the folder of `datasets/small_OOD_dataset/places365/test_subset`. We randomly sample 10,000 images from the original test dataset. We provide the file names for the images that we sample in `utils_ood/places365_test_list.txt`. Place `places365_test_list.txt` in the same directory as the places365 dataset, and run `python utils_ood/select_places365_data.py` to filter the subset based on `places365_test_list.txt`.
* [LSUN-C](https://www.dropbox.com/s/fhtsw1m3qxlwj6h/LSUN.tar.gz): download it and place it in the folder of `datasets/small_OOD_dataset/LSUN`.
* [LSUN-R](https://www.dropbox.com/s/moqh2wh8696c3yl/LSUN_resize.tar.gz): download it and place it in the folder of `datasets/small_OOD_dataset/LSUN_resize`.
* [iSUN](https://www.dropbox.com/s/ssz7qxfqae0cca5/iSUN.tar.gz): download it and place it in the folder of `datasets/small_OOD_dataset/iSUN`.

For example, run the following commands in the **root** directory to download **LSUN-C**:

```python
cd datasets/small_OOD_dataset
wget https://www.dropbox.com/s/fhtsw1m3qxlwj6h/LSUN.tar.gz
tar -xvzf LSUN.tar.gz
```

### 3. Dataset Preparation for Evaluating Model Generalization

Please download [IMAGENET-A](https://github.com/hendrycks/natural-adv-examples) and [IMAGENET-V2](https://github.com/modestyachts/ImageNetV2) and process the dataset by running (you need change the address of the datasets on your own):
```python
python utils_ood/process_imagenetv2_and_a.py
```

Overall, the directory structure should be modified to match:

    └── datasets
         |
         ├── CIFAR10
         |	  ├── train
         |    └── test
         ├── CIFAR100
         |	  ├── train
         |    └── test
         ├── ImageNet_100
         |	  ├── train
         |    └── val
         ├── ImageNet_A
         |    └── imagenet-a_processed
         ├── ImageNet_V2
         |    └── imagenetv2_processed
         ├── large_OOD_dataset
         |	  |
         |    ├── iNaturalist
         |    |	   └── images
         |	  |		     ├── ...
         |    ├── dtd
         |    |    ├── images
         |    |    |    ├── ...
         |    |    ├── imdb
         |    |    └── labels
         |    |
         |    ├── Places
         |    |    └── images
         |	  |		     ├── ...
         |    └── SUN
         |         └── images
         |	  		     ├── ...
         └── small_OOD_dataset
              |
              ├── SVHN
              |	   └── test_32x32.mat
              ├── dtd
              |    ├── images
              |    |    ├── banded
              |    |    |    ├── banded_0002.jpg
              |    |    | 	 ├── ...
              |    |    ├── ...
              |    ├── imdb
              |    └── labels
              |
              ├── places365
              |    └── test_subset
              |         ├── Places365_test_00000013.jpg
              |         ├── ...
              ├── LSUN
              |    └── test
              |         ├── 0.png
              |         ├── ...
              ├── LSUN_resize
              |    └── LSUN_resize
              |         ├── 0.jpg
              |         ├── ...
              └── iSUN
                   └── iSUN_patches
                        ├── 0.jpeg
                        ├── ...

## Training

**1. Select representative ID samples as synthesis anchors**

Please execute the following in the command shell on ImageNet-100:

```python
cd cleaned_in100_coreset
python clean_data_in100.py
```

* You need change the address of the datasets on your own.

Please execute the following in the command shell on CIFAR-10:

```
cd cleaned_c10_coreset
python clean_data_c10.py
```

* You need change the address of the datasets on your own.

Please execute the following in the command shell on CIFAR-100:

```
cd cleaned_c100_coreset
python clean_data_c100.py
```

* You need change the address of the datasets on your own.

After running the script, it will generate class-wise coreset samples for each ID dataset and save them as `<class_name>.txt` files.

**2. Retrieve semantically close yet distinguishable counterfactual subjects based on ID labels**

Please execute the following in the command shell on ImageNet-100:
```python
cd similar_words_in100
python get_similar_words_in100.py
```
Please execute the following in the command shell on CIFAR-10:

```python
cd similar_words_c10
python get_similar_words_c10.py
```

Please execute the following in the command shell on CIFAR-100:

```python
cd similar_words_c100
python get_similar_words_c100.py
```
After running the script, it will generate the retrieved similar words and save them as `.pkl` files in the current directory.

**3. Extract image-specific contextual elements with the vision-language model**

Please execute the following in the command shell on ImageNet-100:
```python
cd <PROJECT_ROOT>
python extract_context_elements_in100.py
```
* You need change the address of the datasets on your own.

Please execute the following in the command shell on CIFAR-10:

```python
cd <PROJECT_ROOT>
python extract_context_elements_c10.py
```

* You need change the address of the datasets on your own.

Please execute the following in the command shell on CIFAR-100:

```python
cd <PROJECT_ROOT>
python extract_context_elements_c100.py
```

* You need change the address of the datasets on your own.

After this step, you will find the `.jsonl` files containing the extracted contextual elements in the `./texts` directory.

**4.1. Synthesize context-grounded counterfactual outlier images**

Please execute the following in the command shell on ImageNet-100:

```python
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python generate_near_ood_sample_subject_in100.py \
    --device cuda \
    --batch-size 2 \
    --data-dir datasets/ImageNet_100/ \
    --save-dir ood_generated_samples/near_energy_in100 \
    --context-dir texts/matched_info_in100.jsonl \
	--similar_words-dir similar_words_in100/similar_words_in100.pkl \
    --strength 0.6 \
    --num_inference_steps 20 \
    --iter 3 \
    --method energy \
    --lr 10
```
* `--data-dir` denotes the path to the ImageNet-100 dataset.
* `--save-dir` denotes the directory where the generated outlier images will be saved.
* `--context-dir` denotes the path to the `.jsonl` files containing the contextual elements extracted in Step 3.
* `--similar_words-dir` denotes the path to the `.pkl` files containing the similar words retrieved in Step 2.
* `--strength` denotes the inpainting strength of Stable Diffusion, which controls the degree of modification applied to the input image.
* `--num_inference_steps` specifies the number of denoising timesteps used during the inpainting process.
* `--iter` controls the number of iterative inpainting rounds for synthesizing outlier images.
* `--method` specifies the scoring method used in the synthesis objective, where `energy` denotes the energy score.
* `--lr` sets the optimization scale, corresponding to `l · λ = 10` in our setting.

Please execute the following in the command shell on CIFAR-10:

```
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python generate_near_ood_sample_subject_c10.py \
    --device cuda \
    --batch-size 2 \
    --data-dir datasets/CIFAR10/ \
    --save-dir ood_generated_samples/near_energy_c10 \
    --context-dir texts/matched_info_c10.jsonl \
	--similar_words-dir similar_words_c10/similar_words_c10.pkl \
    --strength 0.6 \
    --num_inference_steps 20 \
    --iter 3 \
    --method energy \
    --lr 10
```

Please execute the following in the command shell on CIFAR-100:

```
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python generate_near_ood_sample_subject_c100.py \
    --device cuda \
    --batch-size 2 \
    --data-dir datasets/CIFAR100/ \
    --save-dir ood_generated_samples/near_energy_c100 \
    --context-dir texts/matched_info_c100.jsonl \
	--similar_words-dir similar_words_c100/similar_words_c100.pkl \
    --strength 0.6 \
    --num_inference_steps 20 \
    --iter 3 \
    --method energy \
    --lr 10
```

**4.2. Synthesize context-grounded inlier images with COAST-ID**

Please execute the following in the command shell on ImageNet-100:

```
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python generate_near_id_sample_subject_in100.py \
    --device cuda \
    --batch-size 2 \
    --data-dir datasets/ImageNet_100/ \
    --save-dir id_generated_samples/near_energy_in100 \
    --context-dir texts/matched_info_in100.jsonl \
	--similar_words-dir similar_words_in100/similar_words_in100.pkl \
    --strength 0.6 \
    --num_inference_steps 20 \
    --iter 3 \
    --method energy \
    --lr 10
```

* Note that `--similar_words-dir` is not used here.

**5.1. Training with generated outlier images**

Please execute the following in the command shell for OOD detection on ImageNet-100:
```python
cd <PROJECT_ROOT>
python train_ood_det_in100.py --my_info near_energy_in100 --load xxx
```
* `--my_info` denotes the folder name of the generated outlier datasets from Step 4.1.

* Note that in order to save time, we use a [pretrained model](https://drive.google.com/file/d/10wJhuIhTZVhqpJB9yPT8MdVoLjaB3Hyu/view?usp=sharing) for initialization, which is trained using the cross-entropy loss. Use `--load` to specify this checkpoint.

Please execute the following in the command shell for OOD detection on CIFAR-10:

```python
cd <PROJECT_ROOT>
python train_ood_det_cifar10.py --my_info near_energy_c10 --oe_batch_size 64 --energy_weight 1.0
```

Please execute the following in the command shell for OOD detection on CIFAR-100:
```python
cd <PROJECT_ROOT>
python train_ood_det_cifar100.py --my_info near_energy_c100
```
* Here, the models for CIFAR-10/CIFAR-100 are trained from scratch.

Pretrained models: [ImageNet-100](), [CIFAR-10]() and [CIFAR-100]().

**5.2. Training with generated inlier images**

Please execute the following in the command shell for generalization on ImageNet-100:
```python
cd <PROJECT_ROOT>
python train_gene_in100.py --my_info near_energy_in100 --load xxx
```
* `--my_info` denotes the folder name of the generated inlier datasets from Step 4.2.
* Note that in order to save time, we use a [pretrained model](https://drive.google.com/file/d/10wJhuIhTZVhqpJB9yPT8MdVoLjaB3Hyu/view?usp=sharing) for initialization, which is trained using the cross-entropy loss. Use `--load` to specify this checkpoint.

Pretrained models: [ImageNet-100]().

## Test-time OOD detection

Please execute the following in the command shell with ImageNet-100 as in-distribution:
```python
cd <PROJECT_ROOT>
python test_ood_in100.py --load xxx
```
* `--load` specifies the address of the saved models.  

Please execute the following in the command shell with CIFAR-10 as in-distribution:

```python
cd <PROJECT_ROOT>
python test_ood_cifar10.py --load xxx
```

Please execute the following in the command shell with CIFAR-100 as in-distribution:
```python
cd <PROJECT_ROOT>
python test_ood_cifar100.py --load xxx
```
## Test-time ID generalization
Please execute the following in the command shell with ImageNet-100:
```python
cd <PROJECT_ROOT>
python test_ood_in100_robustness.py --load xxx
```

* `--load` specifies the address of the saved models.  




## Citation ##
If you found any part of this code is useful in your research, please consider citing our paper:

```
@inproceedings{zhang2027keep,
  title={Keep the Context, Shift the Subject: Context-Grounded Counterfactual Outlier Synthesis for Out-of-Distribution Detection},
  author={Zhang, Ruifan and Hu, Hai-miao and Zhou, Yibo and Zhang, Xiaokang},
  booktitle={},
  year={2027}
}
```
