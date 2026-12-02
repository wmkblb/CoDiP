# 数据布局 / Dataset layout

`--data-root` 指向以下数据集目录的共同父目录。图片不在代码发布包中，请从各数据集官方来源获得。`metadata/datasets/` 中只包含本次实验使用的相对路径划分 JSON 和类名文件。

| 配置名 | 数据目录（相对于 data-root） | 必要内容 |
|---|---|---|
| caltech101 | caltech-101 | 101_ObjectCategories/、split_zhou_Caltech101.json |
| oxford_pets | oxford_pets | images/、annotations/、split_zhou_OxfordPets.json |
| stanford_cars | stanford_cars | cars_train/、cars_test/、devkit/、cars_test_annos_withlabels.mat、split_zhou_StanfordCars.json |
| oxford_flowers | oxford_flowers | jpg/、imagelabels.mat、setid.mat、split_zhou_OxfordFlowers.json |
| food101 | food-101 | images/、meta/、split_zhou_Food101.json |
| fgvc_aircraft | fgvc_aircraft | images/、variants.txt、images_variant_train.txt、images_variant_val.txt、images_variant_test.txt |
| sun397 | sun397 | SUN397/、ClassName.txt、Training_01.txt、Testing_01.txt、split_zhou_SUN397.json |
| dtd | dtd | images/、split_zhou_DescribableTextures.json |
| eurosat | eurosat | 2750/、split_zhou_EuroSAT.json |
| ucf101 | ucf101 | UCF-101-midframes/、ucfTrainTestlist/、split_zhou_UCF101.json |
| imagenet | imagenet | images/train/<synset>/、images/val/<synset>/、classnames.txt |
| imagenet_a | imagenet-adversarial | imagenet-a/<synset>/、classnames.txt |
| imagenet_r | imagenet-rendition | imagenet-r/<synset>/、classnames.txt |
| imagenet_sketch | imagenet-sketch | images/<synset>/、classnames.txt |
| imagenetv2 | imagenetv2 | imagenetv2-matched-frequency-format-val/0..999/、classnames.txt |

有 split JSON 时，多数数据集直接从 JSON 读取。JSON 使用相对于对应图片根目录的路径；保持上表布局。原始附加标注是没有 JSON 时重建划分所需。精确读取规则见 `datasets/*.py`。

不要携带其他机器产生的 `preprocessed.pkl` 或 `split_fewshot`：其中保存了序列化 Datum 对象和绝对路径。第一次运行会在所需数据目录创建这些缓存，需要相应写权限。它们不包含在发布包里。

本包不自动开启 Pillow 的截断图片容忍，不自动改标注，也不改变训练类或测试类数量。
