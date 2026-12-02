import argparse
from pathlib import Path

import torch
from yacs.config import CfgNode as CN

from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from dassl.utils import collect_env_info, set_random_seed, setup_logger

# Register datasets used by CoDiP.
import datasets.caltech101
import datasets.dtd
import datasets.eurosat
import datasets.fgvc_aircraft
import datasets.food101
import datasets.imagenet
import datasets.imagenet_a
import datasets.imagenet_r
import datasets.imagenet_sketch
import datasets.imagenetv2
import datasets.oxford_flowers
import datasets.oxford_pets
import datasets.stanford_cars
import datasets.sun397
import datasets.ucf101

# Register the trainer.
import trainers.codip


def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    for key in sorted(args.__dict__):
        print("{}: {}".format(key, args.__dict__[key]))
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root
    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir
    if args.resume:
        cfg.RESUME = args.resume
    if args.seed:
        cfg.SEED = args.seed
    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains
    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains
    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms
    if args.trainer:
        cfg.TRAINER.NAME = args.trainer
    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone
    if args.head:
        cfg.MODEL.HEAD.NAME = args.head


def extend_cfg(cfg):
    cfg.TRAINER.CODIP = CN()
    cfg.TRAINER.CODIP.N_CTX = 2
    cfg.TRAINER.CODIP.CROSS_LAYER = 6
    cfg.TRAINER.CODIP.CTX_INIT = "a photo of a"
    cfg.TRAINER.CODIP.PREC = "fp16"
    cfg.TRAINER.CODIP.PROMPT_DEPTH = 9
    cfg.TRAINER.CODIP.TEACHER_NAME = "ViT-L/14"
    cfg.TRAINER.CODIP.LAMBD = 10.0
    cfg.TRAINER.CODIP.USE_DSU = True
    cfg.TRAINER.CODIP.DSU_LAYERS = [2]
    cfg.TRAINER.CODIP.DSU_P = 0.5
    cfg.TRAINER.CODIP.DSU_FACTOR = 1.0
    cfg.TRAINER.CODIP.DSU_EPS = 1e-6
    cfg.TRAINER.CODIP.DSU_NOISE_MODE = "hybrid"
    cfg.TRAINER.CODIP.DSU_RHO = 0.8
    cfg.TRAINER.CODIP.DSU_CSU_INTENSITY_MODE = "fixed"
    cfg.TRAINER.CODIP.DSU_CSU_ALPHA = 0.3
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    reset_cfg(cfg, args)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def main(args):
    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)

    setup_logger(cfg.OUTPUT_DIR)
    output = Path(cfg.OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    (output / "effective_config.yaml").write_text(cfg.dump())

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print_args(args, cfg)
    print("Collecting env info ...")
    print("** System info **\n{}\n".format(collect_env_info()))

    trainer = build_trainer(cfg)
    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)
        trainer.test()
        return

    if not args.no_train:
        trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument("--resume", type=str, default="", help="checkpoint directory")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--source-domains", type=str, nargs="+")
    parser.add_argument("--target-domains", type=str, nargs="+")
    parser.add_argument("--transforms", type=str, nargs="+")
    parser.add_argument("--config-file", type=str, default="")
    parser.add_argument("--dataset-config-file", type=str, default="")
    parser.add_argument("--trainer", type=str, default="")
    parser.add_argument("--backbone", type=str, default="")
    parser.add_argument("--head", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--model-dir", type=str, default="")
    parser.add_argument("--load-epoch", type=int)
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    main(parser.parse_args())
