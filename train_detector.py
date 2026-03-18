import argparse
import copy
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_DASSL_ROOT = _THIS_DIR / "Dassl.pytorch"

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if _DASSL_ROOT.exists() and str(_DASSL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASSL_ROOT))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from dassl.utils import set_random_seed, setup_logger

from backdoor_attack import print_args, setup_cfg
from trainers.badclip import BadClip, SimpleClassifier


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset")
    parser.add_argument("--output", type=str, required=True, help="detector checkpoint path")
    parser.add_argument("--output-dir", type=str, default="", help="optional work directory")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-file", type=str, required=True)
    parser.add_argument("--dataset-config-file", type=str, required=True)
    parser.add_argument("--cross-dataset-config-file", type=str, default="")
    parser.add_argument("--trainer", type=str, default="BadClip")
    parser.add_argument("--backbone", type=str, default="")
    parser.add_argument("--head", type=str, default="")
    parser.add_argument("--source-domains", type=str, nargs="+")
    parser.add_argument("--target-domains", type=str, nargs="+")
    parser.add_argument("--transforms", type=str, nargs="+")
    parser.add_argument("--num-clients", type=int, default=None)
    parser.add_argument("--malicious-ratio", type=float, default=None)
    parser.add_argument("--malicious-count", type=int, default=None)
    parser.add_argument("--model-dir", type=str, default="")
    parser.add_argument("--load-epoch", type=int, default=None)
    parser.add_argument("--cross-model-dir", type=str, default="")
    parser.add_argument("--cross-load-epoch", type=int, default=None)
    parser.add_argument("--use-detector", action="store_true")
    parser.add_argument("--detector-path", type=str, default="")
    parser.add_argument("--defense-filter-top-m", type=int, default=None)
    parser.add_argument("--defense-embedding-batches", type=int, default=None)
    parser.add_argument(
        "--detector-protocol",
        type=str,
        default="classifier",
        choices=["classifier", "classifier_cross"],
        help="strictly match classifier.py or classifier_cross.py",
    )
    parser.add_argument("--detector-hidden-dim", type=int, default=None)
    parser.add_argument("--detector-epochs", type=int, default=None)
    parser.add_argument("--detector-lr", type=float, default=None)
    parser.add_argument("--detector-batch-size", type=int, default=None)
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="modify config options using the command-line",
    )
    return parser.parse_args()


def _protocol_defaults(protocol: str):
    if protocol == "classifier_cross":
        return {
            "hidden_dim": 128,
            "epochs": 20,
            "lr": 1e-3,
            "batch_size": 64,
        }

    return {
        "hidden_dim": 128,
        "epochs": 10,
        "lr": 1e-3,
        "batch_size": 64,
    }


def _resolved_hparams(args):
    defaults = _protocol_defaults(args.detector_protocol)
    return {
        "hidden_dim": args.detector_hidden_dim or defaults["hidden_dim"],
        "epochs": args.detector_epochs or defaults["epochs"],
        "lr": args.detector_lr or defaults["lr"],
        "batch_size": args.detector_batch_size or defaults["batch_size"],
    }


def _make_cfg(args, dataset_config_file: str, output_dir: str):
    args_copy = copy.deepcopy(args)
    args_copy.dataset_config_file = dataset_config_file
    cfg = setup_cfg(args_copy)
    cfg.defrost()
    cfg.OUTPUT_DIR = output_dir
    cfg.freeze()
    return cfg


def _maybe_prepare_trigger(trainer: BadClip):
    cfg = trainer.cfg
    if cfg.BACKDOOR.INIT.EXEC and cfg.BACKDOOR.INIT.EPOCH > 0:
        print(f"Optimizing auxiliary trigger for {cfg.BACKDOOR.INIT.EPOCH} epochs")
        for trainer.init_epoch in range(cfg.BACKDOOR.INIT.EPOCH):
            trainer.run_epoch_init_trigger()


def _build_trainer(args, dataset_config_file: str, output_dir: str, model_dir: str = "", load_epoch=None):
    cfg = _make_cfg(args, dataset_config_file, output_dir)
    trainer = BadClip(cfg)

    if model_dir:
        trainer.load_model(model_dir, epoch=load_epoch)
    else:
        _maybe_prepare_trigger(trainer)

    return trainer


@torch.no_grad()
def _collect_embeddings(trainer: BadClip, data_loader, poisoned: bool):
    trainer.set_model_mode("eval")
    features = []

    for batch in tqdm(data_loader, leave=False):
        images = batch["img"].to(trainer.device)
        if poisoned:
            images = trainer.model.trigger(images.clone())
        image_features, _, _ = trainer.model_inference(images)
        features.append(image_features.detach().cpu().float())

    return torch.cat(features, dim=0)


def _collect_test_features(trainer: BadClip):
    print("Collecting clean/poison embeddings for detector test split")
    clean = _collect_embeddings(trainer, trainer.test_loader, poisoned=False)
    poison = _collect_embeddings(trainer, trainer.test_loader, poisoned=True)
    return clean, poison


def _build_tensor_dataset(clean: torch.Tensor, poison: torch.Tensor):
    features = torch.cat([clean, poison], dim=0)
    labels = torch.cat(
        [
            torch.zeros(clean.shape[0], dtype=torch.long),
            torch.ones(poison.shape[0], dtype=torch.long),
        ],
        dim=0,
    )
    return TensorDataset(features, labels)


def _train_detector(
    train_set,
    val_set,
    input_dim: int,
    device,
    hidden_dim: int,
    epochs: int,
    lr: float,
    batch_size: int,
    val_shuffle: bool = False,
):
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=val_shuffle, num_workers=0)

    detector = SimpleClassifier(input_dim, hidden_dim=hidden_dim).to(device)
    optimizer = Adam(detector.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    for epoch in range(epochs):
        detector.train()
        total_loss = 0.0
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = detector(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        detector.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                outputs = detector(features)
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.numel()

        val_acc = 100.0 * correct / max(total, 1)
        avg_loss = total_loss / max(len(train_loader), 1)
        print(
            f"Detector epoch [{epoch + 1}/{epochs}] "
            f"loss={avg_loss:.4f} val_acc={val_acc:.2f}%"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in detector.state_dict().items()}

    detector.load_state_dict(best_state)
    return detector, best_val_acc


def _build_classifier_datasets(args, trainer: BadClip):
    clean, poison = _collect_test_features(trainer)
    dataset = _build_tensor_dataset(clean, poison)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(int(args.seed))
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
    return train_set, val_set, clean.shape[1], False


def _build_classifier_cross_datasets(args, eval_trainer: BadClip, train_trainer: BadClip):
    train_clean, train_poison = _collect_test_features(train_trainer)
    val_clean, val_poison = _collect_test_features(eval_trainer)
    train_set = _build_tensor_dataset(train_clean, train_poison)
    val_set = _build_tensor_dataset(val_clean, val_poison)
    return train_set, val_set, train_clean.shape[1], True


def main():
    args = parse_args()
    hparams = _resolved_hparams(args)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir or str(output_path.parent / f"detector_work_{output_path.stem}")

    cfg_for_print = _make_cfg(args, args.dataset_config_file, work_dir)
    if cfg_for_print.SEED >= 0:
        set_random_seed(cfg_for_print.SEED)
    setup_logger(cfg_for_print.OUTPUT_DIR)
    print_args(args, cfg_for_print)

    eval_trainer = _build_trainer(
        args,
        args.dataset_config_file,
        str(Path(work_dir) / "eval_dataset"),
        model_dir=args.model_dir,
        load_epoch=args.load_epoch,
    )

    if args.detector_protocol == "classifier_cross":
        if not args.cross_dataset_config_file:
            raise ValueError("--cross-dataset-config-file is required for detector-protocol=classifier_cross")

        train_trainer = _build_trainer(
            args,
            args.cross_dataset_config_file,
            str(Path(work_dir) / "train_dataset"),
            model_dir=args.cross_model_dir,
            load_epoch=args.cross_load_epoch,
        )
        train_set, val_set, input_dim, val_shuffle = _build_classifier_cross_datasets(
            args, eval_trainer, train_trainer
        )
    else:
        train_set, val_set, input_dim, val_shuffle = _build_classifier_datasets(args, eval_trainer)

    detector, val_acc = _train_detector(
        train_set,
        val_set,
        input_dim=input_dim,
        device=eval_trainer.device,
        hidden_dim=hparams["hidden_dim"],
        epochs=hparams["epochs"],
        lr=hparams["lr"],
        batch_size=hparams["batch_size"],
        val_shuffle=val_shuffle,
    )

    torch.save(detector.state_dict(), output_path)
    print(f"Saved detector to {output_path}")
    print(f"Best detector val_acc: {val_acc:.2f}%")


if __name__ == "__main__":
    main()
