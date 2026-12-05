from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.init as init
import torch.optim as optim
import torch.utils.data

try:
    from .console import configure_recognition_console_streams
    from .dataset import Batch_Balanced_Dataset, hierarchical_dataset
    from .model import Model
    from .ocr_defaults import get_device, load_state_dict_compat
    from .utils import Averager, CTCLabelConverter
except ImportError:  # pragma: no cover - script execution fallback
    from console import configure_recognition_console_streams
    from dataset import Batch_Balanced_Dataset, hierarchical_dataset
    from model import Model
    from ocr_defaults import get_device, load_state_dict_compat
    from utils import Averager, CTCLabelConverter


configure_recognition_console_streams()


def _experiment_dir(opt):
    if getattr(opt, "experiment_dir", None):
        return Path(opt.experiment_dir)
    return Path("saved_models") / opt.exp_name


def _normalize_stage(value):
    return None if value == "None" else value


def _prepare_options(opt):
    opt.Transformation = _normalize_stage(opt.Transformation)
    opt.SequenceModeling = _normalize_stage(opt.SequenceModeling)
    opt.Prediction = _normalize_stage(opt.Prediction)

    if isinstance(opt.select_data, str):
        opt.select_data = opt.select_data.split("-")
    if isinstance(opt.batch_ratio, str):
        opt.batch_ratio = opt.batch_ratio.split("-")

    if opt.rgb:
        opt.input_channel = 3

    experiment_dir = _experiment_dir(opt)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir


def _check_supported_options(opt):
    """The fine-tuning configuration train() implements (see OcrActiveLearningRecipe): Adadelta
    at a constant learning rate, torch CTC loss, no validation pass, the result being the
    iterate average (average_iterates_from)."""
    unsupported = {
        "adam": bool(opt.adam),
        "baiduCTC": bool(opt.baiduCTC),
        "lr_scheduler": getattr(opt, "lr_scheduler", "none") != "none",
        "validate_at_checks": bool(getattr(opt, "validate_at_checks", True)),
        "average_iterates_from": getattr(opt, "average_iterates_from", None) is None,
    }
    refused = [name for name, bad in unsupported.items() if bad]
    if refused:
        raise ValueError(f"Unsupported OCR training options: {', '.join(refused)}")


def _seed_everything(opt):
    random.seed(opt.manualSeed)
    np.random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(opt.manualSeed)

    # With online augmentation nearly every draw has a new width: benchmarking each new shape
    # costs time and can reserve large cuDNN workspaces on a shared GPU.
    cudnn.benchmark = getattr(opt, "online_augmentation", "none") == "none"
    cudnn.deterministic = True
    opt.num_gpu = torch.cuda.device_count()
    if opt.num_gpu > 1:
        print("------ Use multi-GPU setting ------")
        print("if you stuck too long time with multi-GPU setting, try to set --workers 0")
        opt.workers = opt.workers * opt.num_gpu
        # The configured batch size is used as is, whatever the number of visible
        # GPUs. (Upstream multiplied it by the GPU count here, which made the
        # effective batch size, and with it the step size the OCR recipe is
        # calibrated for at batch_size=1, depend on the host.)


def _train_mode(model, opt):
    """Switch to training mode; with opt.freeze_batchnorm, BatchNorm layers stay in
    eval mode, so their running statistics remain the parent checkpoint's."""
    model.train()
    if getattr(opt, "freeze_batchnorm", False):
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


class IterateAverage:
    """Running sum of a model's state at chosen iterations; mean() is their average.

    Floating-point tensors are averaged; integer buffers (BatchNorm's
    num_batches_tracked) are those of the latest state added.
    """

    def __init__(self):
        self.total = None
        self.count = 0

    def add(self, state_dict) -> None:
        state = {key: value.detach().clone() for key, value in state_dict.items()}
        self.total = state if self.total is None else {
            key: self.total[key] + value if value.is_floating_point() else value for key, value in state.items()
        }
        self.count += 1

    def mean(self) -> dict:
        if not self.count:
            raise ValueError("No iterate was added to the average.")
        return {key: value / self.count if value.is_floating_point() else value for key, value in self.total.items()}


def train(opt):
    """Fine-tune opt.saved_model on opt.train_data for opt.num_iter iterations and write the
    mean of the iterates at the checks after average_iterates_from * num_iter to
    iterate_average.pth in the experiment directory; returns a summary of the run."""
    _check_supported_options(opt)
    device = get_device()
    experiment_dir = _prepare_options(opt)
    _seed_everything(opt)
    shuffle_train_each_epoch = bool(getattr(opt, "shuffle_train_each_epoch", True))

    if not opt.data_filtering_off:
        print("Filtering the images containing characters which are not in opt.character")
        print("Filtering the images whose label is longer than opt.batch_max_length")

    train_dataset = Batch_Balanced_Dataset(opt)

    dataset_log_path = experiment_dir / "log_dataset.txt"
    with dataset_log_path.open("a", encoding="utf-8") as log:
        # The val split is only recorded here: there is no validation pass.
        _, valid_dataset_log = hierarchical_dataset(root=opt.valid_data, opt=opt)
        log.write(valid_dataset_log)
        print("-" * 80)
        log.write("-" * 80 + "\n")

    converter = CTCLabelConverter(opt.character)
    opt.num_class = len(converter.character)

    model = Model(opt)
    for name, param in model.named_parameters():
        try:
            if "bias" in name:
                init.constant_(param, 0.0)
            elif "weight" in name:
                init.kaiming_normal_(param)
        except Exception:
            if "weight" in name:
                param.data.fill_(1)

    model = torch.nn.DataParallel(model).to(device)
    _train_mode(model, opt)
    if opt.saved_model:
        print(f"loading pretrained model from {opt.saved_model}")
        load_state_dict_compat(model, opt.saved_model, map_location=device, strict=not opt.FT)

    criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    loss_avg = Averager()

    filtered_parameters = []
    params_num = []
    for parameter in filter(lambda item: item.requires_grad, model.parameters()):
        filtered_parameters.append(parameter)
        params_num.append(np.prod(parameter.size()))
    print("Trainable params num : ", sum(params_num))

    optimizer_name = "adadelta"
    optimizer = optim.Adadelta(filtered_parameters, lr=opt.lr, rho=opt.rho, eps=opt.eps)
    print("Optimizer:")
    print(optimizer)
    print(f"Optimizer name: {optimizer_name}")
    print(f"LR scheduler: {getattr(opt, 'lr_scheduler', 'none')}")
    print(f"Shuffle train each epoch-equivalent pass: {shuffle_train_each_epoch}")

    opt_path = experiment_dir / "opt.txt"
    with opt_path.open("a", encoding="utf-8") as opt_file:
        opt_log = "------------ Options -------------\n"
        for key, value in vars(opt).items():
            opt_log += f"{key}: {value}\n"
        opt_log += "---------------------------------------\n"
        print(opt_log)
        opt_file.write(opt_log)

    start_iter = 0
    if opt.saved_model:
        try:
            start_iter = int(Path(opt.saved_model).stem.split("_")[-1])
            print(f"continue to train, start_iter: {start_iter}")
        except Exception:
            start_iter = 0

    start_time = time.time()
    iteration = start_iter
    # The iterates at the checks (every valInterval iterations) after average_iterates_from
    # * num_iter are averaged into iterate_average.pth; the checks also log the train loss.
    average_iterates_from = opt.average_iterates_from
    iterate_average = IterateAverage()

    train_log_path = experiment_dir / "log_train.txt"
    while True:
        image_tensors, labels = train_dataset.get_batch()
        image = image_tensors.to(device)
        text, length = converter.encode(labels, batch_max_length=opt.batch_max_length)
        batch_size = image.size(0)

        preds = model(image, text)
        preds_size = torch.IntTensor([preds.size(1)] * batch_size)
        preds = preds.log_softmax(2).permute(1, 0, 2)
        cost = criterion(preds, text, preds_size, length)

        model.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        optimizer.step()

        loss_avg.add(cost)

        at_check = (iteration + 1) % opt.valInterval == 0 or iteration == 0
        if at_check:
            if iteration + 1 > float(average_iterates_from) * opt.num_iter:
                iterate_average.add(model.state_dict())
            with train_log_path.open("a", encoding="utf-8") as log:
                log.write(
                    f"[{iteration + 1}/{opt.num_iter}] Train loss: {loss_avg.val():0.5f}, "
                    f"Elapsed_time: {time.time() - start_time:0.5f}\n"
                )
            loss_avg.reset()

        if (iteration + 1) % int(1e5) == 0:
            torch.save(model.state_dict(), experiment_dir / f"iter_{iteration + 1}.pth")

        if (iteration + 1) == opt.num_iter:
            print("end the training")
            iterate_average_path = experiment_dir / "iterate_average.pth"
            torch.save(iterate_average.mean(), iterate_average_path)
            # best_* and validate_at_checks record that no validation pass ran.
            return {
                "iterate_average_path": str(iterate_average_path.resolve()),
                "averaged_iterate_count": iterate_average.count,
                "best_accuracy": -1.0,
                "best_norm_ED": -1.0,
                "last_iteration": iteration + 1,
                "experiment_dir": str(experiment_dir.resolve()),
                "best_accuracy_path": None,
                "best_norm_ED_path": None,
                "validate_at_checks": False,
                "optimizer_name": optimizer_name,
                "lr_scheduler": getattr(opt, "lr_scheduler", "none"),
                "final_lr": optimizer.param_groups[0]["lr"],
                "shuffle_train_each_epoch": shuffle_train_each_epoch,
                "train_loader_metadata": getattr(train_dataset, "train_loader_metadata", []),
                "iterator_recreation_counts": getattr(train_dataset, "iterator_recreation_counts", []),
            }

        iteration += 1
