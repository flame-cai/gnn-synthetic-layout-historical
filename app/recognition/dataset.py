import os
import sys
import re
import six
import math
import random
import lmdb
import torch
from pathlib import Path

from natsort import natsorted
from PIL import Image
import numpy as np
from torch.utils.data import Dataset, ConcatDataset, Subset
# from torch._utils import _accumulate
from itertools import accumulate as _accumulate
import torchvision.transforms as transforms

try:  # the ground truth writes ॥, the model's alphabet has only । (recognition/text_alphabet.py)
    from .text_alphabet import to_model_alphabet
except ImportError:  # pragma: no cover - script execution fallback
    from text_alphabet import to_model_alphabet


SUPPORTED_WIDTH_POLICIES = {"global_2000_pad", "batch_max_pad"}
MIN_CTC_PADDED_WIDTH = 32
# Online augmentation of training line crops (opt.online_augmentation), applied per draw.
SUPPORTED_ONLINE_AUGMENTATIONS = {"none", "random_affine", "random_affine_warp"}


def compute_resized_width(image_or_size, imgH, imgW):
    if hasattr(image_or_size, "size"):
        width, height = image_or_size.size
    else:
        width, height = image_or_size

    if height <= 0:
        return max(1, imgW)

    ratio = width / float(height)
    return max(1, min(imgW, math.ceil(imgH * ratio)))


def build_resize_metadata(image_or_size, imgH, imgW, padded_width):
    if hasattr(image_or_size, "size"):
        width, height = image_or_size.size
    else:
        width, height = image_or_size

    resized_width = compute_resized_width((width, height), imgH, imgW)
    pad_fraction = 0.0
    if padded_width > 0:
        pad_fraction = max(padded_width - resized_width, 0) / float(padded_width)

    return {
        "original_width": int(width),
        "original_height": int(height),
        "resized_width": int(resized_width),
        "padded_width": int(padded_width),
        "pad_fraction": float(pad_fraction),
    }


class Batch_Balanced_Dataset(object):

    def __init__(self, opt):
        """
        Modulate the data ratio in the batch.
        For example, when select_data is "MJ-ST" and batch_ratio is "0.5-0.5",
        the 50% of the batch is filled with MJ and the other 50% of the batch is filled with ST.
        """
        experiment_dir = Path(getattr(opt, 'experiment_dir', Path('saved_models') / opt.exp_name))
        experiment_dir.mkdir(parents=True, exist_ok=True)
        log = open(experiment_dir / 'log_dataset.txt', 'a', encoding='utf-8')
        dashed_line = '-' * 80
        print(dashed_line)
        log.write(dashed_line + '\n')
        print(f'dataset_root: {opt.train_data}\nopt.select_data: {opt.select_data}\nopt.batch_ratio: {opt.batch_ratio}')
        log.write(f'dataset_root: {opt.train_data}\nopt.select_data: {opt.select_data}\nopt.batch_ratio: {opt.batch_ratio}\n')
        assert len(opt.select_data) == len(opt.batch_ratio)
        
        online_augmentation = getattr(opt, "online_augmentation", "none")
        if online_augmentation not in SUPPORTED_ONLINE_AUGMENTATIONS:
            raise ValueError(f"Unsupported online augmentation: {online_augmentation}")
        _AlignCollate = AlignCollate(
            imgH=opt.imgH,
            imgW=opt.imgW,
            keep_ratio_with_pad=opt.PAD,
            width_policy=getattr(opt, "width_policy", "global_2000_pad"),
            augment=(RandomLineAffine(seed=int(getattr(opt, "manualSeed", 1111)), warp=online_augmentation == "random_affine_warp")
                     if online_augmentation != "none" else None),
        )
        self.shuffle_train_each_epoch = bool(getattr(opt, "shuffle_train_each_epoch", True))
        self.data_loader_list = []
        self.dataloader_iter_list = []
        self.train_loader_generators = []
        self.train_loader_metadata = []
        self.iterator_recreation_counts = []
        batch_size_list = []
        Total_batch_size = 0
        for selected_d, batch_ratio_d in zip(opt.select_data, opt.batch_ratio):
            _batch_size = max(round(opt.batch_size * float(batch_ratio_d)), 1)
            print(dashed_line)
            log.write(dashed_line + '\n')
            _dataset, _dataset_log = hierarchical_dataset(root=opt.train_data, opt=opt, select_data=[selected_d])
            total_number_dataset = len(_dataset)
            log.write(_dataset_log)

            """
            The total number of data can be modified with opt.total_data_usage_ratio.
            ex) opt.total_data_usage_ratio = 1 indicates 100% usage, and 0.2 indicates 20% usage.
            See 4.2 section in our paper.
            """
            number_dataset = int(total_number_dataset * float(opt.total_data_usage_ratio))
            dataset_split = [number_dataset, total_number_dataset - number_dataset]
            indices = range(total_number_dataset)
            _dataset, _ = [Subset(_dataset, indices[offset - length:offset])
                           for offset, length in zip(_accumulate(dataset_split), dataset_split)]
            selected_d_log = f'num total samples of {selected_d}: {total_number_dataset} x {opt.total_data_usage_ratio} (total_data_usage_ratio) = {len(_dataset)}\n'
            selected_d_log += f'num samples of {selected_d} per batch: {opt.batch_size} x {float(batch_ratio_d)} (batch_ratio) = {_batch_size}'
            print(selected_d_log)
            log.write(selected_d_log + '\n')
            batch_size_list.append(str(_batch_size))
            Total_batch_size += _batch_size
            generator_seed = int(getattr(opt, "manualSeed", 1111)) + len(self.data_loader_list)
            generator = torch.Generator()
            generator.manual_seed(generator_seed)

            _data_loader = torch.utils.data.DataLoader(
                _dataset, batch_size=_batch_size,
                shuffle=self.shuffle_train_each_epoch,
                num_workers=int(opt.workers),
                collate_fn=_AlignCollate,
                pin_memory=True,
                generator=generator)
            self.data_loader_list.append(_data_loader)
            self.train_loader_generators.append(generator)
            self.train_loader_metadata.append(
                {
                    "selected_data": selected_d,
                    "shuffle": self.shuffle_train_each_epoch,
                    "generator_seed": generator_seed,
                    "batch_size": int(_batch_size),
                }
            )
            self.iterator_recreation_counts.append(0)
            self.dataloader_iter_list.append(iter(_data_loader))

        Total_batch_size_log = f'{dashed_line}\n'
        batch_size_sum = '+'.join(batch_size_list)
        Total_batch_size_log += f'Total_batch_size: {batch_size_sum} = {Total_batch_size}\n'
        Total_batch_size_log += f'{dashed_line}'
        opt.batch_size = Total_batch_size

        print(Total_batch_size_log)
        log.write(Total_batch_size_log + '\n')
        log.close()

    def get_batch(self):
        balanced_batch_images = []
        balanced_batch_texts = []

        for i, data_loader_iter in enumerate(self.dataloader_iter_list):
            try:
                image, text = next(data_loader_iter)
                balanced_batch_images.append(image)
                balanced_batch_texts += text
            except StopIteration:
                self.iterator_recreation_counts[i] += 1
                self.dataloader_iter_list[i] = iter(self.data_loader_list[i])
                image, text = next(self.dataloader_iter_list[i])
                balanced_batch_images.append(image)
                balanced_batch_texts += text
            except ValueError:
                pass

        balanced_batch_images = torch.cat(balanced_batch_images, 0)

        return balanced_batch_images, balanced_batch_texts


def hierarchical_dataset(root, opt, select_data='/'):
    """ select_data='/' contains all sub-directory of root directory """
    if isinstance(select_data, str):
        select_data = [select_data]
    dataset_list = []
    dataset_log = f'dataset_root:    {root}\t dataset: {select_data[0]}'
    print(dataset_log)
    dataset_log += '\n'

    for dirpath, dirnames, filenames in os.walk(root+'/'):
        
        if not dirnames:
            select_flag = False
            dirpath_normalized = dirpath.replace('\\', '/')
            for selected_d in select_data:
                selected_normalized = selected_d.replace('\\', '/')
                if selected_normalized == '/' or selected_normalized in dirpath_normalized:
                    select_flag = True
                    break

            if select_flag:
                dataset = LmdbDataset(dirpath, opt)
                sub_dataset_log = f'sub-directory:\t/{os.path.relpath(dirpath, root)}\t num samples: {len(dataset)}'
                print(sub_dataset_log)
                dataset_log += f'{sub_dataset_log}\n'
                dataset_list.append(dataset)
    
    concatenated_dataset = ConcatDataset(dataset_list)

    return concatenated_dataset, dataset_log


class LmdbDataset(Dataset):

    def __init__(self, root, opt):

        self.root = root
        self.opt = opt
        self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
        if not self.env:
            print('cannot create lmdb from %s' % (root))
            sys.exit(0)

        with self.env.begin(write=False) as txn:
            nSamples = int(txn.get('num-samples'.encode()))
            self.nSamples = nSamples

            if self.opt.data_filtering_off:
                # for fast check or benchmark evaluation with no filtering
                self.filtered_index_list = [index + 1 for index in range(self.nSamples)]
            else:
                """ Filtering part
                If you want to evaluate IC15-2077 & CUTE datasets which have special character labels,
                use --data_filtering_off and only evaluate on alphabets and digits.
                see https://github.com/clovaai/deep-text-recognition-benchmark/blob/6593928855fb7abb999a99f428b3e4477d4ae356/dataset.py#L190-L192

                And if you want to evaluate them with the model trained with --sensitive option,
                use --sensitive and --data_filtering_off,
                see https://github.com/clovaai/deep-text-recognition-benchmark/blob/dff844874dbe9e0ec8c5a52a7bd08c7f20afe704/test.py#L137-L144
                """
                self.filtered_index_list = []
                for index in range(self.nSamples):
                    index += 1  # lmdb starts with 1
                    label_key = 'label-%09d'.encode() % index
                    label = to_model_alphabet(txn.get(label_key).decode('utf-8'))

                    if len(label) > self.opt.batch_max_length:
                        # print(f'The length of the label is longer than max_length: length
                        # {len(label)}, {label} in dataset {self.root}')
                        continue

                    # By default, images containing characters which are not in opt.character are filtered.
                    # You can add [UNK] token to `opt.character` in utils.py instead of this filtering.
                    out_of_char = f'[^{self.opt.character}]'
                    if re.search(out_of_char, label.lower()):
                        continue

                    self.filtered_index_list.append(index)

                self.nSamples = len(self.filtered_index_list)

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'
        index = self.filtered_index_list[index]

        with self.env.begin(write=False) as txn:
            label_key = 'label-%09d'.encode() % index
            label = to_model_alphabet(txn.get(label_key).decode('utf-8'))
            img_key = 'image-%09d'.encode() % index
            imgbuf = txn.get(img_key)

            buf = six.BytesIO()
            buf.write(imgbuf)
            buf.seek(0)
            try:
                if self.opt.rgb:
                    img = Image.open(buf).convert('RGB')  # for color image
                else:
                    img = Image.open(buf).convert('L')

            except IOError:
                print(f'Corrupted image for {index}')
                # make dummy image and dummy label for corrupted image.
                if self.opt.rgb:
                    img = Image.new('RGB', (self.opt.imgW, self.opt.imgH))
                else:
                    img = Image.new('L', (self.opt.imgW, self.opt.imgH))
                label = '[dummy_label]'

            if not self.opt.sensitive:
                label = label.lower()

            # We only train and evaluate on alphanumerics (or pre-defined character set in train.py)
            out_of_char = f'[^{self.opt.character}]'
            label = re.sub(out_of_char, '', label)

        return (img, label)


class RawDataset(Dataset):

    def __init__(self, root, opt):
        self.opt = opt
        self.image_path_list = []
        for dirpath, dirnames, filenames in os.walk(root):
            for name in filenames:
                _, ext = os.path.splitext(name)
                ext = ext.lower()
                if ext == '.jpg' or ext == '.jpeg' or ext == '.png':
                    self.image_path_list.append(os.path.join(dirpath, name))

        self.image_path_list = natsorted(self.image_path_list)
        self.nSamples = len(self.image_path_list)

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):

        try:
            if self.opt.rgb:
                img = Image.open(self.image_path_list[index]).convert('RGB')  # for color image
            else:
                img = Image.open(self.image_path_list[index]).convert('L')

        except IOError:
            print(f'Corrupted image for {index}')
            # make dummy image and dummy label for corrupted image.
            if self.opt.rgb:
                img = Image.new('RGB', (self.opt.imgW, self.opt.imgH))
            else:
                img = Image.new('L', (self.opt.imgW, self.opt.imgH))

        return (img, self.image_path_list[index])


class ResizeNormalize(object):

    def __init__(self, size, interpolation=Image.BICUBIC):
        self.size = size
        self.interpolation = interpolation
        self.toTensor = transforms.ToTensor()

    def __call__(self, img):
        img = img.resize(self.size, self.interpolation)
        img = self.toTensor(img)
        img.sub_(0.5).div_(0.5)
        return img


class NormalizePAD(object):

    def __init__(self, max_size, PAD_type='right'):
        self.toTensor = transforms.ToTensor()
        self.max_size = max_size
        self.max_width_half = math.floor(max_size[2] / 2)
        self.PAD_type = PAD_type

    def __call__(self, img):
        img = self.toTensor(img)
        img.sub_(0.5).div_(0.5)
        c, h, w = img.size()
        Pad_img = torch.FloatTensor(*self.max_size).fill_(0)
        Pad_img[:, :, :w] = img  # right pad
        if self.max_size[2] != w:  # add border Pad
            Pad_img[:, :, w:] = img[:, :, w - 1].unsqueeze(2).expand(c, h, self.max_size[2] - w)

        return Pad_img


class RandomLineAffine(object):
    """With probability `probability`, one random affine of a line crop at its own
    resolution: a vertical shift of up to `max_shift` x the height, vertical scale in
    `vertical_scale`, horizontal scale within 1 +- `max_horizontal_scale_change`, and a
    shear of up to `max_shear` (x offset per row, relative to the height). The output is
    widened so no character is cut off, and the background is filled with the median of
    the crop's border pixels. With `warp`, the same augmented draw then gets a random grid
    distortion (Wigington et al. 2017): control points every `warp_spacing` x the height,
    each moved by N(0, (`warp_sigma` x height)^2) clipped at `warp_clip` sigma, the
    displacement field upsampled bicubically (output grayscale). The transcription stays
    valid."""

    def __init__(self, seed=0, probability=0.8, max_shift=0.04, vertical_scale=(0.88, 1.06),
                 max_horizontal_scale_change=0.15, max_shear=0.15, warp=False, warp_spacing=0.45,
                 warp_sigma=0.02, warp_clip=2.5):
        self.rng = random.Random(f"random_affine:{seed}")
        self.probability = probability
        self.max_shift = max_shift
        self.vertical_scale = vertical_scale
        self.max_horizontal_scale_change = max_horizontal_scale_change
        self.max_shear = max_shear
        self.warp = warp
        self.warp_spacing = warp_spacing
        self.warp_sigma = warp_sigma
        self.warp_clip = warp_clip

    def __call__(self, image):
        if self.rng.random() >= self.probability:
            return image
        w, h = image.size
        sx = self.rng.uniform(1 - self.max_horizontal_scale_change, 1 + self.max_horizontal_scale_change)
        sy = self.rng.uniform(*self.vertical_scale)
        sh = self.rng.uniform(-self.max_shear, self.max_shear)
        ty = self.rng.uniform(-self.max_shift, self.max_shift) * h
        out_w = max(1, int(round(w * sx + abs(sh) * h)))
        cx, cxo, cy = w / 2, out_w / 2, h / 2
        # PIL maps each output pixel (x', y') to the input pixel (a x' + b y' + c, d x' + e y' + f),
        # the inverse of x' = sx (x - cx) + sh (y - cy) + cxo, y' = sy (y - cy) + cy + ty
        a, b = 1 / sx, -sh / (sx * sy)
        c = cx - cxo / sx + sh * (cy + ty) / (sx * sy)
        e, f = 1 / sy, cy - (cy + ty) / sy
        gray = np.asarray(image.convert("L"))
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        gray_fill = int(np.clip(np.median(border), 0, 255))
        fill = gray_fill if image.mode == "L" else (gray_fill,) * len(image.getbands())
        out = image.transform((out_w, h), Image.AFFINE, (a, b, c, 0.0, e, f), resample=Image.BICUBIC, fillcolor=fill)
        return self._grid_warp(out, gray_fill) if self.warp else out

    def _grid_warp(self, image, fill):
        import cv2

        pixels = np.asarray(image.convert("L")).astype(np.float32)
        h, w = pixels.shape
        step = self.warp_spacing * h
        grid = (max(2, int(np.ceil(h / step)) + 1), int(np.ceil(w / step)) + 1)
        noise = np.random.default_rng(self.rng.randrange(2**31))
        limit = self.warp_clip * self.warp_sigma * h
        dx, dy = (
            cv2.resize(np.clip(noise.normal(0, self.warp_sigma * h, grid), -limit, limit).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
            for _ in range(2)
        )
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        out = cv2.remap(pixels, x + dx, y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill))
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class AlignCollate(object):

    def __init__(
        self,
        imgH=32,
        imgW=100,
        keep_ratio_with_pad=False,
        width_policy="global_2000_pad",
        return_metadata=False,
        augment=None,
    ):
        self.imgH = imgH
        self.imgW = imgW
        self.keep_ratio_with_pad = keep_ratio_with_pad
        self.width_policy = width_policy
        self.return_metadata = return_metadata
        # optional callable applied to each image before resizing (training batches only)
        self.augment = augment

        if self.width_policy not in SUPPORTED_WIDTH_POLICIES:
            raise ValueError(f"Unsupported width policy: {self.width_policy}")

    def __call__(self, batch):
        batch = [item for item in batch if item is not None]
        if self.augment is not None:
            batch = [(self.augment(image), label) for image, label in batch]
        images, labels = zip(*batch)

        if self.keep_ratio_with_pad:  # same concept with 'Rosetta' paper
            resized_widths = [compute_resized_width(image, self.imgH, self.imgW) for image in images]
            if self.width_policy == "batch_max_pad":
                resized_max_w = max(max(resized_widths) if resized_widths else self.imgW, MIN_CTC_PADDED_WIDTH)
            else:
                resized_max_w = self.imgW
            input_channel = 3 if images[0].mode == 'RGB' else 1
            transform = NormalizePAD((input_channel, self.imgH, resized_max_w))

            resized_images = []
            resize_metadata = []
            for image, resized_w in zip(images, resized_widths):
                resized_image = image.resize((resized_w, self.imgH), Image.BICUBIC)
                resized_images.append(transform(resized_image))
                resize_metadata.append(build_resize_metadata(image, self.imgH, self.imgW, resized_max_w))

            image_tensors = torch.cat([t.unsqueeze(0) for t in resized_images], 0)

        else:
            transform = ResizeNormalize((self.imgW, self.imgH))
            image_tensors = [transform(image) for image in images]
            image_tensors = torch.cat([t.unsqueeze(0) for t in image_tensors], 0)
            resize_metadata = [build_resize_metadata(image, self.imgH, self.imgW, self.imgW) for image in images]

        if self.return_metadata:
            return image_tensors, labels, resize_metadata

        return image_tensors, labels


def tensor2im(image_tensor, imtype=np.uint8):
    image_numpy = image_tensor.cpu().float().numpy()
    if image_numpy.shape[0] == 1:
        image_numpy = np.tile(image_numpy, (3, 1, 1))
    image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image_numpy.astype(imtype)


def save_image(image_numpy, image_path):
    image_pil = Image.fromarray(image_numpy)
    image_pil.save(image_path)
