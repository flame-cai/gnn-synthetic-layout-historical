"""
Copyright (c) 2019-present NAVER Corp.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import torch.nn as nn

try:
    from .modules.feature_extraction import ResNet_FeatureExtractor
    from .modules.sequence_modeling import BidirectionalLSTM
except ImportError:  # pragma: no cover - script execution fallback
    from modules.feature_extraction import ResNet_FeatureExtractor
    from modules.sequence_modeling import BidirectionalLSTM


class Model(nn.Module):
    """The app's OCR network, the configuration of its checkpoints: no transformation, ResNet
    features, two BiLSTM layers and a linear CTC head (Transformation None, FeatureExtraction
    "ResNet", SequenceModeling "BiLSTM", Prediction "CTC"; other upstream stages were removed)."""

    def __init__(self, opt):
        super(Model, self).__init__()
        self.opt = opt
        self.stages = {'Trans': opt.Transformation, 'Feat': opt.FeatureExtraction,
                       'Seq': opt.SequenceModeling, 'Pred': opt.Prediction}
        if self.stages != {'Trans': None, 'Feat': 'ResNet', 'Seq': 'BiLSTM', 'Pred': 'CTC'}:
            raise ValueError(f"Unsupported OCR model stages: {self.stages}")
        print('No Transformation module specified')

        self.FeatureExtraction = ResNet_FeatureExtractor(opt.input_channel, opt.output_channel)
        self.FeatureExtraction_output = opt.output_channel  # int(imgH/16-1) * 512
        self.AdaptiveAvgPool = nn.AdaptiveAvgPool2d((None, 1))  # Transform final (imgH/16-1) -> 1

        self.SequenceModeling = nn.Sequential(
            BidirectionalLSTM(self.FeatureExtraction_output, opt.hidden_size, opt.hidden_size),
            BidirectionalLSTM(opt.hidden_size, opt.hidden_size, opt.hidden_size))
        self.SequenceModeling_output = opt.hidden_size

        self.Prediction = nn.Linear(self.SequenceModeling_output, opt.num_class)

    def forward(self, input, text, is_train=True):
        visual_feature = self.FeatureExtraction(input)
        visual_feature = self.AdaptiveAvgPool(visual_feature.permute(0, 3, 1, 2))  # [b, c, h, w] -> [b, w, c, h]
        visual_feature = visual_feature.squeeze(3)
        contextual_feature = self.SequenceModeling(visual_feature)
        return self.Prediction(contextual_feature.contiguous())
