import logging
from contextlib import contextmanager
from functools import partial

import torch
import torch.nn as nn
from peft import (
    LoraConfig,
    LoraModel,
    PeftModelForSequenceClassification,
    TaskType,
    get_peft_config,
    get_peft_model,
)
from torchvision.models import vit_b_16
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTForImageClassification,
    ViTImageProcessor,
    ViTImageProcessorFast,
)

from .resnet32 import resnet32

logger = logging.getLogger(__name__)


class CustomedMainNet(nn.Module):
    def __init__(self, num_outputs, num_tasks):
        super().__init__()
        self.num_outputs = num_outputs
        self.num_tasks = num_tasks

        self._output_tranform = None

        # backbone = torchvision.models.resnet18(weights="DEFAULT")
        # backbone.fc = nn.Linear(backbone.fc.in_features, num_outputs) # only needed when loading weights
        # backbone = resnet32(num_outputs)
        # backbone = vit_b_16(weights=None, num_classes=num_outputs)

        checkpoint = "google/vit-base-patch16-224"
        self.image_processor = ViTImageProcessorFast.from_pretrained(checkpoint, use_fast=True, do_resize=False, do_rescale=False)
        
        backbone = ViTForImageClassification.from_pretrained(checkpoint)
        backbone.classifier = nn.Linear(backbone.classifier.in_features, num_outputs)

        peft_config = LoraConfig(
            # task_type=TaskType.SEQ_CLS,
            target_modules=["query", "value"],
            inference_mode=False,
            r=16,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="none",
            modules_to_save=["classifier"],
        )
        backbone:PeftModelForSequenceClassification = get_peft_model(backbone, peft_config)
        backbone.print_trainable_parameters()

        ## unlike modules(), children() won't iterate recursively
        # layers = list(backbone.children())
        # backbone_fc = layers[-1]
        # layers[-1] = nn.Linear(backbone_fc.in_features, num_outputs)
        # model = nn.Sequential(*layers)
        # model.eval()

        self.model = backbone

        # register num_tasks buffers for task-specific batch norm layers
        batch_norm_layers_dict = {
            name: layer
            for name, layer in self.model.named_modules()
            if isinstance(layer, nn.BatchNorm2d)
        }
        logger.info(f"batch_norm_layer num: {len(batch_norm_layers_dict)}")
        for i in range(num_tasks):
            for bn_layer_name, bn_layer in batch_norm_layers_dict.items():
                bn_layer_name = bn_layer_name.replace(".", "_")
                for buffer_name, buffer in bn_layer.named_buffers():
                    buffer_name = buffer_name.replace(".", "_")
                    self.register_buffer(
                        f"task_{i}_{bn_layer_name}_{buffer_name}",
                        buffer.data.clone(),
                    )
                # [('running_mean', tensor([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])),
                # ('running_var', tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])),
                # ('num_batches_tracked', tensor(0))]

    def forward(self, x):
        assert self._backward_hook_handles is not None

        if self.image_processor:
            x_input = { "pixel_values": x }
            # if return_feature:
            #     model = nn.Sequential(*list(self.model.children())[:-1])
            #     features = model(x)
            #     return features
            # else:
            logits = self.model(**x_input).logits
        else:
            # if return_feature:
            #     model = nn.Sequential(*list(self.model.children())[:-1])
            #     features = model(x)
            #     return features
            # else:
            logits = self.model(x)
        
        if self._output_tranform is not None:
            logits = self._output_tranform(logits)
        return logits
    
    def return_feature(self, x):
        features = []
        def hook_fn(module, input, output):
            features.append(output)

        target_layer = dict(self.model.named_modules())['base_model.model.vit.layernorm']
        hook = target_layer.register_forward_hook(hook_fn)

        if self.image_processor:
            x_input = { "pixel_values": x }
            _ = self.model(**x_input)
        else:
            _ = self.model(x)

        # feat = features[0][:,0,:]
        feat = features[0][:, 1:, :].mean(dim=1)

        hook.remove()
        return feat

    def _choose_batch_norm(self, task_id):
        for layer_name, layer in self.model.named_modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer_name = layer_name.replace(".", "_")
                for buffer_name, buffer in layer.named_buffers():
                    #  buffer.data = getattr(
                    #     self, f"task_{task_id}_{safe_name}_{buffer_name}"
                    # )
                    setattr(
                        layer,
                        buffer_name,
                        getattr(self, f"task_{task_id}_{layer_name}_{buffer_name}"),
                    )

    def _register_hook(self, weights, need_forward, need_backward):

        self._backward_hook_handles = []

        # used to accumulate the grad of hnet param
        def _backward_hook(grad, key, **kwargs):
            weight = weights[key]
            # print(f"backward_hook: {key} -- grad: {grad}")
            weight.backward(gradient=grad, retain_graph=True)
            # return None here won't change the grad of mnet param
            # must use register_post_accumulate_grad_hook() to clean the grad of mnet param

        # used to clean mnet param grad, because only hnet param grad is needed
        def _backward_post_accumulate_grad_hook(param: torch.Tensor) -> None:
            param.grad = None

        with torch.no_grad():
            param_dict = self.named_parameters()
            for key, param in param_dict:
                param: nn.Parameter
                weight: torch.Tensor

                if not param.requires_grad:
                    continue

                if need_forward:
                    weight = weights[key]
                    param.copy_(weight)

                if need_backward:
                    # register_full_backward_hook only works for module, not for parameter
                    self._backward_hook_handles.append(
                        param.register_hook(partial(_backward_hook, key=key))
                    )
                    self._backward_hook_handles.append(
                        param.register_post_accumulate_grad_hook(
                            _backward_post_accumulate_grad_hook
                        )
                    )
                # print(f"customed forward: {key} -- param: {param.shape} -- weight: {weight.shape}")

    def _remove_all_hooks(self):
        [handle.remove() for handle in self._backward_hook_handles]
        self._backward_hook_handles = None

    # define a context manager to handle the hooks, enter by _register_hook and exit by _remove_all_hooks
    @contextmanager
    def _use_weights(self, task_id, weights, training: bool, need_forward, need_backward):
        _training = self.training
        self.train(mode=training)

        def _output_tranform(logits):
            # shape of logits: (batch_size, num_outputs)
            assert logits.shape[1] == self.num_outputs
            
            num_outputs_per_task = self.num_outputs // self.num_tasks
            assert num_outputs_per_task * self.num_tasks == self.num_outputs

            logits = logits[:, task_id * num_outputs_per_task : (task_id + 1) * num_outputs_per_task]
            return logits

        self._output_tranform = _output_tranform
        self._choose_batch_norm(task_id=task_id)
        self._register_hook(weights, need_forward=need_forward, need_backward=need_backward)
        try:
            yield
        finally:
            self._remove_all_hooks()
            self.train(mode=_training)
            self._output_tranform = None

    def use_weights(self, task_id, weights, training, need_forward=True, need_backward=True):
        return self._use_weights(
            task_id, weights, training=training, need_forward=need_forward, need_backward=need_backward
        )


def get_mnet_model(args):
    mnet = CustomedMainNet(
        num_outputs=args.cfg.dataset.num_classes_per_task * args.cfg.dataset.num_tasks,
        num_tasks=args.cfg.dataset.num_tasks,
    ).to(args.cfg.device)
    # mnet.compile(mode="max-autotune")
    mnet.compile()

    return mnet