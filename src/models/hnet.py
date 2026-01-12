import logging
from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


def get_hnet_model(args: Namespace, mnet: nn.Module):
    # device = args.device
    # args.logger.info('Creating hypernetwork ...')

    # hnet_arch, temb_size, hnet_act, hnet_dropput_rate, hnet_noise_dim, temb_std = args.hnet
    # hnet = HyperNetwork(mnet.param_shapes, args.num_tasks, layers=hnet_arch,
    #         te_dim=temb_size, activation_fn=hnet_act,
    #         dropout_rate=hnet_dropput_rate,
    #         noise_dim=hnet_noise_dim,
    #         temb_std=temb_std).to(device)

    # mnet_shape = [param.shape for param in mnet.parameters()]
    # mnet_shape = [
    #     param.shape
    #     for name, param in mnet.named_parameters()
    # ]

    mnet_shape = {
        name: param.shape 
        for name, param in mnet.named_parameters()
        if param.requires_grad
    }

    # state_dict()
    # https://stackoverflow.com/questions/54746829/pytorch-whats-the-difference-between-state-dict-and-parameters
    # state_dict  contains not just the call to parameters but also buffers, etc.

    # model = HyperNet(output_shape=mnet_shape, task_emb_dim=args.cfg.task_emb_dim).to(
    #     args.cfg.device
    # )

    model = ChunkedHyperNet(
        chunk_size=args.cfg.model.chunk_size,
        chunk_emb_dim=args.cfg.model.chunk_emb_dim,
        task_emb_dim=args.cfg.model.task_emb_dim,
        layers=list(args.cfg.model.hnet.layers),
        output_shape=mnet_shape,
    ).to(args.cfg.device)

    return model


class ChunkedHyperNet(torch.nn.Module):
    def __init__(self, chunk_size, chunk_emb_dim, task_emb_dim, output_shape, layers):
        super().__init__()

        self.chunk_size = chunk_size
        self.chunk_emb_dim = chunk_emb_dim
        self.output_shape = output_shape

        total_output_size = sum([np.prod(p) for p in output_shape.values()])
        num_of_chunk = total_output_size // chunk_size + 1
        self.num_of_chunk = num_of_chunk

        # self.chunk_embs = nn.ParameterList()
        chunk_emb_list = [
            torch.normal(mean=0.0, std=1.0, size=(chunk_emb_dim,))
            for _ in range(num_of_chunk)
        ]
        self.chunk_embs = nn.Parameter(
            torch.stack(chunk_emb_list, dim=0), requires_grad=True
        )

        _layers = [chunk_emb_dim + task_emb_dim] + layers
        self.fc_list = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Linear(_layers[i], _layers[i + 1]),
                    nn.ReLU()
                )
                for i in range(len(_layers) - 1)]
        )
        self.output_layers = torch.nn.Linear(_layers[-1], chunk_size)

        logger.info(f"finished creating chunked hypernet")
        logger.info(f"hypernet: {self}")
        logger.info(f"chunk_size: {chunk_size}, num_of_chunk: {num_of_chunk}")
        logger.info(f"total output param size: {total_output_size:,d}")
        logger.info(
            f"total param size(without embs): {sum([np.prod(p.shape) for p in self.fc_list.parameters()]) + sum([np.prod(p.shape) for p in self.output_layers.parameters()]):,d}"
        )
        logger.info(
            f"total param size: {sum([np.prod(p.shape) for p in self.parameters()]):,d}"
        )
    
    def get_hidden_dim(self, task_emb, size_only=True):
        """Get the hidden dimension of the hypernetwork."""
        if size_only:
            return len(self.forward(task_emb, emb_reg=True).view(-1))
        else:
            return self.forward(task_emb, emb_reg=True).shape


    def forward(self, task_emb, emb_reg=False):
        # TODO: support batch

        # task_emb expand to [num_of_chunk, task_emb_dim]
        # Unlike expand(), repeat() copies the tensor’s data.
        # repeat() behaves differently from numpy.repeat, but is more similar to numpy.tile.
        # For the operator similar to numpy.repeat, see torch.repeat_interleave().
        # repeat(1) == expand(-1)
        embs = torch.cat(
            [task_emb[None, :].expand([self.num_of_chunk, -1]), self.chunk_embs], dim=1
        )

        if self.training:
            x = self.fc_list(embs)
            if emb_reg:
                return x
            x = self.output_layers(x).view(-1)
        else:
            with torch.no_grad():
                x = self.fc_list(embs)
                if emb_reg:
                    return x
                x = self.output_layers(x).view(-1)
            x.requires_grad_(False)

        index = 0
        outputs = {}
        for key, dims in self.output_shape.items():
            outputs[key] = x[index: index + np.prod(dims)].view(*dims)
            index += np.prod(dims)

        return outputs


class HyperNet(torch.nn.Module):
    def __init__(self, output_shape, task_emb_dim, layers):
        super().__init__()

        self.output_shape = output_shape

        _layers = [task_emb_dim] + layers
        self.fc_list = nn.Sequential(
            *[nn.Linear(_layers[i], _layers[i + 1]) for i in range(len(_layers) - 1)]
        )

        # self.output_layers = nn.ModuleList([
        #     torch.nn.Linear(_layers[-1], np.prod(dims))
        #     for dims in output_shape
        # ])
        self.output_layers = nn.ModuleDict(
            {
                key.replace(".", "_"): torch.nn.Linear(_layers[-1], np.prod(dims))
                for key, dims in output_shape.items()
            }
        )

    def get_hidden_dim(self, task_emb, size_only=True):
        """Get the hidden dimension of the hypernetwork."""
        if size_only:
            return len(self.forward(task_emb, emb_reg=True).view(-1))
        else:
            return self.forward(task_emb, emb_reg=True).shape


    def forward(self, task_emb, emb_reg=False):
        x = F.relu(self.fc_list(task_emb))
        # x = task_emb.unsqueeze(0)
        # for fc_layer in self.fc_list:
        #     x = fc_layer(x)

        # outputs = []
        # for layer, dims in zip(self.output_layers, self.output_shape):
        #     res = layer(x).view(*dims)
        #     outputs.append(res)
        if emb_reg:
            return x

        outputs = {
            key: self.output_layers[key.replace(".", "_")](x).view(*dims)
            for key, dims in self.output_shape.items()
        }

        return outputs
