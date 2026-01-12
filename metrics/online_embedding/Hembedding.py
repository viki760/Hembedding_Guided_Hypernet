import torch
import torch.optim as optim
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))
from torch.utils.tensorboard import SummaryWriter
from metrics.online_embedding.get_hgr import get_hgr_correlation
import torch.nn.functional as F
import gc

def reverse(cur_dist, config):
    border1 = min(cur_dist)
    border2 = max(cur_dist)
    
    if config.emb_mode == 'reciprocal':
        processed_cur_dist = [1/(x- border1 + config.emb_epsilon) for x in cur_dist]
    elif config.emb_mode == 'direct':
        processed_cur_dist = [(border2-x+config.emb_epsilon+border1) for x in cur_dist]

    return processed_cur_dist

def get_correlation(tensor1,tensor2):
    mean1 = torch.mean(tensor1)
    mean2 = torch.mean(tensor2)

    numerator = torch.sum((tensor1 - mean1) * (tensor2 - mean2))
    denominator = torch.sqrt(torch.sum((tensor1 - mean1) ** 2) * torch.sum((tensor2 - mean2) ** 2))

    if denominator == 0:
        return 0

    correlation = numerator / denominator
    return correlation.item()
    

def get_Hembedding(config, cur_data, pre_embs, hnet, mnet, device, tensorboard = False, writer = None, with_hgr = True):
    if tensorboard:
        assert writer is not None
    # get_Hscore(hnet.forward(task_emb=pre_embs[0]), mnet, cur_data)
    print('Getting H-score for task', len(pre_embs)+1)
    print(cur_data['X'].shape, cur_data['T'].shape)
    # cur_dist = [get_Hscore(hnet.forward(task_emb=emb), mnet, cur_data, config.normalize_feature_for_Hscore) for emb in pre_embs]
    cur_dist = []
    for i, emb in enumerate(pre_embs):
        mnet_weights = hnet(emb)
        hscore = get_Hscore(mnet_weights, mnet, i, cur_data, config.normalize_feature_for_Hscore)
        cur_dist.append(hscore)
        del hscore, mnet_weights
        gc.collect()
    if with_hgr:
        target_one_hot = torch.nn.functional.one_hot(cur_data['T'], num_classes=len(torch.unique(cur_data['T'])))
        hgr = get_hgr_correlation(cur_data['X'], target_one_hot, config=config, device=device)
        # hgr = torch.tensor(5).to(device)
        cur_dist.append(hgr)
    print(f'Task {len(cur_dist)} H-score: {cur_dist}')

    task_id = len(pre_embs)
    cur_emb = torch.nn.Parameter(torch.rand(config.temb_size, requires_grad=True, device=device))
    dist_scaling = torch.tensor(1.0, requires_grad=True, device=device)

    if not with_hgr:
        processed_cur_dist = torch.tensor(reverse(cur_dist, config))
    else:
        W_matrix = torch.zeros((task_id + 1, task_id + 1))
        # computational validation
        cur_dist = [max(abs(dist), abs(config.emb_epsilon)) for dist in cur_dist]
        for i in range(task_id + 1):
            for j in range(task_id + 1):
                W_matrix[i][j] = cur_dist[i]/cur_dist[j]
        eig_v, eig_a = torch.linalg.eig(W_matrix)
        adjacency = eig_a.real[eig_v.real.argmax()]
        processed_cur_dist = torch.exp(-adjacency)

    d1 = torch.tensor(reverse(cur_dist, config)) # debug only
    print(f'Task {len(cur_dist)} reverse distance: {d1}') # debug only
    print(f'Task {len(cur_dist)} reference distance: {processed_cur_dist}')
    correlation = get_correlation(d1[:-1], processed_cur_dist[:-1])
    print(f'Correlation:{correlation}') # debug only
    
    if len(pre_embs) == 0:
        return cur_emb.detach()
    elif len(pre_embs) == 1:
        optimizer = optim.Adam([cur_emb], lr=config.emb_lr)
    else:
        dist_scaling = torch.nn.Parameter(dist_scaling)
        optimizer = optim.Adam([cur_emb,dist_scaling], lr=config.emb_lr)

    torch_cur_dist = processed_cur_dist.detach().to(device) 
    torch_cur_dist = torch_cur_dist if not with_hgr else torch_cur_dist[:-1]
    pre_embs = torch.tensor(torch.stack(pre_embs, dim=0)).to(device) if isinstance(pre_embs, list) else pre_embs.to(device)

    for i in range(config.emb_num_iter):
        optimizer.zero_grad()

        loss = torch.sum(torch.abs(dist_scaling * torch_cur_dist - torch.sqrt(torch.sum((cur_emb-pre_embs)**2,dim=1))))

        loss.backward()
        optimizer.step()

        if i%50 == 0:
            print(f"Epoch {i}, Loss: {loss.item()}, Dist_scaling: {dist_scaling.item()}")
            if tensorboard:
                writer.add_scalar(f"task_{task_id}\Loss",loss.item(),i)
                writer.add_scalar(f"task_{task_id}\Dist_scaling",dist_scaling.item(),i)
                writer.add_histogram(f"task_{task_id}\Cur_emb",cur_emb,i)
        
    print('Finished optimization for task',len(pre_embs))
    print(f"Final Loss: {loss.item()}, Dist_scaling: {dist_scaling.item()}")
    print("Cur_emb:",cur_emb)
    return cur_emb.detach()    

@torch.no_grad()
def get_Hscore(mnet_weights, mnet, task_id, cur_data, normalize = False):
    from Hscore import getDiffNN
    cur_X, cur_label = cur_data['X'], cur_data['T']
    with mnet.use_weights(task_id=task_id, weights=mnet_weights, training=False):
        cur_feature = mnet.return_feature(cur_X)
        cur_feature = cur_feature.view(cur_feature.size(0), -1)

    if normalize:
        cur_feature =  F.normalize(cur_feature, p=2, dim=1)
    score = getDiffNN(cur_feature, cur_label)
    del cur_feature, cur_X, cur_label
    gc.collect()
    return score

if __name__ == "__main__":
    pass
