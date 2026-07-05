"""Minimal DataLoader builder (compat-friendly for mmcv 2.x / mmdet 3.x)."""
from functools import partial
from mmengine.dist import get_dist_info
from torch.utils.data import DataLoader, DistributedSampler

# Simple collate function
def _collate(batch, samples_per_gpu=1):
    """Basic collate that returns dict of lists."""
    if not batch:
        return {}
    result = {}
    for key in batch[0].keys():
        result[key] = [b[key] for b in batch]
    return result

# Simple samplers
class GroupSampler:
    def __init__(self, dataset, samples_per_gpu=1, shuffle=True, seed=0):
        self.dataset = dataset
        self.samples_per_gpu = samples_per_gpu
        self.shuffle = shuffle
        self.seed = seed
    def __iter__(self):
        import torch
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed)
            indices = torch.randperm(len(indices), generator=g).tolist()
        return iter(indices)
    def __len__(self):
        return len(self.dataset) // self.samples_per_gpu

DistributedGroupSampler = DistributedSampler


def build_dataloader(dataset, samples_per_gpu, workers_per_gpu,
                     num_gpus=1, dist=True, shuffle=True, seed=None, **kwargs):
    rank, world_size = get_dist_info()
    if dist:
        sampler = DistributedSampler(dataset, num_replicas=world_size,
                                     rank=rank, shuffle=shuffle, seed=seed or 0)
        batch_size = samples_per_gpu
        num_workers = workers_per_gpu
    else:
        sampler = GroupSampler(dataset, samples_per_gpu) if shuffle else None
        batch_size = num_gpus * samples_per_gpu
        num_workers = num_gpus * workers_per_gpu

    data_loader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
        collate_fn=partial(_collate, samples_per_gpu=samples_per_gpu),
        **kwargs)
    return data_loader
