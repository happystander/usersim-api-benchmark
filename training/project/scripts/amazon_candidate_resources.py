"""Resources authorized for this Amazon candidate experiment."""
PHYSICAL_DEVICES = (6, 7)
WORLD_SIZE = len(PHYSICAL_DEVICES)
CUDA_DEVICE_MASK = ','.join(map(str, PHYSICAL_DEVICES))


def validate_runtime_devices(world, mask, rank=None, local_rank=None):
    if world != WORLD_SIZE or mask != CUDA_DEVICE_MASK:
        raise ValueError('Amazon experiment requires two ranks on physical GPUs 6,7')
    if rank is not None and not 0 <= rank < WORLD_SIZE:
        raise ValueError('Amazon experiment rank is outside the two-rank world')
    if local_rank is not None and not 0 <= local_rank < WORLD_SIZE:
        raise ValueError('Amazon experiment local rank is outside the two visible GPUs')
