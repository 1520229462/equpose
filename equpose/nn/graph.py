"""KNN graph utilities for point cloud feature extraction."""

import torch


def knn(x, k):
    '''
    K-nearest neighbors in feature space.

    x: (b, dim_fts, n)
    -------
    idx: (b, n, k)
    '''
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1, sorted=True)[1]
    return idx


def knn_cross(x, k, x_q=None):
    '''
    Cross-set KNN: for each query point in x_q, find k neighbors in x.

    x:   (b, dim_fts, n)   target set
    x_q: (b, dim_fts, m)   query set (None = self-KNN)
    -------
    idx: (b, n, k) or (b, m, k)
    '''
    if x_q is None:
        idx = knn(x, k)
    else:
        inner = -2*torch.matmul(x_q.transpose(2, 1), x)
        xqxq = torch.sum(x_q**2, dim=1, keepdim=True)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xqxq.transpose(2, 1)

        idx = pairwise_distance.topk(k=k, dim=-1, sorted=True)[1]
    return idx


def get_graph_feature_xyz_new(xyz, fts, new, k=20, query='xyz', idx=None):
    '''
    KNN grouping on downsampled query points, extracting VN-aware edge features.

    xyz: (b, n, 3)                     original point coords
    fts: (b, dim_fts, 3, n)            original VN features
    new: (b, npoint, 3) or (b, dim_fts, 3, npoint)  query points
    k:   number of neighbors
    query: 'xyz' for geometric KNN, 'fts' for semantic KNN
    -------
    group_fts: (b, dim_fts or 2*dim_fts, 3, npoint, k)
    group_xyz: (b, npoint, k, 3)
    '''
    b = xyz.shape[0]
    n = xyz.shape[1]
    dim_fts = fts.shape[1]
    xyz = xyz.permute(0, 2, 1).contiguous()
    fts = fts.reshape(b, dim_fts*3, n)
    npoint = new.shape[-1] if query == 'fts' else new.shape[1]

    if idx is None:
        if query == 'xyz':
            new_ = new.permute(0, 2, 1).contiguous()
            idx = knn_cross(xyz, k, new_)
        elif query == 'fts':
            new_ = new.reshape(b, dim_fts*3, npoint)
            idx = knn_cross(fts, k, new_)
        else:
            raise NotImplementedError

        device = torch.device('cuda')
        idx_base = torch.arange(0, b, device=device).view(-1, 1, 1)*n
        idx = idx + idx_base
        idx = idx.view(-1)

    xyz = xyz.transpose(2, 1).contiguous()
    group_xyz = xyz.view(b*n, -1)[idx, :]
    group_xyz = group_xyz.view(b, npoint, k, 3)

    fts = fts.transpose(2, 1).contiguous()
    feature = fts.view(b*n, -1)[idx, :]
    feature = feature.view(b, npoint, k, dim_fts, 3)
    feature = feature.permute(0, 3, 4, 1, 2).contiguous()

    if query == 'xyz':
        group_fts = feature
    if query == 'fts':
        new_ = new.reshape(b, dim_fts, 3, npoint, 1).repeat(1, 1, 1, 1, k)
        group_fts = torch.cat((feature-new_, new_), dim=1).contiguous()

    return group_fts, group_xyz, idx
