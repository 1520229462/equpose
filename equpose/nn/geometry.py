"""Point cloud local-area grouping for VN encoder."""

import torch
import torch.nn as nn
import sys
import os

# vendored CUDA extension
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
from extension.pointnet2 import pointnet2_utils

from equpose.nn import graph


class get_local_area_new(nn.Module):
    """
    Local area grouping with support for KNN / ball-query strategies.

    Three KNN grouping modes:
    - 'xyz': geometric grouping based on 3D coordinates
    - 'fts': semantic grouping based on feature space
    - 'both': dual-channel grouping, results concatenated
    """
    def __init__(self, hypers_group, source='origin'):
        super().__init__()
        self.group_type = hypers_group.group_type

        if self.group_type == 'ball':
            self.grouper = pointnet2_utils.QueryAndGroup(hypers_group.radius, hypers_group.nsample, use_xyz=True)
        elif self.group_type == 'knn':
            self.query = hypers_group.query
        else:
            raise NotImplementedError

        self.npoint = hypers_group.npoint
        self.nsample = hypers_group.nsample
        self.source = source
        assert self.source in ['origin', 'new']

    def forward(self, points_xyz, points_fts):
        b, dim_fts, _, n = points_fts.size()
        if self.npoint == n:
            new_xyz = points_xyz
            new_fts = points_fts
        elif self.npoint < n:
            fps_ids = pointnet2_utils.furthest_point_sample(points_xyz, self.npoint)
            new_xyz = pointnet2_utils.gather_operation(points_xyz.permute(0, 2, 1).contiguous(), fps_ids)
            new_xyz = new_xyz.permute(0, 2, 1).contiguous()
            new_fts = pointnet2_utils.gather_operation(points_fts.reshape(b, dim_fts*3, n), fps_ids)
            new_fts = new_fts.reshape(b, dim_fts, 3, self.npoint)
        else:
            raise Exception('Sample too many points')

        if self.group_type == 'ball':
            point_fts = points_fts.reshape(b, -1, n).contiguous()
            new_group = self.grouper(points_xyz, new_xyz, point_fts)
            group_xyz = new_group[:, 0:3, ...].permute(0, 2, 3, 1).contiguous()
            group_fts = new_group[:, 3:, ...].reshape(b, dim_fts, 3, self.npoint, self.nsample)
        elif self.group_type == 'knn':
            if self.query == 'xyz':
                points_new = new_xyz
                if self.source == 'origin':
                    group_fts, group_xyz, _ = graph.get_graph_feature_xyz_new(points_xyz, points_fts, points_new, self.nsample, self.query)
                else:
                    group_fts, group_xyz, _ = graph.get_graph_feature_xyz_new(new_xyz, new_fts, points_new, self.nsample, self.query)
            elif self.query == 'fts':
                points_new = new_fts
                if self.source == 'origin':
                    group_fts, group_xyz, _ = graph.get_graph_feature_xyz_new(points_xyz, points_fts, points_new, self.nsample, self.query)
                else:
                    group_fts, group_xyz, _ = graph.get_graph_feature_xyz_new(new_xyz, new_fts, points_new, self.nsample, self.query)
            elif self.query == 'both':
                points_new = new_xyz
                if self.source == 'origin':
                    group_fts_g, group_xyz_g, _ = graph.get_graph_feature_xyz_new(points_xyz, points_fts, points_new, self.nsample, 'xyz')
                else:
                    group_fts_g, group_xyz_g, _ = graph.get_graph_feature_xyz_new(new_xyz, new_fts, points_new, self.nsample, 'xyz')

                points_new = new_fts
                if self.source == 'origin':
                    group_fts_s, group_xyz_s, _ = graph.get_graph_feature_xyz_new(points_xyz, points_fts, points_new, self.nsample, 'fts')
                else:
                    group_fts_s, group_xyz_s, _ = graph.get_graph_feature_xyz_new(new_xyz, new_fts, points_new, self.nsample, 'fts')
                group_xyz = torch.cat([group_xyz_g.unsqueeze(1), group_xyz_s.unsqueeze(1)], dim=1)
                group_fts = torch.cat([group_fts_g, group_fts_s], dim=1)
            new_fts = group_fts[..., 0:1]
        else:
            raise NotImplementedError

        return group_xyz, group_fts, new_xyz, new_fts
