import torch
from torch.utils.data import Dataset
import os
import numpy

# class mRIPose(Dataset):
#     def __init__(self, directory,flag):
#         """
#         Args:
#             directory (str): Path to the directory containing .pt files.
#         """
#         self.directory = directory
#         self.file_names = [f for f in os.listdir(directory) if f.endswith('.pt')]
#
#     def __len__(self):
#         return len(self.file_names)
#
#     def __getitem__(self, idx):
#         # Load the .pt file
#         file_path = os.path.join(self.directory, self.file_names[idx])
#         sample = torch.load(file_path)
#
#         # Extract the required data
#         frame = sample['frame']
#         data = sample['data']  # Shape: (n, 3)
#         pose_label = sample['pose_label']
#         action_label = sample['action_label']
#
#         # Get previous, current, and next frames
#         prev_frame_data = self._get_adjacent_frame_data(idx - 1)  # Previous frame
#         next_frame_data = self._get_adjacent_frame_data(idx + 1)  # Next frame
#
#         # Combine the frames
#         combined_data = self._combine_frames(prev_frame_data, torch.tensor(data), next_frame_data)
#         time = torch.zeros(192, 1)
#         # 将不同的部分赋值
#         time[64:128, :] = 1
#         time[128:192, :] = 2
#         combined_data=torch.cat([combined_data,time],dim=1)
#         return {
#             'frame': frame,
#             'data': combined_data,
#             'pose_label': pose_label,
#             'action_label': action_label
#         }
#
#     def _get_adjacent_frame_data(self, idx):
#         """Fetch frame data from adjacent index with padding."""
#         if 0 <= idx < len(self.file_names):
#             sample = torch.load(os.path.join(self.directory, self.file_names[idx]))
#             return torch.tensor(sample['data'])  # Shape: (n, 3)
#         else:
#             return torch.zeros((64, 5))  # Return zero padding for out-of-bounds
#
#     def _combine_frames(self, prev_data, current_data, next_data):
#         """Combine previous, current, and next frame data with padding."""
#         # Ensure each frame has at most 64 points
#         prev_data = prev_data[:64]
#         current_data = current_data[:64]
#         next_data = next_data[:64]
#         # Pad with zeros if less than 64 points
#         prev_data = torch.cat((prev_data, torch.zeros((64 - prev_data.shape[0], 5))), dim=0)
#         current_data = torch.cat((current_data, torch.zeros((64 - current_data.shape[0], 5))), dim=0)
#         next_data = torch.cat((next_data, torch.zeros((64 - next_data.shape[0], 5))), dim=0)
#
#         # Combine the data (resulting shape will be (64, 3) for each frame)
#         combined_data = torch.cat((prev_data, current_data, next_data), dim=0)  # Shape: (192, 3)
#         return combined_data

class mRIPose(Dataset):
    def __init__(self, directory,flag):
        """
        Args:
            directory (str): Path to the directory containing .pt files.
        """
        self.data=numpy.load(directory+flag+'_data.npy')
        self.label =numpy.transpose(numpy.load(directory+flag+'_label.npy'),(0,2,1))

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        # Load the .pt file
        data=self.data[idx].reshape(14*14,5)
        pose_label=self.label[idx]
        return {
            'data': data,
            'pose_label': pose_label,
        }

# Example usage
# dataset = mRIPose('path/to/data/directory')
# data_loader = DataLoader(dataset, batch_size=32, shuffle=True)