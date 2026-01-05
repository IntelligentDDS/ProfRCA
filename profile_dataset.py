import networkx as nx
import torch
import graphbuilder

from typing import List
from torch.utils.data.dataset import ConcatDataset, Dataset
from torch_geometric.data import Data, Dataset, InMemoryDataset
from torch_geometric.utils.convert import to_networkx, from_networkx

class ProfileDataset(InMemoryDataset):
    def __init__(self, graph_list: List[nx.DiGraph] = None, label_list: List[int] = None, data_list: List[Data] = None, embed=True, num_bins=768):
        super(ProfileDataset, self).__init__()
        self._data = []
        self.embed = embed
        if data_list is not None:
            self._data = data_list
        elif graph_list is not None and label_list is not None:
            for graph, label in zip(graph_list, label_list):
                self._data.append(graphbuilder.graph_to_data(graph, label, embed=embed, num_bins=num_bins))
        else:
            raise ValueError("Either graph_list and label_list or data_list must be provided.")
        
        
    def __len__(self):
        return len(self._data)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return ProfileDataset(data_list=self._data[index])
        return self._data[index]
    
    def __setitem__(self, index, data):
        self._data[index] = data
    
    def __add__(self, other):
        if isinstance(other, ProfileDataset):
            combined_data = self._data + other._data
        elif isinstance(other, list) and all(isinstance(item, Data) for item in other):
            combined_data = self._data + other
        else:
            raise TypeError("Operand must be an instance of ProfileDataset or a list of Data objects")
        
        return ProfileDataset(data_list=combined_data)