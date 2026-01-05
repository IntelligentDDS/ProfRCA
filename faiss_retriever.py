import os
import json
import faiss
import torch
import numpy as np
from tqdm import tqdm

from torch_geometric.loader import DataLoader

from graphcl_model import GraphCLModel
from profile_dataset import ProfileDataset
import graphbuilder

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class FaissRetriever:
    def __init__(self, service_name, data_dir, index_dir):
        self.service_name = service_name
        self.data_dir = data_dir
        self.index_dir = index_dir
        self.index_file = os.path.join(index_dir, f"{service_name}_faiss.index")
        self.kv_file = os.path.join(index_dir, f"{service_name}_id2json.json")
        os.makedirs(index_dir, exist_ok=True)

    def build_index(self, model, generate=False, graph_list=None, label_list=None):
        # 加载数据
        if graph_list is None or label_list is None:
            # 如果没有提供图数据，则从data_dir加载
            graph_list, label_list = graphbuilder.load_graph_from_glob_directory(self.data_dir, 0, generate=generate)

        print(f"[FaissRetriever] Building index for {self.service_name} with {len(graph_list)} graphs")
        
        dataset = ProfileDataset(graph_list, label_list, embed=True)
        if len(dataset) == 0:
            print(f"No data found for {self.service_name} in {self.data_dir}")
            return
        # 加载模型
        model = model.to(device)
        model.eval()
        # 提取嵌入
        embeddings = []
        id2json = {}
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        with torch.no_grad():
            emb, y = model.encoder.get_embeddings(loader)
        print(emb.shape)
        for idx, data in enumerate(loader):
            emb_np = emb[idx].reshape(-1)
            embeddings.append(emb_np)
            # 获取文件名，假设graph_list[idx]有filename属性
            graph = graph_list[idx]
            filename = graph.filename
            description = graph.description
            fault_description = graph.fault_description
            id2json[str(idx)] = {
                'fault': graph.fault,
                'fault_description': fault_description,
                'description': description,
                'idx': idx,
                'filename': filename,
                # 可扩展更多元数据
            }
        embeddings = np.stack(embeddings).astype('float32')
        # 构建faiss索引
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        faiss.write_index(index, self.index_file)
        with open(self.kv_file, 'w') as f:
            json.dump(id2json, f, indent=2)
        print(f"[FaissRetriever] Index and kv saved for {self.service_name}")

    def load_index(self):
        if not os.path.exists(self.index_file):
            print(f"[FaissRetriever] Index file not found for {self.service_name}, building index...")
            self.build_index()
            return
        print(f"[FaissRetriever] Index file found for {self.service_name}, loading index...")
        self.index = faiss.read_index(self.index_file)
        with open(self.kv_file, 'r') as f:
            self.id2json = json.load(f)

    def search(self, query_vectors, topk=5):
        if not hasattr(self, 'index'):
            self.load_index()

        # Ensure 2D float32 array
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)

        D, I = self.index.search(query_vectors, topk)
        all_results = []
        for i, idx_list in enumerate(I):
            result = []
            for j, idx in enumerate(idx_list):
                key = str(idx)
                meta = self.id2json.get(key, {})
                result.append({'id': key, 'score': D[i][j].item(), 'meta': meta})
            all_results.append(result)

        return all_results  # shape: (n_queries, topk)

