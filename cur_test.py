import os
import time
import torch
import numpy as np
import networkx as nx
import argparse  # 添加argparse导入
import pickle
from tqdm import tqdm
from numba import jit
from scipy.spatial import KDTree
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModel, AutoTokenizer
# from modelscope import AutoTokenizer, AutoModelForCausalLM 
from datasets import load_dataset, Dataset, DatasetDict, load_from_disk
from GraphRicciCurvature.OllivierRicci import OllivierRicci
from visual import Visualization

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 全局配置
DEVICE = torch.device("cpu")  # 强制使用CPU
K_NEIGHBORS = 5  # KNN图的邻居数
# BATCH_SIZE = 32    # 批处理大小（当前代码未使用）


# 模型和数据集配置
MODEL_CONFIGS = {
    "qwen2.5-1.5b": {"model_name": "Qwen/Qwen2.5-1.5B", "trust_remote_code": True},
    "qwen2.5-7b": {"model_name": "Qwen/Qwen2.5-7B", "trust_remote_code": True},
    "qwen3-4b": {"model_name": "Qwen/Qwen3-4B", "trust_remote_code": True},
    "deepseek-1.5b": {"model_name": "deepseek-ai/deepseek-llm-1.5b-base", "trust_remote_code": True},
    "deepseek-7b": {"model_name": "deepseek-ai/deepseek-llm-7b-base", "trust_remote_code": True},
    "llama3.1-8b":{"model_name": "LLM-Research/Llama-3.1-8B-Instruct", "trust_remote_code": True,},
    "qwen2.5-1.5b-I": {"model_name": "Qwen/Qwen2.5-1.5B-Instruct", "trust_remote_code": True},
    "qwen2.5-7b-I": {"model_name": "Qwen/Qwen2.5-7B-Instruct", "trust_remote_code": True},
    "qwen3-4b-I": {"model_name": "Qwen/Qwen3-4B-Instruct-2507", "trust_remote_code": True},
}

class EmbeddingExtractor:
    """模型Embedding提取器"""
    def __init__(self, model_name):
        self.config = MODEL_CONFIGS[model_name]
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_name"], 
            trust_remote_code=self.config["trust_remote_code"]
                    )
        if model_name.startswith("llama"):
            self.model = AutoModel.from_pretrained(
                self.config["model_name"],
                trust_remote_code=self.config["trust_remote_code"],
                torch_dtype=torch.float32  # 强制使用float32精度
            ).to(DEVICE).eval()
        else:
            self.model = AutoModel.from_pretrained(
                self.config["model_name"],
                trust_remote_code=self.config["trust_remote_code"],
                torch_dtype=torch.float32  # 强制使用float32精度
            ).to(DEVICE).eval()
        self.embedding_layer = self.model.get_input_embeddings()

    def extract_embeddings(self, text):
        """提取文本Embedding（无padding）"""
        # embeddings = []
        
        with torch.no_grad():
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=512
            )
            
            
            inputs_embeds = self.embedding_layer(inputs["input_ids"])  # [1, seq_len, dim]
            inputs_embeds = inputs_embeds.squeeze(0)
            seq_len = inputs["attention_mask"].sum().item()
            valid_emb = inputs_embeds[:seq_len, :].numpy()
            # pooled_emb = valid_emb.mean(axis=0)  # [dim]
            # embeddings.append(valid_emb)
            
        assert valid_emb.ndim == 2, f"Embedding维度错误！当前维度：{valid_emb.ndim}，需为2维"
        return valid_emb

class KNNGraphBuilder:
    """KNN图构建器"""
    def __init__(self, k=K_NEIGHBORS):
        self.k = k
        self.knn_graph = None
        
    def build_knn_graph(self, embeddings):
        """构建KNN图"""
        # 使用KNN构建邻接图
        nbrs = NearestNeighbors(n_neighbors=self.k+1, metric="cosine").fit(embeddings)
        distances, indices = nbrs.kneighbors(embeddings)
        
        # 构建networkx图
        G = nx.Graph()
        for i in range(len(embeddings)):
            for j in range(1, self.k+1):  # 跳过自身
                neighbor_idx = indices[i][j]
                distance = distances[i][j]
                G.add_edge(i, neighbor_idx, weight=distance)
        
        self.knn_graph = G
        return G

def compute_ollivier_ricci(G, alpha=0.5, method="OTD", verbose=False):
    """
    计算 Ollivier–Ricci 曲率（边曲率），并在图对象上写入属性。
    alpha: lazy random walk 的参数（常用 0.5）
    method: 'OTD'（默认，速度快）或 'OT'（更精确但慢）
    """
    orc = OllivierRicci(G, alpha=alpha, method=method, verbose=verbose)
    orc.compute_ricci_curvature()
    # 结果在 G.edges[u, v]['ricciCurvature'] 中
    return orc.G

def edge_to_node_curvature(G, agg="mean"):
    """
    将边曲率聚合为点曲率（局部曲率）。
    agg: 'mean' 或 'median' 均可
    返回：长度为 |V| 的节点曲率数组
    """
    curv_by_node = np.zeros(G.number_of_nodes(), dtype=float)
    for n in G.nodes():
        inc_edges = list(G.edges(n, data=True))
        if not inc_edges:
            curv_by_node[n] = np.nan
            continue
        vals = [d.get('ricciCurvature', np.nan) for (_, _, d) in inc_edges]
        if agg == "median":
            curv_by_node[n] = np.nanmedian(vals)
        else:
            curv_by_node[n] = np.nanmean(vals)
    return curv_by_node

model_name = "qwen2.5-1.5b"
dataset_name = "test"
embedding_types = "embedding"
save_dir = "./results"
viz_type = "histogram"

text="apple apple apple apple apple apple apple apple apple apple apple apple apple apple apple"
extractor = EmbeddingExtractor(model_name)
node_curv, edge_curv = [], []
embeddings = extractor.extract_embeddings(text)

print(f"embedding length: {len(embeddings)}")
# embeddings_unique = np.unique(embeddings, axis=0)
# print(f"unique embedding length: {len(embeddings_unique)}")

print("Building KNN graph")
graph = KNNGraphBuilder(k=K_NEIGHBORS)
knn_graph = graph.build_knn_graph(embeddings)

# 4. 计算Ollivier-Ricci曲率
print("Calculating Ollivier-Ricci curvature")
G = compute_ollivier_ricci(knn_graph, alpha=0.5, method="OTD", verbose=True)
text_edge_curv = [d.get("ricciCurvature", np.nan) for _, _, d in G.edges(data=True)]
text_node_curv = edge_to_node_curvature(G, agg="median")

node_curv.extend(text_node_curv)
edge_curv.extend(text_edge_curv)
viz = Visualization(save_dir=save_dir)
if viz_type == "histogram":
    # viz.plot_histogram(
    #     model_name=model_name,
    #     dataset_name=dataset_name,
    #     curvatures=node_curv,
    #     embedding_type="embedding node_curvature",
    # )
    viz.plot_histogram(
        model_name=model_name,
        dataset_name=dataset_name,
        curvatures=edge_curv,
        embedding_type="embedding edge_curvature",
    )