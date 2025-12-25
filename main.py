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


# 数据集配置（适配各仓库的实际split和字段名）
DATASET_CONFIGS = {
    # 1. gsm8k：数学应用题，官方split为train/test，text_col=question
    "gsm8k": {
        "loader": lambda: load_dataset("gsm8k", "main")["test"],
        "text_col": "question"
    },
    # 2. 30
    "aime2025": {
        "loader": lambda: load_dataset("math-ai/aime25")["test"],
        "text_col": "problem"
    },
    # 3. math500：HuggingFaceH4/MATH-500 仅含train split（共500条），text_col=problem
    "math500": {
        "loader": lambda: load_dataset("HuggingFaceH4/MATH-500")["test"],  # 无需test[:500]，本身只有500条
        "text_col": "problem"
    },
    # 4. 12k test
    "mmlu": {
        "loader": lambda: load_dataset("TIGER-Lab/MMLU-Pro")["test"],
        "text_col": "question"
    },
    # 5. 687 test
    "strategyqa": {
        "loader": lambda: load_dataset("ChilleD/StrategyQA")["test"],
        "text_col": "question"
    },
    # 6. v6
    "livecodebench": {
        "loader": lambda: load_dataset("json", data_files=os.path.join("dataset", "LiveCodeBench.jsonl"))['train'],  
        "text_col": "question_content"
    },
    # 7. MATH （5 level, 1 easy 5 hard)
    "math": {
        "loader": lambda: load_dataset("HuggingFaceH4/MATH-500")["test"],
        "text_col": "problem",
        "level": "level"
    },
    "math500-1": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-1/"),
        "text_col": "problem"
    },
    "math500-2": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-2/"),
        "text_col": "problem"
    },
    "math500-3": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-3/"),
        "text_col": "problem"
    },
    "math500-4": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-4/"),
        "text_col": "problem"
    },
    "math500-5": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-5/"),
        "text_col": "problem"
    },
    # 8 proverqa
    "proverqa-easy": {
        "loader": lambda: load_dataset("opendatalab/ProverQA", data_files="dev/easy.json", split="train"), 
        "text_col": "question"
    },
    "proverqa-medium": {
        "loader": lambda: load_dataset("opendatalab/ProverQA", data_files="dev/medium.json", split="train"), 
        "text_col": "question"
    },
    "proverqa-hard": {
        "loader": lambda: load_dataset("opendatalab/ProverQA", data_files="dev/hard.json", split="train"), 
        "text_col": "question"
    } 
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

def main():
    parser = argparse.ArgumentParser(description="Ollivier-Ricci Curvature Analysis for Language Models")
    parser.add_argument("--model_names", nargs="+", required=True)
    parser.add_argument("--dataset_names", nargs="+", required=True)
    parser.add_argument("--embedding_types", required=False)
    parser.add_argument("--save_dir", default="./results")
    parser.add_argument("--viz_type", help="[histogram, model_comparison, dataset_comparison]", default="histogram")
    parser.add_argument("--sample_num", type=int, default=2)
    parser.add_argument("--save_cur", action="store_true")

    args = parser.parse_args()
    model_names = args.model_names
    dataset_names = args.dataset_names
    embedding_types = args.embedding_types
    save_dir = args.save_dir
    viz_type = args.viz_type
    sample_num = args.sample_num
    save_cur = args.save_cur

    """主流程"""
    # 创建输出目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 初始化比较图结果存储
    edge_comparison_results = []
    node_comparison_results = []
    
    # 遍历所有模型和数据集的组合
    for model_name in model_names:
        for dataset_name in dataset_names:
            print(f"\n{'='*50}")
            print(f"Processing model: {model_name} on dataset: {dataset_name}")
            print(f"{'='*50}")
            
            # 1. 加载数据集
            print(f"Loading dataset: {dataset_name}")
            dataset_config = DATASET_CONFIGS[dataset_name]
            dataset = dataset_config["loader"]()
   
            texts = dataset[dataset_config["text_col"]]
            texts = [str(t) for t in texts if t is not None]# 过滤空文本
            if sample_num is not None and sample_num > 0:
                take_num = min(sample_num, len(texts))
                texts = texts[:take_num]
                print(f"截取样本：指定{sample_num}个 → 实际取{take_num}个（总有效样本：{len(dataset)}）")
            else:
                print(f"取全部有效样本：{len(texts)}个")
            
            print(f"Extracting embeddings for model: {model_name}")
            extractor = EmbeddingExtractor(model_name)
            node_curv, edge_curv = [], []
            for text in tqdm(texts):
                embeddings = extractor.extract_embeddings(text)

                print(f"embedding length: {len(embeddings)}")
                embeddings_unique = np.unique(embeddings, axis=0)
                print(f"unique embedding length: {len(embeddings_unique)}")

                print("Building KNN graph")
                graph = KNNGraphBuilder(k=K_NEIGHBORS)
                knn_graph = graph.build_knn_graph(embeddings_unique)
            
                # 4. 计算Ollivier-Ricci曲率
                print("Calculating Ollivier-Ricci curvature")
                G = compute_ollivier_ricci(knn_graph, alpha=0.5, method="OTD", verbose=True)
                text_edge_curv = [d.get("ricciCurvature", np.nan) for _, _, d in G.edges(data=True)]
                text_node_curv = edge_to_node_curvature(G, agg="median")
            
                node_curv.extend(text_node_curv)
                edge_curv.extend(text_edge_curv)

            if save_cur:
                curv_data = {
                    "node_curv": node_curv,
                    "edge_curv": edge_curv,
                    "model_name": model_name,
                    "dataset_name": dataset_name,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }

                # 构造保存文件名
                curv_filename = f"{model_name.replace('/', '_')}_{dataset_name}_curv_data.pkl"
                curv_save_path = os.path.join(save_dir, curv_filename)

                # 保存数据
                try:
                    with open(curv_save_path, 'wb') as f:
                        pickle.dump(curv_data, f)
                    print(f"曲率数据已保存至: {curv_save_path}")
                except Exception as e:
                    print(f"保存曲率数据时出错: {str(e)}")
                    
            curv_length_info = {
                "model_name": model_name,
                "dataset_name": dataset_name,
                "node_curv_length": len(node_curv),
                "edge_curv_length": len(edge_curv),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            node_curv_results = {
                "mean": np.nanmean(node_curv),    # 均值（忽略NaN）
                "median": np.nanmedian(node_curv),# 中位数（忽略NaN）
                "std_curvature": np.nanstd(node_curv),  # 标准差（忽略NaN）
                "min_curvature": np.nanmin(node_curv),  # 最小值（忽略NaN）
                "max_curvature": np.nanmax(node_curv)
            }
            save_file = os.path.join(save_dir, "curvature.log")

            # 构造写入内容（易读的字符串格式）
            write_content = (
                f"[{curv_length_info['timestamp']}] "
                f"Model: {curv_length_info['model_name']} | "
                f"Dataset: {curv_length_info['dataset_name']} | "
                f"Node Curv Length: {curv_length_info['node_curv_length']} | "
                f"Edge Curv Length: {curv_length_info['edge_curv_length']}\n"
                f"node_curv mean: {node_curv_results['mean']:.4f} | "
                f"median: {node_curv_results['median']:.4f} | "
                f"std_curvature: {node_curv_results['std_curvature']:.4f} | "
                f"min_curvature: {node_curv_results['min_curvature']:.4f} | "
                f"max_curvature: {node_curv_results['max_curvature']:.4f}\n"
            )


            try:
                with open(save_file, "a", encoding="utf-8") as f:
                    f.write(write_content)
                print(f"save：{save_file}")
            except Exception as e:
                print(f"save error：{str(e)}")

            # 5. 可视化
            viz = Visualization(save_dir=save_dir)
            if viz_type == "histogram":
                viz.plot_histogram(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    curvatures=node_curv,
                    embedding_type="embedding node_curvature",
                )
                viz.plot_histogram(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    curvatures=edge_curv,
                    embedding_type="embedding edge_curvature",
                )
            
            # 收集比较图所需数据
            edge_comparison_results.append((model_name, dataset_name, edge_curv))
            node_comparison_results.append((model_name, dataset_name, node_curv))
    
    # 生成比较图
    if viz_type in ["model_comparison", "dataset_comparison"]:
        viz = Visualization(save_dir=save_dir)
        
        if viz_type == "model_comparison":
            # 按数据集分组生成比较图
            datasets = set([result[1] for result in edge_comparison_results])
            for dataset_name in datasets:
                # 筛选该数据集的所有模型结果
                edge_results = [result for result in edge_comparison_results if result[1] == dataset_name]
                node_results = [result for result in node_comparison_results if result[1] == dataset_name]
                
                # if edge_results:
                #     viz.plot_comparison_model(
                #         orc_results=edge_results,
                #         embedding_type="embedding edge_curvature",
                #         bins="fd"
                #     )
                
                if node_results:
                    viz.plot_comparison_model(
                        orc_results=node_results,
                        embedding_type="embedding node_curvature",
                        bins="fd"
                    )
        
        elif viz_type == "dataset_comparison":
            # 按模型分组生成比较图
            models = set([result[0] for result in edge_comparison_results])
            for model_name in models:
                # 筛选该模型的所有数据集结果
                edge_results = [result for result in edge_comparison_results if result[0] == model_name]
                node_results = [result for result in node_comparison_results if result[0] == model_name]
                if node_results:
                    viz.plot_comparison_dataset(
                        orc_results=node_results,
                        embedding_type="embedding node_curvature",
                        bins="fd"
                    )
                if edge_results:
                    viz.plot_comparison_dataset(
                        orc_results=edge_results,
                        embedding_type="embedding edge_curvature",
                        bins=30
                    )
                
                

if __name__ == "__main__":
    main()
    