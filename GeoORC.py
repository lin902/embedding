import numpy as np
import networkx as nx
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from ORC import OllivierRicci

class GeoOllivierRicciCalculator:
    """
    基于测地距离的Ollivier-Ricci曲率计算（替换ISOMAP的MDS步骤）
    流程：KNN图→测地距离→测地权重图→ORC曲率
    """
    def __init__(self, n_neighbors=20, metric="cosine", geod_method="dijkstra", 
                 geo_graph_k=15, alpha=0.5):
        # KNN图参数
        self.n_neighbors = n_neighbors    # 构建KNN图的邻居数（用于计算测地距离）
        self.metric = metric              # KNN距离度量（cosine/euclidean）
        self.geod_method = geod_method    # 测地距离计算方法（dijkstra/johnson）
        # 测地距离图参数
        self.geo_graph_k = geo_graph_k    # 测地距离图的稀疏化邻居数（避免全连接）
        # ORC曲率参数
        self.alpha = alpha                # ORC的概率分布混合系数
        
        # 中间结果存储
        self.knn_graph = None             # 原始KNN图（余弦距离权重）
        self.geod_dist = None             # 测地距离矩阵
        self.geo_graph = None             # 测地距离权重图（稀疏化）
        self.ricci_results = None         # ORC曲率结果

    def _build_knn_graph(self, X):
        """步骤1：构建带余弦/欧式权重的KNN图（用于计算测地距离）"""
        nbrs = NearestNeighbors(n_neighbors=self.n_neighbors + 1, metric=self.metric).fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        G = nx.Graph()
        for i in range(X.shape[0]):
            for j in range(1, self.n_neighbors + 1):
                neighbor_idx = indices[i][j]
                dist = distances[i][j]
                if dist > 0:
                    G.add_edge(i, neighbor_idx, weight=dist)
        self.knn_graph = G
        return G

    def _compute_geodesic_distance(self):
        """步骤2：计算KNN图上的测地距离矩阵"""
        if self.knn_graph is None:
            raise ValueError("KNN图未构建，请先调用fit方法")
        
        n_nodes = len(self.knn_graph.nodes)
        geod_dist = np.zeros((n_nodes, n_nodes))
        
        if self.geod_method == "dijkstra":
            for i in tqdm(range(n_nodes), desc="计算测地距离 (Dijkstra)"):
                dist_dict = nx.single_source_dijkstra_path_length(self.knn_graph, i, weight="weight")
                for j, d in dist_dict.items():
                    geod_dist[i][j] = d
        elif self.geod_method == "johnson":
            dist_dict = nx.johnson(self.knn_graph, weight="weight")
            for i in tqdm(range(n_nodes), desc="计算测地距离 (Johnson)"):
                for j, d in dist_dict[i].items():
                    geod_dist[i][j] = d
        else:
            raise ValueError(f"不支持的测地距离方法：{self.geod_method}")
        
        # 处理不可达节点（填充为最大距离的1.1倍）
        max_dist = np.nanmax(geod_dist[geod_dist != np.inf])
        geod_dist[geod_dist == np.inf] = max_dist * 1.1
        np.fill_diagonal(geod_dist, 0)  # 对角线置0
        
        self.geod_dist = geod_dist
        return geod_dist

    def _build_geodesic_graph(self):
        """步骤3：基于测地距离构建稀疏图（核心：避免全连接）"""
        if self.geod_dist is None:
            raise ValueError("测地距离未计算，请先完成步骤2")
        
        n_nodes = self.geod_dist.shape[0]
        G_geo = nx.Graph()
        
        # 对每个节点，保留测地距离最近的k个邻居（稀疏化）
        for i in range(n_nodes):
            # 按测地距离排序，取前k+1个（排除自身）
            geo_dist_i = self.geod_dist[i]
            nearest_idx = np.argsort(geo_dist_i)[1:self.geo_graph_k + 1]
            
            for j in nearest_idx:
                if geo_dist_i[j] > 0:  # 排除零距离
                    G_geo.add_edge(i, j, weight=geo_dist_i[j])
        
        self.geo_graph = G_geo
        return G_geo

    def _compute_ollivier_ricci(self):
        """步骤4：在测地距离图上计算Ollivier-Ricci曲率（替换原MDS）"""
        if self.geo_graph is None:
            raise ValueError("测地距离图未构建，请先完成步骤3")
        
        # 初始化ORC计算器
        orc = OllivierRicci(self.geo_graph, alpha=self.alpha, weight="weight")
        orc.compute_ricci_curvature()
        
        # 提取曲率结果
        edge_curvatures = []
        for edge in self.geo_graph.edges():
            edge_curvatures.append(orc.ricci_curvature[edge])
        
        # 统计指标
        self.ricci_results = {
            "edge_curvatures": np.array(edge_curvatures),
            "mean_curvature": np.mean(edge_curvatures),
            "std_curvature": np.std(edge_curvatures),
            "min_curvature": np.min(edge_curvatures),
            "max_curvature": np.max(edge_curvatures),
            "median_curvature": np.median(edge_curvatures)
        }
        return self.ricci_results

    def fit(self, X):
        """主方法：执行完整流程并返回ORC曲率结果"""
        # 步骤1：构建KNN图
        self._build_knn_graph(X)
        # 步骤2：计算测地距离
        self._compute_geodesic_distance()
        # 步骤3：构建测地距离稀疏图
        self._build_geodesic_graph()
        # 步骤4：计算ORC曲率（替换MDS）
        self._compute_ollivier_ricci()
        
        return self.ricci_results

# ------------------------------
# 示例：结合大模型Embedding运行
# ------------------------------
if __name__ == "__main__":
    # 1. 模拟/加载高维Embedding（替换为真实模型Embedding）
    np.random.seed(42)
    high_dim_emb = np.random.randn(500, 2048)  # 500样本，2048维（模拟Qwen2.5-1.5B）
    
    # 2. 初始化计算器（基于测地距离的ORC）
    calculator = GeoOllivierRicciCalculator(
        n_neighbors=20,       # KNN图邻居数（计算测地距离用）
        metric="cosine",      # KNN用余弦距离
        geod_method="dijkstra",# 测地距离计算方法
        geo_graph_k=15,       # 测地距离图的稀疏化邻居数
        alpha=0.5             # ORC的alpha参数
    )
    
    # 3. 执行计算
    ricci_results = calculator.fit(high_dim_emb)
    
    # 4. 输出结果
    print("===== 基于测地距离的Ollivier-Ricci曲率结果 =====")
    print(f"平均曲率：{ricci_results['mean_curvature']:.4f}")
    print(f"曲率标准差：{ricci_results['std_curvature']:.4f}")
    print(f"最小曲率：{ricci_results['min_curvature']:.4f}")
    print(f"最大曲率：{ricci_results['max_curvature']:.4f}")
    print(f"中位数曲率：{ricci_results['median_curvature']:.4f}")
    
    # 5. 保存结果
    np.savez(
        "geo_based_ricci_results.npz",
        **ricci_results,
        geod_dist=calculator.geod_dist  # 同时保存测地距离矩阵
    )