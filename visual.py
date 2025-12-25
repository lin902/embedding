import os
import time
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

class Visualization:
    def __init__(self, save_dir="./curvature_results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_histogram(self, curvatures, model_name, dataset_name, embedding_type="embedding", bins=25, kde=False):
        """绘制ORC分布直方图"""
        curvatures = np.asarray(curvatures)
        valid_curv = curvatures[~np.isnan(curvatures)]  # 过滤NaN
        
        if len(valid_curv) == 0:
            print("无有效曲率值，跳过绘图")
            return None
        
        plt.figure(figsize=(8, 6))
        sns.histplot(valid_curv, bins=bins, stat="probability", color="#377eb8", edgecolor="white")
        if kde:
            sns.kdeplot(valid_curv, color="#F58518", linewidth=2, bw_adjust=0.01)
        plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
        plt.ylabel("Density")
        plt.title(f"ORC Distribution - {model_name} ({embedding_type}) on {dataset_name}")
        
        stat_results = {
            "mean_kappa": np.nanmean(curvatures),    # 均值（忽略NaN）
            "median_kappa": np.nanmedian(curvatures),# 中位数（忽略NaN）
            "std_curvature": np.nanstd(curvatures),  # 标准差（忽略NaN）
            "min_curvature": np.nanmin(curvatures),  # 最小值（忽略NaN）
            "max_curvature": np.nanmax(curvatures)
        }
        
        plt.axvline(stat_results["mean_kappa"], color="#4daf4a", linestyle='--', label=f'Mean: {stat_results["mean_kappa"]:.4f}')
        plt.axvline(stat_results["median_kappa"], color="#e41a1c", linestyle='--', label=f'Median: {stat_results["median_kappa"]:.4f}')
        plt.legend()  
        plt.tight_layout()
        
        print("=== 曲率统计结果 ===")
        save_file = os.path.join(self.save_dir, "curvature.log")
        try:
            with open(save_file, "a", encoding="utf-8") as f:
                f.write(embedding_type + str(stat_results) + "\n")
            print(f"save：{save_file}")
        except Exception as e:
            print(f"save error：{str(e)}")
            
        # 保存图像
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"{model_name.replace('/', '_')}_{embedding_type}_{dataset_name}orc_histogram_{timestamp}{bins}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"直方图已保存至: {save_path}")
        plt.close()
    
    def plot_comparison_model(self, orc_results, embedding_type, bins=20):
        """绘制不同模型/数据集的ORC分布对比图"""
        plt.figure(figsize=(10, 8))
        
        colors = ['#377eb8', '#e41a1c', '#4daf4a',  '#a65628', "#2cd1aa",'#984ea3', '#ff7f00']
            
        all_curvatures = []
        for _, _, curvatures in orc_results:
            all_curvatures.extend(curvatures)  # 合并所有曲率值
        all_curvatures = np.array(all_curvatures)
        
        if bins == "fd":
            bins_opt = np.histogram_bin_edges(all_curvatures, bins="fd")
            print(f"FD规则自动生成的bins数量：{len(bins_opt)-1}")
        else:
            bins_opt = bins
        
        for i, (model_name, dataset_name, curvatures) in enumerate(orc_results):
            color = colors[i % len(colors)]
            sns.histplot(
                curvatures,
                bins=bins_opt,          # 使用统一的最优bins
                stat="density",         # 对应原plt.hist的density=True（概率密度，面积和=1）
                alpha=0.6,              # 保留原有透明度
                color=color,            # 保留原有配色
                label=f"{model_name}",# 保留数据集标签
                edgecolor="white",      # 增加白色边缘，提升可读性
                linewidth=0.8           # 边缘线宽度，优化视觉效果
            )
            mean = np.nanmean(curvatures)
            plt.axvline(mean, color=color, linestyle='--', label=f'Mean: {mean:.4f}')
            
        plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
        plt.ylabel("Density")
        plt.title(f"ORC Distribution Comparison on {dataset_name} with different models({embedding_type})")
        plt.legend()
        plt.tight_layout()
        
        # 保存图像
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_comparison_{embedding_type}{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"对比图已保存至: {save_path}")
        plt.close()

    def plot_comparison_dataset(self, orc_results, embedding_type, bins=20):
        """绘制不同模型/数据集的ORC分布对比图"""
        plt.figure(figsize=(10, 8))
        
        colors = [ '#4daf4a', '#377eb8', '#e41a1c', '#a65628', '#984ea3',"#2cd1aa", '#ff7f00']
        
        all_curvatures = []
        for _, _, curvatures in orc_results:
            all_curvatures.extend(curvatures)  # 合并所有曲率值
        all_curvatures = np.array(all_curvatures)
        
        if bins == "fd":
            bins_opt = np.histogram_bin_edges(all_curvatures, bins="fd")
            print(f"FD规则自动生成的bins数量：{len(bins_opt)-1}")
        else:
            bins_opt = bins
        
        for i, (model_name, dataset_name, curvatures) in enumerate(orc_results):
            color = colors[i % len(colors)]
            sns.histplot(
                curvatures,
                bins=bins_opt,          # 使用统一的最优bins
                stat="density",         # 对应原plt.hist的density=True（概率密度，面积和=1）
                alpha=0.6,              # 保留原有透明度
                color=color,            # 保留原有配色
                label=f"{dataset_name}",# 保留数据集标签
                edgecolor="white",      # 增加白色边缘，提升可读性
                linewidth=0.8           # 边缘线宽度，优化视觉效果
            )
            mean = np.nanmean(curvatures)
            plt.axvline(mean, color=color, linestyle='--', label=f'Mean: {mean:.4f}')

        plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
        plt.ylabel("Density")
        plt.title(f"ORC Distribution Comparison of {model_name} on different datasets({embedding_type})")
        plt.legend()
        plt.tight_layout()
        
        # 保存图像
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_comparison_{embedding_type}{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"对比图已保存至: {save_path}")
        plt.close()
    
    def save_statistics(self, orc_results, embedding_type):
        """保存ORC统计信息到文件"""
        stats = []
        
        for model_name, dataset_name, curvatures in orc_results:
            mean_kappa = np.nanmean(curvatures)
            median_kappa = np.nanmedian(curvatures)
            std_kappa = np.nanstd(curvatures)
            min_kappa = np.nanmin(curvatures)
            max_kappa = np.nanmax(curvatures)
            
            stats.append({
                "model": model_name,
                "dataset": dataset_name,
                "embedding_type": embedding_type,
                "mean": mean_kappa,
                "median": median_kappa,
                "std": std_kappa,
                "min": min_kappa,
                "max": max_kappa,
                "count": len(curvatures)
            })
        
        # 保存到CSV文件
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_statistics_{embedding_type}{timestamp}.csv"
        save_path = os.path.join(self.save_dir, filename)
        
        with open(save_path, "w") as f:
            # 写入表头
            f.write("model,dataset,embedding_type,mean,median,std,min,max,count\n")
            
            # 写入数据
            for stat in stats:
                f.write(f"{stat['model']},{stat['dataset']},{stat['embedding_type']},{stat['mean']},{stat['median']},{stat['std']},{stat['min']},{stat['max']},{stat['count']}\n")
        
        print(f"统计信息已保存至: {save_path}")

    def plot_histogram_from_file(self, file_path, bins=25, kde=False):
        curv_data = self.load_curvature_data(file_path)
        if curv_data is None:
            return
        
        # 绘制节点曲率直方图
        self.plot_histogram(
            curvatures=curv_data["node_curv"],
            model_name=curv_data["model_name"],
            dataset_name=curv_data["dataset_name"],
            embedding_type="embedding node_curvature",
            bins=bins,
            kde=kde
        )
        
        # 绘制边曲率直方图
        self.plot_histogram(
            curvatures=curv_data["edge_curv"],
            model_name=curv_data["model_name"],
            dataset_name=curv_data["dataset_name"],
            embedding_type="embedding edge_curvature",
            bins=bins,
            kde=kde
        )

       