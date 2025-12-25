import os
from modelscope.hub.snapshot_download import snapshot_download

# 基础镜像配置（若已全局配置可省略）
os.environ["MODELSCOPE_CDN_DOMAIN"] = "https://mirror.modelscope.cn"
os.environ["MODELSCOPE_API_ENDPOINT"] = "https://api.modelscope.cn"
# help(snapshot_download)

model_dir = snapshot_download(
    model_id='LLM-Research/Meta-Llama-3-8B-Instruct',  # 模型ID
    cache_dir=os.path.expanduser("~/.cache/modelscope"),  # ① SSD缓存路径（展开~为实际路径）
    max_workers=16,  # ② 多线程数（100M宽带=16，千兆=32，拉满带宽）
    ignore_patterns=["*.md", ".git*", "*.txt"],  # ③ 跳过无用文件（减少下载量）
    revision='master',  # ④ 指定默认版本（避免版本歧义）
    enable_file_lock=False,  # ⑤ 关闭文件锁（减少大文件下载时的锁冲突）
    local_files_only=False,  # ⑥ 优先用缓存，无缓存再下载（默认False，无需改）
    repo_type='model'  # ⑦ 明确仓库类型为模型（避免自动识别错误）
)
print(f"模型下载完成，路径：{model_dir}")