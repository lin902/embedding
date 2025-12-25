import os
from datasets import load_dataset, concatenate_datasets, load_from_disk, Dataset

DATASET_NAME = "HuggingFaceH4/MATH-500"
SPLIT = "test"  # 对应你原配置的["test"]
TEXT_COL = "problem"
LEVEL_COL = "level"  # MATH-500中难度字段名是"level"（1-5）

# 保存路径
SAVE_ROOT = "./dataset/MATH-500"
# 要拆分的难度等级
LEVELS = [1, 2, 3, 4, 5]

def generate_and_save_proverqa():
    # 加载并添加难度列
    easy_ds = load_dataset("opendatalab/ProverQA", data_files="dev/easy.json", split="train").add_column("difficulty", ["easy"]*500)
    medium_ds = load_dataset("opendatalab/ProverQA", data_files="dev/medium.json", split="train").add_column("difficulty", ["medium"]*500)
    hard_ds = load_dataset("opendatalab/ProverQA", data_files="dev/hard.json", split="train").add_column("difficulty", ["hard"]*500)
    merged_ds = concatenate_datasets([easy_ds, medium_ds, hard_ds])
    # 保存到本地磁盘（自定义路径）
    merged_ds.save_to_disk("./dataset/proverqa_with_difficulty")

def split_math500_by_level():
    # 1. 创建保存目录（不存在则创建）
    os.makedirs(SAVE_ROOT, exist_ok=True)
    
    # 2. 加载原始MATH-500数据集
    print(f"正在加载数据集：{DATASET_NAME} (split={SPLIT})")
    math500_ds = load_dataset(DATASET_NAME)[SPLIT]
    print(f"原始数据集总样本数：{len(math500_ds)}")
    
    # 3. 遍历每个难度等级，拆分并保存
    for level in LEVELS:
        print(f"\n===== 处理难度等级：level {level} =====")
        
        # 3.1 过滤当前level的样本
        level_ds = math500_ds.filter(lambda sample: sample[LEVEL_COL] == level)
        print(f"level {level} 样本数：{len(level_ds)}")
        
        # 3.2 方式1：保存为Dataset格式（save_to_disk，兼容HuggingFace Dataset加载）
        save_dir = os.path.join(SAVE_ROOT, f"MATH-500-{level}")
        level_ds.save_to_disk(save_dir)
        print(f"✅ Dataset格式已保存到：{save_dir}")
    
    print(f"\n===== 所有难度等级拆分完成！保存根路径：{SAVE_ROOT} =====")

# ===================== 验证加载（可选） =====================
def verify_saved_data():
    print("\n===== 验证保存的数据 =====")
    for level in LEVELS:
        # 验证Dataset格式加载
        load_dir = os.path.join(SAVE_ROOT, f"MATH-500-{level}")
        ds = Dataset.load_from_disk(load_dir)
        
        print(f"level {level} - Dataset加载样本数：{len(ds)} | JSON5加载样本数：{len(samples)}")
# 执行一次保存（后续可注释掉）
# generate_and_save_proverqa()
# split_math500_by_level()


datasets_config = {
    "proverqa": {
        "loader": lambda: load_from_disk("./dataset/proverqa_with_difficulty"),  # 直接加载保存的数据集
        "text_col": "question",
        "level": "difficulty"
    },
    "math500-1": {
        "loader": lambda: Dataset.load_from_disk("./dataset/MATH-500/MATH-500-1/"),
        "text_col": "problem"
    }
}

# 后续调用loader，直接读取磁盘文件，无需重新生成难度列
# proverqa_ds = datasets_config["proverqa"]["loader"]()
math500_1_ds = datasets_config["math500-1"]["loader"]()
print(math500_1_ds[0])
# 1. 查看数据集基本信息
# print("=== 数据集基本信息 ===")
# print(f"总样本数: {len(proverqa_ds)}")
# print(f"所有字段名: {proverqa_ds.column_names}")  # 关键：看有哪些列（如question、difficulty等）
# print(f"是否为DatasetDict: {isinstance(proverqa_ds, dict)}")  # 若为DatasetDict（含train/test）需先取拆分

# # 2. 若为DatasetDict（如包含train/test），先定位到具体拆分
# if isinstance(proverqa_ds, dict):
#     print(f"数据集拆分: {list(proverqa_ds.keys())}")  # 比如['train', 'test']
#     proverqa_ds = proverqa_ds["train"]  # 取其中一个拆分（根据你的实际情况）
