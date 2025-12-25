#!/bin/bash
set -euo pipefail  # 基础容错：遇到错误不静默、未定义变量报错、管道失败整体报错

# ===================== 配置区（按需修改）=====================
# 要顺序执行的模型列表（修正笔误：qwen2.5-7b -I → qwen2.5-7b-I）
MODEL_NAMES=(
    "qwen2.5-1.5b"
    "qwen3-4b"
    "qwen2.5-7b" 
)
# "qwen2.5-1.5b-I"
# 
# "qwen3-4b-I"
#   
# "qwen2.5-7b-I"


proverqa=(
    "proverqa-easy"
    "proverqa-medium"
    "proverqa-hard"
)
MATH=(
    "math500-1"
    "math500-2"
    "math500-3"
    "math500-4"
    "math500-5"
)
DATASET_NAMES=("math500-5")  #${proverqa[@]}

# 固定参数：可视化类型 model_comparison dataset_comparison
VIZ_TYPE="dataset_comparison"
# Python 路径（若服务器有多个Python版本，需指定绝对路径）
PYTHON_CMD="python"
# 主脚本路径（若main.py不在当前目录，需指定绝对路径）
MAIN_SCRIPT="main.py"
# 失败是否终止（true=某个模型失败则停止，false=失败继续执行下一个）
STOP_ON_FAIL="false"
SAMPLE_NUM=40

# ===================== 执行逻辑 =====================
echo -e "\n===== 开始顺序执行模型任务 =====\n"
echo "执行配置："
echo "  模型列表：${MODEL_NAMES[*]}"
echo "  数据集列表：${DATASET_NAMES[*]}"  # 打印所有数据集
echo "  可视化类型：$VIZ_TYPE"
echo "  Python路径：$PYTHON_CMD"
echo "  主脚本：$MAIN_SCRIPT"
echo -e "=================================\n"

# 遍历模型列表，顺序执行
for model in "${MODEL_NAMES[@]}"; do
    # 打印当前执行的模型（带时间戳，方便排查）
    echo -e "\n[$(date +'%Y-%m-%d %H:%M:%S')] 开始执行模型：$model"
    
    # 🌟 核心：正确传递多个数据集参数（用[@]展开数组，每个元素是独立参数）
    CMD=(
        "$PYTHON_CMD" "$MAIN_SCRIPT"
        --model_names "$model"
        --dataset_names "${DATASET_NAMES[@]}"  # 展开为多个独立参数
        --viz_type "$VIZ_TYPE"
        --sample_num "$SAMPLE_NUM"
    )
    
    # 打印执行命令（方便调试）
    echo "执行命令：${CMD[*]}"
    
    # 执行命令并捕获退出码（用"${CMD[@]}"保证参数正确解析）
    "${CMD[@]}"
    exit_code=$?
    
    # 判断执行结果
    if [ $exit_code -eq 0 ]; then
        echo -e "[$(date +'%Y-%m-%d %H:%M:%S')] ✅ 模型 $model 执行成功"
    else
        echo -e "[$(date +'%Y-%m-%d %H:%M:%S')] ❌ 模型 $model 执行失败（退出码：$exit_code）"
        # 若配置了失败终止，则退出脚本
        if [ "$STOP_ON_FAIL" = "true" ]; then
            echo -e "\n===== 任务终止：模型 $model 执行失败 =====\n"
            exit $exit_code
        fi
    fi
done

# 所有模型执行完成
echo -e "\n===== ✅ 所有模型顺序执行完成 =====\n"
exit 0