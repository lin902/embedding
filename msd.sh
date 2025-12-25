#!/usr/bin/env bash
# Color definitions
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m' # No Color

trap 'printf "${YELLOW}\nDownload interrupted. You can resume by re-running the command.\n${NC}"; exit 1' INT

display_help() {
    cat << EOF
Usage:
  msd <REPO_ID> [--include include_pattern1 include_pattern2 ...] [--exclude exclude_pattern1 exclude_pattern2 ...] [--ms_token token] [--tool aria2c|wget] [-x threads] [-j jobs] [--ms_type model|dataset] [--local-dir path] [--revision rev]

Description:
  Downloads a model or dataset from ModelScope using the provided repo ID.

Arguments:
  REPO_ID         The ModelScope repo ID (Required)
                  Format: 'org_name/repo_name' (e.g., LLM-Research/Llama-3.1-8B-Instruct)
Options:
  include/exclude_pattern The patterns to match against file path, supports wildcard characters.
                  e.g., '--exclude *.safetensor *.md', '--include vae/*'.
  --ms_token      (Optional) ModelScope token for authentication (get from https://www.modelscope.cn/usercenter/tokens).
  --tool          (Optional) Download tool to use: aria2c (default) or wget.
  -x              (Optional) Number of download threads for aria2c (default: 4).
  -j              (Optional) Number of concurrent downloads for aria2c (default: 5).
  --ms_type       (Optional) Flag to indicate repo type: model (default) or dataset.
  --local-dir     (Optional) Directory path to store the downloaded data.
                             Defaults to the current directory with a subdirectory named 'repo_name'.
  --revision      (Optional) Model/Dataset revision to download (default: master).

Example:
  msd LLM-Research/Llama-3.1-8B-Instruct
  msd bigscience/bloom-560m --exclude *.safetensors -x 16
  msd meta-llama/Llama-2-7b --ms_token mytoken -x 16 -j 10
  msd lavita/medical-qa-shared-task-v1-toy --ms_type dataset
  msd bartowski/Phi-3.5-mini-instruct-exl2 --revision master
EOF
    exit 1
}

[[ -z "$1" || "$1" =~ ^-h || "$1" =~ ^--help ]] && display_help

REPO_ID=$1
shift

# Default values (替换HF为ModelScope核心配置)
TOOL="aria2c"
THREADS=4
CONCURRENT=5
# ModelScope国内镜像端点（核心提速）
MS_ENDPOINT=${MS_ENDPOINT:-"https://mirror.modelscope.cn"}
# ModelScope API端点（获取文件列表）
MS_API_ENDPOINT="https://api.modelscope.cn/v1"
INCLUDE_PATTERNS=()
EXCLUDE_PATTERNS=()
REVISION="master"
# 默认仓库类型为model
MS_TYPE="model"

# 保留原有的数字验证逻辑
validate_number() {
    [[ "$2" =~ ^[1-9][0-9]*$ && "$2" -le "$3" ]] || { printf "${RED}[Error] $1 must be 1-$3${NC}\n"; exit 1; }
}

# 修改参数解析：去掉HF的username/token，新增ModelScope的token和类型
while [[ $# -gt 0 ]]; do
    case $1 in
        --include) shift; while [[ $# -gt 0 && ! ($1 =~ ^--) && ! ($1 =~ ^-[^-]) ]]; do INCLUDE_PATTERNS+=("$1"); shift; done ;;
        --exclude) shift; while [[ $# -gt 0 && ! ($1 =~ ^--) && ! ($1 =~ ^-[^-]) ]]; do EXCLUDE_PATTERNS+=("$1"); shift; done ;;
        --ms_token) MS_TOKEN="$2"; shift 2 ;;  # ModelScope token
        --tool)
            case $2 in
                aria2c|wget)
                    TOOL="$2"
                    ;;
                *)
                    printf "%b[Error] Invalid tool. Use 'aria2c' or 'wget'.%b\n" "$RED" "$NC"
                    exit 1
                    ;;
            esac
            shift 2
            ;;
        -x) validate_number "threads (-x)" "$2" 32; THREADS="$2"; shift 2 ;;  # 放宽线程上限到32（适配ModelScope大文件）
        -j) validate_number "concurrent downloads (-j)" "$2" 20; CONCURRENT="$2"; shift 2 ;;  # 放宽并发上限到20
        --ms_type)  # ModelScope仓库类型（model/dataset）
            case $2 in
                model|dataset)
                    MS_TYPE="$2"
                    ;;
                *)
                    printf "%b[Error] Invalid repo type. Use 'model' or 'dataset'.%b\n" "$RED" "$NC"
                    exit 1
                    ;;
            esac
            shift 2
            ;;
        --local-dir) LOCAL_DIR="$2"; shift 2 ;;
        --revision) REVISION="$2"; shift 2 ;;
        *) display_help ;;
    esac
done

# 生成命令字符串（适配ModelScope参数）
generate_command_string() {
    local cmd_string="REPO_ID=$REPO_ID"
    cmd_string+=" TOOL=$TOOL"
    cmd_string+=" INCLUDE_PATTERNS=${INCLUDE_PATTERNS[*]}"
    cmd_string+=" EXCLUDE_PATTERNS=${EXCLUDE_PATTERNS[*]}"
    cmd_string+=" MS_TYPE=${MS_TYPE:-model}"
    cmd_string+=" MS_TOKEN=${MS_TOKEN:-}"
    cmd_string+=" MS_ENDPOINT=${MS_ENDPOINT:-}"
    cmd_string+=" REVISION=$REVISION"
    echo "$cmd_string"
}

# 保留原有的命令检查逻辑
check_command() {
    if ! command -v $1 &>/dev/null; then
        printf "%b%s is not installed. Please install it first.%b\n" "$RED" "$1" "$NC"
        exit 1
    fi
}

check_command curl; check_command "$TOOL"

# 本地目录逻辑（和原脚本一致）
LOCAL_DIR="${LOCAL_DIR:-${REPO_ID#*/}}"
mkdir -p "$LOCAL_DIR/.msd"  # 替换.hfd为.msd

# ModelScope文件列表API路径（核心改动）
if [[ "$MS_TYPE" == "dataset" ]]; then
    # ModelScope数据集文件列表API
    METADATA_API_PATH="datasets/$REPO_ID/files"
    # ModelScope下载链接路径（数据集）
    DOWNLOAD_API_PATH="datasets/$REPO_ID"
    CUT_DIRS=5
else
    # ModelScope模型文件列表API
    METADATA_API_PATH="models/$REPO_ID/files"
    # ModelScope下载链接路径（模型）
    DOWNLOAD_API_PATH="$REPO_ID"
    CUT_DIRS=4
fi

# 构造ModelScope文件列表API URL
API_URL="$MS_API_ENDPOINT/$METADATA_API_PATH?revision=$REVISION"

METADATA_FILE="$LOCAL_DIR/.msd/repo_metadata.json"  # 替换.hfd为.msd

# 【核心】获取ModelScope仓库文件列表（替换HF的metadata逻辑）
fetch_and_save_metadata() {
    # ModelScope认证header（仅token即可，无需username）
    local auth_header=""
    if [[ -n "$MS_TOKEN" ]]; then
        auth_header="-H 'Authorization: Bearer $MS_TOKEN'"
    fi
    # 执行curl获取文件列表
    status_code=$(curl -L -s -w "%{http_code}" -o "$METADATA_FILE" \
        ${MS_TOKEN:+-H "Authorization: Bearer $MS_TOKEN"} \
        -H "Content-Type: application/json" \
        "$API_URL")
    RESPONSE=$(cat "$METADATA_FILE")
    if [ "$status_code" -eq 200 ]; then
        printf "%s\n" "$RESPONSE"
    else
        printf "%b[Error] Failed to fetch metadata from $API_URL. HTTP status code: $status_code.%b\n$RESPONSE\n" "${RED}" "${NC}" >&2
        rm -f $METADATA_FILE
        exit 1
    fi
}

# ModelScope认证检查（仅检查token，无需username）
check_authentication() {
    local response="$1"
    # 检查是否返回401/403（无权限）
    if echo "$response" | grep -q '"code":401\|"code":403' && [[ -z "$MS_TOKEN" ]]; then
        printf "${RED}The repository requires authentication, but --ms_token is not passed. Please get token from https://www.modelscope.cn/usercenter/tokens.\nExiting.\n${NC}"
        exit 1
    fi
}

# 获取/缓存文件列表
if [[ ! -f "$METADATA_FILE" ]]; then
    printf "%bFetching repo metadata from ModelScope...%b\n" "$YELLOW" "$NC"
    RESPONSE=$(fetch_and_save_metadata) || exit 1
    check_authentication "$RESPONSE"
else
    printf "%bUsing cached metadata: $METADATA_FILE%b\n" "$GREEN" "$NC"
    RESPONSE=$(cat "$METADATA_FILE")
    check_authentication "$RESPONSE"
fi

# 检查是否需要重新生成文件列表（替换.hfd为.msd）
should_regenerate_filelist() {
    local command_file="$LOCAL_DIR/.msd/last_download_command"
    local current_command=$(generate_command_string)
    
    if [[ ! -f "$LOCAL_DIR/$fileslist_file" ]]; then
        echo "$current_command" > "$command_file"
        return 0
    fi
    
    if [[ ! -f "$command_file" ]]; then
        echo "$current_command" > "$command_file"
        return 0
    fi
    
    local saved_command=$(cat "$command_file")
    if [[ "$current_command" != "$saved_command" ]]; then
        echo "$current_command" > "$command_file"
        return 0
    fi
    
    return 1
}

fileslist_file=".msd/${TOOL}_urls.txt"  # 替换.hfd为.msd

# 生成ModelScope下载链接（核心改动）
if should_regenerate_filelist; then
    [[ -f "$LOCAL_DIR/$fileslist_file" ]] && rm "$LOCAL_DIR/$fileslist_file"
    
    printf "%bGenerating file list for ModelScope...%b\n" "$YELLOW" "$NC"
    
    # 转换过滤规则为正则（和原脚本一致）
    INCLUDE_REGEX=""
    EXCLUDE_REGEX=""
    if ((${#INCLUDE_PATTERNS[@]})); then
        INCLUDE_REGEX=$(printf '%s\n' "${INCLUDE_PATTERNS[@]}" | sed 's/\./\\./g; s/\*/.*/g' | paste -sd '|' -)
    fi
    if ((${#EXCLUDE_PATTERNS[@]})); then
        EXCLUDE_REGEX=$(printf '%s\n' "${EXCLUDE_PATTERNS[@]}" | sed 's/\./\\./g; s/\*/.*/g' | paste -sd '|' -)
    fi

    # 解析ModelScope文件列表（优先用jq，兼容grep/awk）
    if command -v jq &>/dev/null; then
        process_with_jq() {
            if [[ "$TOOL" == "aria2c" ]]; then
                printf "%s" "$RESPONSE" | jq -r \
                    --arg endpoint "$MS_ENDPOINT" \
                    --arg repo_id "$DOWNLOAD_API_PATH" \
                    --arg token "$MS_TOKEN" \
                    --arg include_regex "$INCLUDE_REGEX" \
                    --arg exclude_regex "$EXCLUDE_REGEX" \
                    --arg revision "$REVISION" \
                    '
                    .data[]  # ModelScope返回的文件列表在.data字段
                    | select(
                        .path != null and .type == "file"  # 仅选文件，排除目录
                        and ($include_regex == "" or (.path | test($include_regex)))
                        and ($exclude_regex == "" or (.path | test($exclude_regex) | not))
                      )
                    | [
                        # ModelScope镜像下载链接格式（核心）
                        ($endpoint + "/" + $repo_id + "/resolve/" + $revision + "/" + .path),
                        " dir=" + (.path | split("/")[:-1] | join("/")),
                        " out=" + (.path | split("/")[-1]),
                        if $token != "" then " header=Authorization: Bearer " + $token else empty end,
                        ""
                      ]
                    | join("\n")
                    '
            else
                printf "%s" "$RESPONSE" | jq -r \
                    --arg endpoint "$MS_ENDPOINT" \
                    --arg repo_id "$DOWNLOAD_API_PATH" \
                    --arg include_regex "$INCLUDE_REGEX" \
                    --arg exclude_regex "$EXCLUDE_REGEX" \
                    --arg revision "$REVISION" \
                    '
                    .data[]
                    | select(
                        .path != null and .type == "file"
                        and ($include_regex == "" or (.path | test($include_regex)))
                        and ($exclude_regex == "" or (.path | test($exclude_regex) | not))
                      )
                    | ($endpoint + "/" + $repo_id + "/resolve/" + $revision + "/" + .path)
                    '
            fi
        }
        result=$(process_with_jq)
        printf "%s\n" "$result" > "$LOCAL_DIR/$fileslist_file"
    else
        printf "%b[Warning] jq not installed, using grep/awk for parsing (slower). Install jq first: sudo apt install jq%b\n" "$YELLOW" "$NC"
        process_with_grep_awk() {
            local include_pattern=""
            local exclude_pattern=""
            local output=""
            
            if ((${#INCLUDE_PATTERNS[@]})); then
                include_pattern=$(printf '%s\n' "${INCLUDE_PATTERNS[@]}" | sed 's/\./\\./g; s/\*/.*/g' | paste -sd '|' -)
            fi
            if ((${#EXCLUDE_PATTERNS[@]})); then
                exclude_pattern=$(printf '%s\n' "${EXCLUDE_PATTERNS[@]}" | sed 's/\./\\./g; s/\*/.*/g' | paste -sd '|' -)
            fi

            # 提取ModelScope文件路径（.data[]中的path字段）
            local files=$(printf '%s' "$RESPONSE" | grep -o '"path":"[^"]*"' | awk -F'"' '{print $4}')
            # 过滤目录（仅保留文件）
            files=$(printf '%s\n' "$files" | grep -v '/$')
            
            if [[ -n "$include_pattern" ]]; then
                files=$(printf '%s\n' "$files" | grep -E "$include_pattern")
            fi
            if [[ -n "$exclude_pattern" ]]; then
                files=$(printf '%s\n' "$files" | grep -vE "$exclude_pattern")
            fi

            while IFS= read -r file; do
                if [[ -n "$file" ]]; then
                    if [[ "$TOOL" == "aria2c" ]]; then
                        # ModelScope下载链接拼接
                        output+="$MS_ENDPOINT/$DOWNLOAD_API_PATH/resolve/$REVISION/$file"$'\n'
                        output+=" dir=$(dirname "$file")"$'\n'
                        output+=" out=$(basename "$file")"$'\n'
                        [[ -n "$MS_TOKEN" ]] && output+=" header=Authorization: Bearer $MS_TOKEN"$'\n'
                        output+=$'\n'
                    else
                        output+="$MS_ENDPOINT/$DOWNLOAD_API_PATH/resolve/$REVISION/$file"$'\n'
                    fi
                fi
            done <<< "$files"

            printf '%s' "$output"
        }

        result=$(process_with_grep_awk)
        printf "%s\n" "$result" > "$LOCAL_DIR/$fileslist_file"
    fi
else
    printf "%bResume from file list: $LOCAL_DIR/$fileslist_file%b\n" "$GREEN" "$NC"
fi

# 执行下载（和原脚本一致，仅调整日志）
printf "${YELLOW}Starting download with $TOOL to $LOCAL_DIR (ModelScope)...\n${NC}"

cd "$LOCAL_DIR"
if [[ "$TOOL" == "aria2c" ]]; then
    # 优化aria2c参数（增大分块、提升并发）
    aria2c --console-log-level=error --file-allocation=none -x "$THREADS" -j "$CONCURRENT" -s "$THREADS" -k 10M -c -i "$fileslist_file" --save-session="$fileslist_file"
elif [[ "$TOOL" == "wget" ]]; then
    wget -x -nH --cut-dirs="$CUT_DIRS" ${MS_TOKEN:+--header="Authorization: Bearer $MS_TOKEN"} --input-file="$fileslist_file" --continue
fi

# 下载结果校验
if [[ $? -eq 0 ]]; then
    printf "${GREEN}Download completed successfully (ModelScope repo: $REPO_ID). Repo directory: $PWD\n${NC}"
else
    printf "${RED}Download encountered errors (ModelScope repo: $REPO_ID).\n${NC}"
    exit 1
fi