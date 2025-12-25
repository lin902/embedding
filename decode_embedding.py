import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

class Embed2TextDecoder:
    def __init__(self, model_name_or_path):
        # 1. 禁用Fast Tokenizer + 关闭特殊token自动添加
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, 
            trust_remote_code=True,
            add_bos_token=False,
            add_eos_token=False,
            use_fast=False  # 核心：避免Vocab裁剪导致无效ID
        )
        self.model = AutoModel.from_pretrained(
            model_name_or_path, 
            trust_remote_code=True,
            dtype=torch.float32  # 替换torch_dtype，消除警告
        ).eval()
        self.embedding_layer = self.model.get_input_embeddings()

        # 2. 记录有效ID范围（Tokenizer能识别的ID）
        self.valid_token_ids = set(self.tokenizer.get_vocab().values())
        self.vocab_size_model = self.embedding_layer.weight.shape[0]
        self.vocab_embeds = self.embedding_layer.weight.data.cpu()

        # 3. 构建Embedding→ID哈希表（仅保留Tokenizer能识别的ID）
        self.emb2id = {}
        for token_id in range(self.vocab_size_model):
            if token_id in self.valid_token_ids:  # 只保留有效ID
                emb = self.vocab_embeds[token_id]
                self.emb2id[emb.numpy().tobytes()] = token_id

    def extract_embeddings(self, text):
        with torch.no_grad():
            # 4. 编码文本并过滤无效ID
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                padding=False, 
                truncation=True, 
                max_length=512
            )
            raw_ids = inputs["input_ids"].squeeze(0).cpu().numpy()
            # 只保留Tokenizer+Model都能识别的ID
            self.raw_ids = [tid for tid in raw_ids if tid in self.valid_token_ids and tid < self.vocab_size_model]
            print(f"\n过滤后原始input_ids：{self.raw_ids}")
            
            # 5. 直接从Model Embedding层查表（确保Embedding有效）
            embeds = self.vocab_embeds[self.raw_ids]
            return embeds

    def decode_embeds_to_text(self, embeds):
        # 6. 还原ID并过滤无效值
        recovered_ids = []
        for emb in embeds:
            emb_bytes = emb.numpy().tobytes()
            token_id = self.emb2id.get(emb_bytes, -1)
            if token_id != -1 and token_id in self.valid_token_ids:  # 过滤无效ID
                recovered_ids.append(token_id)
        
        # 7. 关键修复：先转token再过滤None，避免拼接报错
        if not recovered_ids:
            return "", np.array([])
        # 先转token，过滤None
        tokens = [self.tokenizer.convert_ids_to_tokens(tid) for tid in recovered_ids]
        valid_tokens = [t for t in tokens if t is not None]
        # 拼接文本（绕开tokenizer.decode的坑）
        text = "".join(valid_tokens)
        # 清理Qwen的特殊标记（如##）
        text = text.replace("##", "").strip()
        return text, np.array(recovered_ids)

if __name__ == "__main__":
    MODEL_PATH = "Qwen/Qwen2.5-1.5B"
    try:
        decoder = Embed2TextDecoder(MODEL_PATH)
        embeds = decoder.extract_embeddings("怎么会这么多？")
        text, ids = decoder.decode_embeds_to_text(embeds)
        # 打印结果
        print(f"解码文本：{text}")
        print(f"还原ids：{ids}")
        print(f"原始vs还原是否一致：{np.array_equal(decoder.raw_ids, ids)}")
    except Exception as e:
        print(f"运行错误：{type(e).__name__} - {e}")