# ByteBPE-Prep: 基于字节级BPE的文本分词与语料预处理系统

ByteBPE-Prep 是一个高效的字节级 BPE（Byte-Pair Encoding）分词器训练、文本编解码与大规模语料二进制预处理系统。

为解决朴素 BPE 训练中重复扫描语料、处理效率低的问题，本项目构建了分词器训练、文本编解码和语料预处理完整流程：
- **训练阶段**：通过词频聚合（Word-frequency aggregation）、倒排索引（Inverted index）和增量更新（Incremental update），避免全量语料重复扫描与重复统计；
- **编解码阶段**：基于 GPT-2 预分词正则表达式与优先级合并规则，支持特殊 Token 原子化处理与流式迭代编码（`encode_iterable`）；
- **预处理阶段**：采用分块读取（Chunked reading）、缓冲写入（Buffered writing）以及 `uint16` 紧凑二进制存储，生成供下游模型训练直接使用的高性能 Token 数据。

---

## 核心流程

```text
TinyStories 原始文本
        ↓
GPT-2 预分词 + 词频聚合 (Counter)
        ↓
倒排索引 + 增量更新 BPE 训练
        ↓
vocab.json + merges.txt (可见 Unicode 序列化)
        ↓
BPETokenizer (encode / decode / encode_iterable)
        ↓
分块读取 + 缓冲写入预处理 (preprocess.py)
        ↓
uint16 二进制 Token 文件 (.bin)
```

---

## 目录结构

```text
ByteBPE-Prep/
├── cs336_basics/             # 核心源码包
│   ├── __init__.py           # 包入口与版本定义
│   ├── train_bpe.py          # 字节级 BPE 训练与倒排索引增量更新实现
│   ├── tokenizer.py          # BPETokenizer 实现 (编解码与流式迭代)
│   └── preprocess.py         # 语料分块流式预处理与 uint16 存储
├── tests/                    # 单元测试与测试夹具
│   ├── fixtures/             # 测试语料与 GPT-2 参考词表/合并规则
│   ├── _snapshots/           # 快照测试参考数据
│   ├── adapters.py           # 测试适配层 (BPE / Tokenizer)
│   ├── common.py             # 路径定义与 GPT-2 字节编码辅助函数
│   ├── conftest.py           # pytest fixture 配置
│   ├── test_preprocess.py    # 预处理分块与跨边界回归测试
│   ├── test_train_bpe.py     # BPE 训练算法与速度测试
│   └── test_tokenizer.py     # Tokenizer 编解码、tiktoken 一致性与流式测试
├── pyproject.toml            # 构建配置与包定义
├── requirements.txt          # 生产与测试最小环境依赖
├── LICENSE                   # MIT 开源许可证
└── README.md                 # 项目说明文档
```

---

## 环境安装

本项目依赖轻量级环境（无需 PyTorch / Transformers / Datasets 等重型依赖）。

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 可编辑模式安装包

```bash
pip install -e .
```

---

## 使用指南

### 1. 训练 BPE 分词器

```python
from cs336_basics.train_bpe import train_bpe, save_tokenizer_files

# 训练 BPE 词表与合并规则
vocab, merges = train_bpe(
    input_path="data/TinyStoriesV2-GPT4-train.txt",
    vocab_size=10000,
    special_tokens=["<|endoftext|>"]
)

# 序列化保存至磁盘 (vocab.json, merges.txt)
save_tokenizer_files(vocab, merges, out_dir="data/tokenizer_output")
```

### 2. 文本编解码

```python
from cs336_basics.preprocess import load_trained_tokenizer

# 从磁盘加载分词器
tokenizer = load_trained_tokenizer(
    vocab_path="data/tokenizer_output/vocab.json",
    merges_path="data/tokenizer_output/merges.txt",
    special_tokens=["<|endoftext|>"]
)

# 编码与解码
text = "Once upon a time, there was a little girl.<|endoftext|>"
ids = tokenizer.encode(text)
decoded = tokenizer.decode(ids)
assert decoded == text
```

### 3. 流式语料预处理

```python
from cs336_basics.preprocess import load_trained_tokenizer, process_corpus

tokenizer = load_trained_tokenizer(
    vocab_path="data/tokenizer_output/vocab.json",
    merges_path="data/tokenizer_output/merges.txt",
    special_tokens=["<|endoftext|>"]
)

# 分块流式处理大文本并写入 uint16 二进制文件
process_corpus(
    input_txt="data/TinyStoriesV2-GPT4-train.txt",
    output_bin="data/TinyStoriesV2-GPT4-train.bin",
    tokenizer=tokenizer,
    chunk_size_mb=50
)
```

---

## 数据集说明

本项目采用 **TinyStories** 数据集作为标准语料：

```bash
mkdir -p data
cd data

# 下载 TinyStories 训练集与验证集
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

> **注意**：大语料文本（`*.txt`）和预处理生成的二进制文件（`*.bin`）已被 `.gitignore` 排除，不会被提交至 Git 仓库。

---

## 运行测试

```bash
# 运行全部测试套件
pytest tests/ -v

# 单独运行预处理回归测试
pytest tests/test_preprocess.py -v

# 单独运行 BPE 训练算法测试
pytest tests/test_train_bpe.py -v

# 单独运行 Tokenizer 编解码测试
pytest tests/test_tokenizer.py -v
```

---

## 来源与许可证

本项目基于 Stanford CS336 作业框架演进，核心 BPE 算法与预处理模块参考自 [cs336-1](https://github.com/chaser026/cs336-1) 仓库。本项目保留原作者与 Stanford University 的版权声明，遵循 [MIT License](LICENSE)。
