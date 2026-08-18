# ByteBPE-Prep: 基于字节级BPE的文本分词与语料预处理系统

ByteBPE-Prep 是一个字节级 BPE（Byte-Pair Encoding）分词器训练、文本编解码与语料二进制预处理系统。

为减少朴素 BPE 在每轮合并中对无关单词和 pair 的重复统计，本项目构建了分词器训练、文本编解码和语料预处理流程：
- **训练阶段**：先聚合重复 pre-token 的词频，并维护 pair frequency 与 pair→word indices 倒排索引；每次 merge 后只增量更新受影响的 unique words 及邻接 pair 统计；
- **编解码阶段**：基于 GPT-2 预分词正则表达式与优先级合并规则，支持特殊 Token 原子化匹配处理与流式迭代编码（`encode_iterable`）；
- **预处理阶段**：采用分块读取、特殊 Token 逻辑安全边界切分、缓冲写入以及 `uint16` 紧凑二进制存储，生成供模型训练所需的 Token 数据。

---

## 核心流程

```text
TinyStories 原始文本
        ↓
GPT-2 预分词 + Counter 词频聚合
        ↓
倒排索引 + 增量更新 BPE 训练
        ↓
vocab.json + merges.txt (可见 Unicode 序列化)
        ↓
BPETokenizer (encode / decode / encode_iterable)
        ↓
分块读取 + 特殊 Token 安全边界预处理 (preprocess.py)
        ↓
uint16 紧凑二进制 Token 文件 (.bin)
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
├── requirements.txt          # 运行与测试一体化环境依赖
├── LICENSE                   # MIT 开源许可证
└── README.md                 # 项目说明文档
```

---

## 实现原理

### 1. BPE 训练 (`cs336_basics/train_bpe.py`)
- **基础词表初始化**：初始 vocabulary 包含 256 个字节 Token (`bytes([0])` ~ `bytes([255])`)；
- **特殊 Token 隔离**：在语料统计前利用正则切分并隔离 special tokens，确保其不参与普通 BPE 词频统计，训练完成后单独追加到词表末尾；
- **GPT-2 预分词与词频聚合**：应用 GPT-2 正则表达式将文本切分为单词/标点块，使用 `Counter` 将完全相同的单词聚合为 `unique_words -> frequency`，避免重复存储与遍历；
- **倒排索引与增量更新**：
  - 构建 `stats`: `(byte_a, byte_b) -> 全局出现频次`；
  - 构建 `indices`: `(byte_a, byte_b) -> {包含该 pair 的 unique word 下标集合}`；
  - 迭代合并时，按“频率最高优先、同频时字典序最大”选择最佳 pair；
  - 仅遍历 `indices[best_pair]` 中的受影响单词进行局部结构修改，并增量更新其左右邻接 pair 的频次与倒排索引；
  - 避免了每次 merge 后对全量 unique words 的重复全局扫描；
- **序列化**：使用 GPT-2 官方 `bytes_to_unicode` 映射表将字节转换为可见 Unicode 字符，保存为 `vocab.json` 和 `merges.txt`。

### 2. 分词器编解码 (`cs336_basics/tokenizer.py`)
- **Special Token 优先匹配**：按 Token 长度降序构造正则表达式，优先匹配并映射为原子 ID，不参与普通 BPE 拆分；
- **GPT-2 预分词与优先级合并**：将普通文本段切分为 pre-token 字节序列，基于训练阶段生成的 `merges` 规则优先级（Rank 字典）执行贪婪合并；
- **容错解码**：将 Token ID 序列还原为字节块后拼接，以 `errors="replace"` 进行 UTF-8 解码；
- **流式迭代编码**：`encode_iterable(iterable)` 接收字符串可迭代对象（如文件句柄/文本块生成器），按段产出 Token ID 流。

### 3. 语料预处理 (`cs336_basics/preprocess.py`)
- **特殊 Token 逻辑安全切块**：按固定字符步长（`chunk_size_mb`）从磁盘读取文本，在累积缓冲区中检测到的最后一个完整 `<|endoftext|>` 处进行安全分块切割，避免在故事内部截断 BPE 上下文；
- **流式写入与缓冲**：通过 `encode_iterable` 生成 Token 流，每累积 1,000,000 个 Token 批量转换为 `numpy.uint16` 写入二进制文件（`.bin`）。

---

## 适用边界

1. **BPE 训练内存边界**：`train_bpe()` 目前采用整文件读取（`f.read()`）语料后在内存中构建 Counter 与倒排索引。其算法优化聚焦于合并迭代过程中的增量统计维护，初始语料加载并非流式。
2. **Chunk-safe 预处理适用条件**：当前预处理器的无损分块严格验证于 **TinyStories + `<|endoftext|>`** 场景（以特殊 Token 作为独立故事的分隔边界）。若分词器未配置任何 special token，生成器退化为物理分块读取，此时跨物理块的字节合并一致性无法由当前实现严格保证。
3. **`chunk_size_mb` 参数语义**：参数代表文本读取模式下的字符步长（约 `chunk_size_mb × 1024 × 1024` 个字符），并非精确的 UTF-8 字节数；当语料中较长时间未出现 special token 时，内部 `pending` 缓冲区会持续累积直至匹配成功或文件结束，因此该参数非严格常数级内存上限。
4. **`uint16` 存储范围限制**：`uint16` 可表示 `0 ~ 65535`。当前项目目标词表规模 10,000 在数值表示范围内；Stage 2B 实际验证使用 `vocab_size = 1,000`。本项目尚未以 `vocab_size = 10,000` 对完整 TinyStories 进行全量训练实验。若未来 Token ID 超过 65,535，必须升级为更大的整数类型（如 `uint32`）。

---

## 实验验证

> **说明**：以下数据均来自 **TinyStories 5M sample** 夹具文件实测记录，非全量 TinyStories 数据集 benchmark。

### 1. 实验数据集与参数
- **数据集**：TinyStories 5M sample (`tests/fixtures/tinystories_sample_5M.txt`)
- **文件规模**：5,279,869 字节（约 5.04 MiB），按 UTF-8 读取后为 5,240,722 个文本字符
- **特殊标记**：`<|endoftext|>` 出现 6,457 次
- **训练目标**：`vocab_size = 1000`，`special_tokens = ["<|endoftext|>"]`

### 2. 实测结果
- **BPE 训练耗时**：2.7848 秒（生成 1,000 词表，743 条合并规则）
- **序列化文件**：`vocab.json` (22,191 字节)，`merges.txt` (5,569 字节)
- **预处理生成 Token**：1,654,416 Tokens
- **二进制文件规模**：3,308,832 字节（`dtype = np.uint16`，恰好 2 字节/Token）
- **1MB 分块预处理耗时**：7.4507 秒
- **50MB 分块预处理耗时**：7.4106 秒（注：耗时为单次本地测量记录，不代表 1MB 与 50MB 的通用性能优劣结论）

### 3. 一致性与正确性验证矩阵

| 验证项 | 验证内容 | 结果 |
| :--- | :--- | :---: |
| **256-byte 初始词表不变量** | `vocab[i] == bytes([i])` 对所有 `0 <= i < 256` 成立 | **PASS** |
| **Special Token 保留** | `<|endoftext|>` 作为原子 Token 存在于词表中 (ID: 999) | **PASS** |
| **词表序列化与加载一致性** | 磁盘重新加载前后分词器 `encode` 与 `decode` 结果完全相同 | **PASS** |
| **Unicode 编解码可逆性** | 重音西文字符、Emoji (`🙃`) 等 Unicode 文本以及空格、空字符串 round-trip 一致 | **PASS** |
| **1MB 分块预处理 Token 一致性** | 1MB 分块处理生成的 Token ID 序列与全量单次编码完全一致 | **PASS** |
| **50MB 分块预处理 Token 一致性** | 50MB 分块处理生成的 Token ID 序列与全量单次编码完全一致 | **PASS** |
| **分块大小无关性 (Invariance)** | 1MB 与 50MB 生成的 `.bin` 二进制文件逐字节完全一致 | **PASS** |
| **二进制文本恢复** | 解码 `.bin` 中的 Token ID 序列与原始 5M 文本及其 UTF-8 字节流完全一致 | **PASS** |
| **Special Token 计数守恒** | 源文本中的 6,457 次 `<|endoftext|>` 与 Token 流中的 ID 999 出现次数完全一致 | **PASS** |
| **完整自动化测试套件** | `pytest tests/ -v` 全部测试用例通过 | **29 passed, 2 skipped** |

---

## 正确性与评价标准

本项目通过以下客观标准验证系统正确性：
1. **词表与合并规则对齐**：与参考测试夹具（`corpus.en` 500 词表）生成的 `vocab` 与 `merges` 严格一致；
2. **编解码可逆性 (Round-trip)**：所有测试文本满足 `decode(encode(text)) == text`；
3. **GPT-2 / tiktoken 行为对齐**：在标准测试文本上与官方 `tiktoken` (gpt2) 编码结果逐 Token 完全一致；
4. **特殊 Token 原子性**：特殊 Token 不被 BPE 拆分，在边界处不丢失；
5. **分块预处理等价性**：流式分块处理生成的 Token ID 序列与单次全量文本编码完全相同；
6. **分块参数确定性**：不同 `chunk_size_mb` 生成的二进制文件逐字节完全相同；
7. **二进制规格**：`.bin` 文件大小严格等于 `token_count × 2` 字节，Token ID 均在 `[0, 65535]` 内；
8. **小型夹具训练速度门槛**：`tests/test_train_bpe.py::test_train_bpe_speed` 验证在小型 `corpus.en` 夹具（~134 KB, `vocab_size=500`）上训练时间 `< 1.5s`（注：此门槛仅为小型 fixture 速度基准，非 TinyStories 训练耗时）。

---

## 环境安装

### 1. 安装依赖

`requirements.txt` 提供运行和测试所需的一体化环境：

```bash
pip install -r requirements.txt
```

在 `pyproject.toml` 中，核心运行依赖为 `regex` 与 `numpy`，测试扩展依赖为 `pytest`、`tiktoken` 与 `psutil`。

### 2. 可编辑模式安装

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

# 分块流式处理文本并写入 uint16 二进制文件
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
# 运行全部自动化测试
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
