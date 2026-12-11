# aura-onnx

在 CPU 上本地跑 ONNX 模型的官方 Aura 原生包。它通过 `aura_ext` C ABI 调用 ONNX Runtime，并带一个兼容 HuggingFace `vocab.txt` 的 WordPiece 分词器，用来给纯 Aura 后端（例如智能客服的知识推荐）生成中文句向量，不需要另起 Python 服务。

句向量是普通的浮点向量，可以直接交给 `aura-pg` 的 `vector` 列。

## 依赖

- Aura `>= 0.3.9`（`aura_ext` ABI 1，含 `make_vector` / `make_list`）
- 支持 C++26 的编译器（g++ 14 或更新）
- ONNX Runtime 的 C 库 `libonnxruntime.so.1`（CI 与下面的示例使用 1.32.0）

运行时只有这个原生库和 Aura，没有 Python。

## 构建

```sh
# Linux x86_64 CPU 包。解压后把 include/ 和 lib/ 放到 ORT_PREFIX。
curl -fsSL -o ort.tgz -L \
  https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz
tar -xzf ort.tgz

export ORT_PREFIX="$PWD/onnxruntime-linux-x64-1.32.0"
export AURA_INCLUDE=/path/to/aura/include   # 该目录下有 aura_ext.h
native/build.sh                             # 生成 native/libaura_onnx_ext.so
aura test
```

## 原生库查找顺序

`AURA_ONNX_EXT` 一旦设置，就只加载它（不存在会直接报错，不会回退）。

未设置时按下面的顺序找 `libaura_onnx_ext.so`，第一个存在的加载：

1. 包目录旁的 `native/libaura_onnx_ext.so`。候选包目录依次是
   `$AURA_PKG_PROJECT/vendor/aura-onnx`、`$AURA_PKG_PROJECT/aura-onnx`、
   `$AURA_PKG_PROJECT` 自身、`AURA_PATH` 上的 `aura-onnx/` 与每个条目自身、
   `~/.aura/pkg/aura-onnx/*` 缓存目录。
2. 上述每个目录旁的 `<pkg>.native/<target>.d/libaura_onnx_ext.so`
   （`aura vendor` 安装的签名制品；target 为 `linux-arm64-gnu` /
   `linux-x86_64-gnu` / `linux-aarch64-gnu`）。
3. 进程工作目录的 `native/libaura_onnx_ext.so`（兼容旧用法）。

都找不到时，错误会按顺序列出尝试过的每个路径。

### vendor 与 aura.lock

`aura.lock` 的 tree-hash 按包的源码树计算。不要把 `native/build.sh` 的产物
留在 `vendor/aura-onnx/` 里，否则 vendor 校验会把它当成多出来的源码文件而
失败。两种正确做法：

- 在包自己的 checkout 里构建，用 `AURA_ONNX_EXT=/path/to/libaura_onnx_ext.so`
  指定；或
- 把原生库作为 `[native]` 制品发布到 `aura.lock`，`aura vendor` 会把它装到
  `vendor/aura-onnx.native/<target>.d/`，上面的第 2 条会自动找到。

路径依赖（`path = "../aura-onnx"`）如果不在项目内，构建产物同样建议用
`AURA_ONNX_EXT` 指定；或把包的父目录加进 `AURA_PATH`，让第 1 条能找到它。

应用需要允许原生代码，并在运行时授予 `ffi`：

```toml
[dependencies]
aura-onnx = { path = "../aura-onnx" }

[allow-native]
aura-onnx = true
```

```sh
aura run --grant ffi
```

## 用 bge-small-zh-v1.5 做知识推荐

模型文件自行导出一次即可（本包不下载、也不带 Python）。`BAAI/bge-small-zh-v1.5` 用 CLS 池化，再做 L2 归一化：

```sh
optimum-cli export onnx --model BAAI/bge-small-zh-v1.5 models/bge
# 得到 models/bge/model.onnx 和 models/bge/vocab.txt
```

```aura
(require "aura-onnx/lib/onnx" all:)

(define emb
  (onnx:make-embedder
    (hash "model" "models/bge/model.onnx"
          "vocab" "models/bge/vocab.txt"
          "max_length" 512
          "pooling" "cls"          ; bge 用 CLS；也可以是 "mean"
          "normalize" #t           ; 默认就是 #t
          "intra_threads" 4)))

(define q (onnx:embed emb "如何修改订单地址？"))
(define docs
  (onnx:embed-batch emb
    (list "订单地址可在发货前于账户页修改"
          "退款将在三个工作日内原路返回")))

; q、以及 docs 里的每个向量，都可以作为 aura-pg 的 vector 参数
(onnx:close-embedder emb)
```

仓库自带一个不到 1KB 的真实 ONNX 夹具（`tests/fixtures/mini.onnx`）和合成词表，`aura test` 不需要联网。

## API

`(require "aura-onnx/lib/onnx" all:)`

| 函数 | 作用 |
| --- | --- |
| `(onnx:load path [opts])` | 加载 `.onnx`。`opts` 是哈希表或关联列表：`intra_threads`、`inter_threads`、`graph_opt`（`disable` / `basic` / `extended` / `all`，默认 `all`）。返回会话句柄。 |
| `(onnx:close sess)` | 释放会话。重复关闭是成功，不会出错。 |
| `(onnx:inputs sess)` / `(onnx:outputs sess)` | 列表，元素为哈希表 `name`、`dtype`（如 `"i64"` / `"f32"`）、`shape`（动态维是 `-1`）。 |
| `(onnx:run sess feeds)` | `feeds` 是输入列表。每项是哈希表 `name` / `dtype`（`"i64"` 或 `"f32"`）/ `shape` / `data`，`data` 为数值向量或小端字节串。返回 float32 输出列表，每项含 `name`、`dtype`、`shape`、`data`。 |
| `(onnx:load-vocab path)` | 读取 BERT / `bge-small-zh-v1.5` 的 `vocab.txt`。 |
| `(onnx:encode vocab text max-length)` | WordPiece。中文按字切开，ASCII 小写，标点单独成词，`##` 子词，未知词用 `[UNK]`，超长截断，并补 `[PAD]`。返回 `input_ids`、`attention_mask`、`token_type_ids`。 |
| `(onnx:close-vocab vocab)` | 释放词表。重复关闭安全。 |
| `(onnx:make-embedder opts)` | `model`、`vocab` 必填。`max_length` 默认 512，`pooling` 为 `"cls"` 或 `"mean"`（默认 `"cls"`），`normalize` 默认 `#t`，也可带 `intra_threads` 等会话选项。 |
| `(onnx:embed emb text)` | 一条归一化（或按选项不归一化）的浮点向量。 |
| `(onnx:embed-batch emb texts)` | 与文本顺序一致的向量列表。 |
| `(onnx:close-embedder emb)` | 释放嵌入器。重复关闭安全。 |
| `(onnx:live-sessions)` | 尚未释放的 ORT 会话数。 |

`load`、`run`、`encode`、`embed`、`embed-batch` 以及关闭会话都标了 `BLOCKING`：从调度器 fiber 调用时会卸到宿主的 offload 池，不占住当前 worker。读模型文件和词表带 `IO_READ`。

句柄还注册了 finalizer。忘记调用 `onnx:close` 时，GC 回收句柄会释放 ORT 会话；进程退出时也会把仍然活着的会话关掉。

低层 `onnx:run` 只接受 `int64` 和 `float32`。嵌入器会按模型实际的输入名送入 `input_ids`、`attention_mask`，以及模型声明了的 `token_type_ids`。三维 float 输出按 `pooling` 取 CLS 或按 attention mask 做平均；二维输出视为已经池化过。
