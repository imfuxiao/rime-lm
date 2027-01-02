# `rime-lm`

`rime-lm` 是 `librime` 的纯神经语言模型与预测插件（模块名 `lm`，专注运行时 C++ 推理功能代码，**不使用 `.gram` / `octagram` 模型**）。默认关闭，开启并加载 `RIMELM03` 模型文件 `lm.bin` 后，可提供上下文下一词联想预测、动态用户习惯学习（`user_lm.bin`）、整句神经词图组词（双向跨度前瞻与树注意力解码）及上下文候选重排能力。

## 模型文件下载（`rime-lm-data`）

本仓库仅包含 `lm` 插件的 C++ 功能实现代码，**不内置模型与语料数据**。配套的训练代码、语料流水线、评测工具及预训练好的 `lm.bin` 发布包位于独立仓库 **`rime-lm-data`**：

- **CNB 国内高速下载**：<https://cnb.cool/ihsiao/rime-lm-data/-/releases>（直链：`https://cnb.cool/ihsiao/rime-lm-data/-/releases/download/v3.0.0/lm.bin`）
- **GitHub Releases 下载**：<https://github.com/imfuxiao/rime-lm-data/releases>（直链：`https://github.com/imfuxiao/rime-lm-data/releases/latest/download/lm.bin`）

下载 `lm.bin` 后放入 Rime 共享数据目录 `RimeSharedSupport/lm.bin`（或用户数据目录）即可使用。

## 构建方式

将本仓库放置于 `librime/plugins/lm` 后，在 `librime` 根目录执行 CMake 构建：

```bash
# 动态插件模式（可选开启测试）
cmake -B build -DBUILD_TEST=ON -DBUILD_LM_TESTS=ON
cmake --build build --target rime-lm -j

# 静态合并插件模式（iOS / 移动端）
cmake -B build-merged -DBUILD_MERGED_PLUGINS=ON -DBUILD_LM_TESTS=OFF
```

## YAML 配置方式

可在方案 `<schema>.schema.yaml`（或 `.custom.yaml`）、`user.yaml` 或 `default.yaml` 中配置 `lm` 节点：

```yaml
lm:
  enabled: false              # 总开关（默认 false，关闭时零文件打开、零额外内存开销）
  enable_predict: true        # 是否启用下一词联想预测与预测选词学习
  enable_grammar: true        # 是否启用整句神经组词（接管标准翻译器词图解码与 rime::Grammar 接口，无需 .gram 模型）
  enable_reranker: true       # 是否启用候选重排过滤器（用于非标准翻译器或显式挂载 lm_reranker 的方案）
  auto_learn_commits: true    # 是否自动监听上屏记录学习（宿主主动调用学习 API 时建议设为 false）

  model: lm.bin               # 神经语言模型文件路径（RIMELM03 格式，相对共享/用户数据目录，或绝对路径）
  user_db: user_lm.bin        # 用户习惯数据文件路径（相对用户数据目录，或绝对路径）
  dictionary: ""              # 可选：指定主词典名，留空自动读取 translator/dictionary
  dict_weighted: auto         # 词典权重模式：auto | true | false

  max_predictions: 8          # 单次返回的最大预测候选数（1..32）
  user_weight: 1.5            # 用户习惯权重（设为 0.0 关闭）
  dict_prefix_weight: 0.8     # 联想预测中的词典前缀补全权重（设为 0.0 关闭）
  grammar_scale: 1.5          # rime::Grammar（Poet 种子/回退路径）打分缩放系数；主词图解码使用 lm.bin 内置校准权重
  rerank_top_k: 6             # lm_reranker 过滤器同区间候选数量上限（2..12）
  rerank_scale: 1.5           # 上下文重排打分缩放系数（作用于单字同音/形码重码/触屏纠错重排及 lm_reranker）
```

### 在方案中启用

使用标准 `script_translator`、`r10n_translator` 或 `table_translator` 的输入方案**无需配置 `grammar/language` 或安装 `.gram` 文件**，只需开启 `lm/enabled: true` 即可自动接管整句神经组词（默认遵循 Rime 原生行为，仅第 1 个候选项为整句组词，第 2 个候选起保留前缀词组与单字以便分步选词）：

```yaml
patch:
  lm/enabled: true
```

> 说明：
> - 无论动态插件构建还是静态合并构建，`lm` 都会直接接管注册 `script_translator`、`r10n_translator`、`table_translator` 并在翻译器层完成 `RIMELM03` 整句词图解码，同时自动跳过重复的二阶段 `lm_reranker` 过滤。
> - `lm` 开启 `enable_grammar` 时完全由 `lm.bin` + `user_lm.bin` 独立评分，**不会加载或混用任何 `.gram` 文件**。仅在静态合并构建（`BUILD_MERGED_PLUGINS=ON` 且同时编入 `octagram`）且 `lm` 未启用（或 `enable_grammar: false`）时，才会按需回退透传给方案原有的 `octagram`。
