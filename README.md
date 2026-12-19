# `rime-lm`

`rime-lm` 是 `librime` 的可选语言模型与预测插件（模块名 `lm`）。默认关闭，开启后可提供下一词联想预测、一阶段 `grammar` 语义组词及二阶段 `lm_reranker` 候选重排能力。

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
  enabled: false              # 总开关（默认 false）
  enable_predict: true        # 是否启用下一词联想与用户习惯学习
  enable_grammar: true        # 是否启用一阶段 grammar 整句组词
  enable_reranker: true       # 是否启用二阶段 lm_reranker 整句重排
  auto_learn_commits: true    # 是否自动监听上屏记录学习（宿主主动调用学习 API 时可设为 false）

  model: lm.bin               # 语言模型文件路径（相对用户/共享数据目录，或绝对路径）
  user_db: user_lm.bin        # 用户习惯数据文件路径（相对用户数据目录，或绝对路径）
  dictionary: ""              # 可选：指定主词典名，留空自动读取 translator/dictionary
  dict_weighted: auto         # 词典权重模式：auto | true | false

  max_predictions: 8          # 单次返回的最大预测候选数
  user_weight: 1.5            # 用户习惯权重（设为 0.0 关闭）
  dict_prefix_weight: 0.8     # 词典前缀补全权重（设为 0.0 关闭）
  grammar_scale: 1.5          # 一阶段组词打分缩放系数
  rerank_top_k: 6             # 二阶段重排同区间候选数量上限（2..12）
  rerank_scale: 1.5           # 二阶段重排打分缩放系数
```

### 在方案中配合整句重排

若输入方案使用音码整句翻译器，可在 `<schema>.custom.yaml` 中按需补充以下配置：

```yaml
patch:
  lm/enabled: true
  translator/max_sentences: 4
  translator/sentence_cutoff_threshold: 2.0
  engine/filters/+:
    - lm_reranker
```

> 说明：`grammar` 组件的归属取决于构建方式。
> - 静态合并构建（`BUILD_MERGED_PLUGINS=ON` 且同时编入 `octagram`）：启用 `lm/enable_grammar` 且 `model` 文件存在时由 `lm` 接管 `grammar`；未启用或模型文件不存在时回退到方案原有的 `octagram`。
> - 动态插件构建：若 `grammar` 已被其他插件（如 `octagram`）注册，`lm` 不会覆盖它，仅提供预测 API 与 `lm_reranker`。

## 宿主 C API 配置方式（可选）

移动端或自定义前端也可在创建 Rime 会话前通过 `src/lm_predict_api.h` 注入运行期配置，无需修改方案 YAML：

```c
#include "lm_predict_api.h"

RimeLmRuntimeOptions opts;
rime_lm_init_runtime_options(&opts);
opts.enabled = 1;
opts.enable_predict = 1;
opts.enable_grammar = 1;
opts.enable_reranker = 1;
opts.auto_learn_commits = 0;
opts.model_path = "/path/to/lm.bin";
opts.user_db_path = "/path/to/user_lm.bin";
rime_lm_configure(&opts);
```

常用接口详见 `src/lm_predict_api.h`：

- `rime_lm_configure` / `rime_lm_is_enabled`：全局开关与路径配置
- `rime_lm_predict_next_words`：根据光标前文本查询下一词预测候选
- `rime_lm_learn_predicted_word` / `rime_lm_record_bypass_commit`：上屏学习与旁路上屏历史记录
- `rime_lm_adjust_predicted_word`：候选升权、降权、置顶、屏蔽与重置
- `rime_lm_flush_user_db` / `rime_lm_trim_memory`：用户习惯刷盘与低内存释放
- `rime_lm_export_user_tsv` / `rime_lm_import_user_tsv`：用户习惯 TSV 导出与导入
