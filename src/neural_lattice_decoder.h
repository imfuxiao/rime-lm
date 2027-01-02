// Copyright RIME Developers. Distributed under the BSD License.

#ifndef RIME_LM3_NEURAL_LATTICE_DECODER_H_
#define RIME_LM3_NEURAL_LATTICE_DECODER_H_

#include <rime/common.h>
#include <rime/gear/script_translator.h>
#include <rime/gear/table_translator.h>
#include <rime/gear/unity_table_encoder.h>
#include "lm_config.h"

// Zero-link-coupling touch bridge header from plugins/correction (optional)
#if __has_include("../../correction/src/touch_translator_bridge.h")
#include "../../correction/src/touch_translator_bridge.h"
#define RIME_LM3_HAS_TOUCH_BRIDGE 1
#endif

namespace rime::lm {

// Transparent RIMELM03-aware replacement for "script_translator" and "r10n_translator":
// - When LM is OFF or lm.bin is absent: behaves 100% identically to
//   TouchAwareScriptTranslator (stock ScriptTranslator + TouchTranslatorBridge).
// - When RIMELM03 (lm.bin) is active:
//   1. Protects single-syllable inputs from >=2-char predictive word injection while
//      contextually reranking 1-char homophones;
//   2. Replaces Poet's 2-word Markov merging and whole-word short-circuit with full-graph
//      Bidirectional Span-Pool Lookahead + Non-Markov Prefix Beam + Single-Pass Tree-Attention;
//   3. Preserves TouchTranslatorBridge Phase-1 next-key weights & Phase-2 spatial typo rescue!
class RIME_DLL Lm3AwareScriptTranslator : public rime::ScriptTranslator {
 public:
  explicit Lm3AwareScriptTranslator(const rime::Ticket& ticket);
  ~Lm3AwareScriptTranslator() override;

  rime::an<rime::Translation> Query(const rime::string& input,
                                    const rime::Segment& segment) override;

 private:
  rime::an<rime::Translation> QueryWithLm3(const rime::string& input,
                                           const rime::Segment& segment,
                                           const EffectiveLmConfig& cfg,
                                           rime::an<rime::Translation> native_base);

#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
  rime::the<rime::ScriptTouchAttachment> touch_attachment_;
#endif
};

// Transparent RIMELM03-aware replacement for "table_translator":
// - Enforces <=4 code fixed Shape/YinXing Top-1 muscle-memory lock (Flypy YinXing / Wubi);
// - Reranks #2..K homographs contextually and enables Bidirectional Span Lookahead +
//   Tree-Attention on >4-code continuous sentence typing!
class RIME_DLL Lm3AwareTableTranslator : public rime::TableTranslator {
 public:
  explicit Lm3AwareTableTranslator(const rime::Ticket& ticket);
  ~Lm3AwareTableTranslator() override;

  rime::an<rime::Translation> Query(const rime::string& input,
                                    const rime::Segment& segment) override;

 private:
  rime::an<rime::Translation> QueryTableWithLm3(const rime::string& input,
                                                const rime::Segment& segment,
                                                const EffectiveLmConfig& cfg,
                                                rime::an<rime::Translation> native_base);

#if defined(RIME_LM3_HAS_TOUCH_BRIDGE)
  rime::the<rime::TableTouchAttachment> touch_attachment_;
#endif
};

}  // namespace rime::lm

#endif  // RIME_LM3_NEURAL_LATTICE_DECODER_H_
