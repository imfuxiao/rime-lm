// Copyright RIME Developers. Distributed under the BSD License.

#include <gtest/gtest.h>
#include <rime_api.h>

namespace {

class LmTestEnvironment : public testing::Environment {
 public:
  void SetUp() override {
    static const char* kTestModules[] = {"default", "lm", nullptr};
    RIME_STRUCT(RimeTraits, traits);
    traits.shared_data_dir = ".";
    traits.user_data_dir = ".";
    traits.prebuilt_data_dir = ".";
    traits.staging_dir = ".";
    traits.app_name = "rime.lm.test";
    traits.modules = kTestModules;
    rime_get_api()->setup(&traits);
    rime_get_api()->initialize(&traits);
  }

  void TearDown() override { rime_get_api()->finalize(); }
};

}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  testing::AddGlobalTestEnvironment(new LmTestEnvironment);
  return RUN_ALL_TESTS();
}
