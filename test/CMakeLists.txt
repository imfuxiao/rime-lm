enable_language(C)

set(lm_test_sources
  test_main.cc
  user_ngram_store_test.cc
  lm3_model_test.cc
  prediction_api_test.cc
  grammar_compat_test.cc
)

set(lm_test_impl "")
if(NOT BUILD_MERGED_PLUGINS)
  set(lm_test_impl
    ../src/lm_config.cc
    ../src/user_ngram_store.cc
    ../src/dict_prefix_recall.cc
    ../src/lm3_model.cc
    ../src/neural_lattice_decoder.cc
    ../src/prediction_service.cc
    ../src/commit_observer.cc
    ../src/neural_grammar.cc
    ../src/sentence_reranker.cc
    ../src/lm_predict_api.cc
    ../src/lm_module.cc
  )
endif()

add_executable(lm_tests ${lm_test_sources} ${lm_test_impl})
target_compile_features(lm_tests PRIVATE cxx_std_17)
target_include_directories(lm_tests PRIVATE ../src)
if(NOT WIN32)
  target_compile_options(lm_tests PRIVATE
    -Wall
    -Wextra
    -Wundef
    -Wnon-virtual-dtor
    -Woverloaded-virtual
    -Werror=return-type
    -Werror=implicit-fallthrough
    -Werror=format=2
    -Werror=delete-non-virtual-dtor
  )
endif()
if(WIN32 AND BUILD_SHARED_LIBS AND BUILD_MERGED_PLUGINS)
  target_compile_definitions(lm_tests PRIVATE RIME_IMPORTS)
endif()

set(lm_test_libs GTest::gtest ${rime_library} ${Marisa_LIBRARY})
if(BUILD_SEPARATE_LIBS)
  list(APPEND lm_test_libs ${rime_dict_library} ${rime_gears_library})
  if(rime_plugins_library)
    list(APPEND lm_test_libs ${rime_plugins_library})
  endif()
endif()
target_link_libraries(lm_tests PRIVATE ${lm_test_libs})

add_executable(lm_module_smoke module_smoke.cc)
target_compile_features(lm_module_smoke PRIVATE cxx_std_17)
target_include_directories(lm_module_smoke PRIVATE ../src)
if(NOT WIN32)
  target_compile_options(lm_module_smoke PRIVATE
    -Wall
    -Wextra
    -Wundef
    -Wnon-virtual-dtor
    -Woverloaded-virtual
    -Werror=return-type
    -Werror=implicit-fallthrough
    -Werror=format=2
    -Werror=delete-non-virtual-dtor
  )
endif()
target_link_libraries(lm_module_smoke PRIVATE ${rime_library})

add_executable(lm_c11_check c11_api_check.c)
set_target_properties(lm_c11_check PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_include_directories(lm_c11_check PRIVATE ../src)
if(NOT WIN32)
  target_compile_options(lm_c11_check PRIVATE -Wall -Wextra -Wundef -Werror)
endif()
target_link_libraries(lm_c11_check PRIVATE ${rime_library})

foreach(name unit module)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sandbox-${name}")
endforeach()

add_test(NAME lm.unit COMMAND lm_tests)
set_tests_properties(lm.unit PROPERTIES
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sandbox-unit")

if(BUILD_MERGED_PLUGINS)
  set(lm_module_test lm.module_static)
else()
  set(lm_module_test lm.module_dynamic)
endif()
add_test(NAME ${lm_module_test} COMMAND lm_module_smoke)
set_tests_properties(${lm_module_test} PROPERTIES
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sandbox-module")

add_test(NAME lm.c11_api COMMAND lm_c11_check)
