cmake_minimum_required(VERSION 3.16)
project(rime-lm LANGUAGES CXX)

option(BUILD_LM_TESTS "Build lm plugin tests" OFF)

set(lm_sources
  src/lm_config.cc
  src/user_ngram_store.cc
  src/dict_prefix_recall.cc
  src/lm3_model.cc
  src/neural_lattice_decoder.cc
  src/prediction_service.cc
  src/commit_observer.cc
  src/neural_grammar.cc
  src/sentence_reranker.cc
  src/lm_predict_api.cc
)

add_library(rime-lm-objs OBJECT ${lm_sources} src/lm_module.cc)
target_compile_features(rime-lm-objs PRIVATE cxx_std_17)
target_include_directories(rime-lm-objs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(BUILD_MERGED_PLUGINS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../octagram/src/octagram.h")
  message(STATUS "rime-lm: detected sibling octagram plugin; enabling dynamic complementary HybridGrammar proxy")
  target_compile_definitions(rime-lm-objs PRIVATE RIME_LM_HAS_OCTAGRAM=1)
  target_include_directories(rime-lm-objs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../octagram/src)
endif()
if(NOT WIN32)
  target_compile_options(rime-lm-objs PRIVATE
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
  target_compile_definitions(rime-lm-objs PRIVATE RIME_EXPORTS)
endif()
if(BUILD_SHARED_LIBS)
  set_target_properties(rime-lm-objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

set(lm_plugin_deps ${rime_library} ${Marisa_LIBRARY})
if(BUILD_SEPARATE_LIBS)
  list(APPEND lm_plugin_deps ${rime_dict_library} ${rime_gears_library})
endif()

set(plugin_name rime-lm PARENT_SCOPE)
set(plugin_objs $<TARGET_OBJECTS:rime-lm-objs> PARENT_SCOPE)
set(plugin_deps ${lm_plugin_deps} PARENT_SCOPE)
set(plugin_modules lm PARENT_SCOPE)

if(BUILD_LM_TESTS)
  if(NOT BUILD_TEST)
    message(FATAL_ERROR "BUILD_LM_TESTS requires BUILD_TEST for GoogleTest")
  endif()
  add_subdirectory(test)
endif()
